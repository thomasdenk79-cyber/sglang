# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Unit tests for SM120 Low-M NVFP4 W4A16 Fused MoE (routing parity, FP32 accuracy, CUDA graph)."""
from __future__ import annotations

import inspect
import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import torch

E = 512
H = 2560
I = 640
TOPK = 10

_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _ref_route_vtoea(
    ids: list[list[int]],
    w: list[list[float]],
    *,
    vt_L: int | None = None,
    oea_cell: tuple[int, int] | None = None,
    prune_tau: float = 0.0,
    prune_min_rank: int = 1,
    prune_min_rows: int = 2,
    prune_max_rows: int = 64,
) -> dict[int, list[tuple[int, float]]]:
    """Exact pure-Python reference matching FlashInfer fused_moe_120_vtoea_prologue_v1."""
    M = len(ids)
    active_rows = M if vt_L is None else min(M, max(vt_L, 0) + 1)
    cur_ids = [
        [ids[r][c] if (r < active_rows and 0 <= ids[r][c] < E) else -1 for c in range(TOPK)]
        for r in range(M)
    ]
    cur_w = [
        [w[r][c] if r < active_rows else 0.0 for c in range(TOPK)]
        for r in range(M)
    ]

    do_prune = prune_tau > 0.0 and prune_min_rows <= active_rows <= prune_max_rows
    if do_prune:
        word0 = oea_cell[0] if oea_cell is not None else 0
        word1 = oea_cell[1] if oea_cell is not None else 0
        k0 = word0 & 0xFFFF
        theta_q14 = (word0 >> 16) & 0xFFFF
        oea_min_rows = word1 & 0xFFFF
        cons_min_cnt = ((word1 >> 16) & 0xFFFF) or 2
        oea_applied = 0 < k0 < TOPK and active_rows >= oea_min_rows

        if oea_applied:
            ent = [0] * E
            for r in range(M):
                for i in range(TOPK):
                    key = cur_ids[r][i]
                    if key < 0:
                        continue
                    my_w = cur_w[r][i]
                    rank = sum(
                        1
                        for j in range(TOPK)
                        if cur_ids[r][j] >= 0
                        and (cur_w[r][j] > my_w or (cur_w[r][j] == my_w and j < i))
                    )
                    if theta_q14 > 0:
                        wc = min(max(my_w, 0.0), 1.0)
                        w_q14 = int(wc * 16384.0 + 0.5)
                        ent[key] += (1 << 20) | w_q14
                        if rank < k0:
                            ent[key] |= 0x80000000
                    elif rank < k0:
                        ent[key] = 1
            for r in range(M):
                for i in range(TOPK):
                    key = cur_ids[r][i]
                    if key < 0:
                        continue
                    v = ent[key]
                    if theta_q14 > 0:
                        kept = bool(v & 0x80000000) or (
                            active_rows >= cons_min_cnt
                            and ((v >> 20) & 0x7FF) >= cons_min_cnt
                            and (v & 0xFFFFF) >= theta_q14
                        )
                    else:
                        kept = v != 0
                    if not kept:
                        cur_ids[r][i] = -1
        else:
            cnt = [0] * E
            for r in range(M):
                for i in range(TOPK):
                    if cur_ids[r][i] >= 0:
                        cnt[cur_ids[r][i]] += 1
            for r in range(M):
                for i in range(TOPK):
                    key = cur_ids[r][i]
                    if key >= 0 and cnt[key] == 1 and cur_w[r][i] < prune_tau:
                        my_w = cur_w[r][i]
                        rank = sum(
                            1
                            for j in range(TOPK)
                            if (cur_w[r][j] > my_w or (cur_w[r][j] == my_w and j < i))
                        )
                        if rank >= prune_min_rank:
                            cur_ids[r][i] = -1

    out: dict[int, list[tuple[int, float]]] = {}
    for r in range(M):
        for i in range(TOPK):
            e = cur_ids[r][i]
            if e >= 0:
                out.setdefault(e, []).append((r, cur_w[r][i]))
    return out


def _swizzle_128x4(sf_e4m3_u8: torch.Tensor) -> torch.Tensor:
    """CUTLASS 128x4 block-scale swizzle: [E, M_dim, K_blocks] -> same byte count."""
    e, m_dim, kp = sf_e4m3_u8.shape
    assert m_dim % 128 == 0 and kp % 4 == 0
    x = sf_e4m3_u8.view(e, m_dim // 128, 4, 32, kp // 4, 4)
    return x.permute(0, 1, 4, 3, 2, 5).contiguous().view(e, m_dim, kp)


def _dequant_nvfp4_expert(
    w_u8: torch.Tensor,
    sf_u8: torch.Tensor,
    g_alpha: float,
    a_scale_q: float,
) -> torch.Tensor:
    """Exact FP32 dequant of [N, K/2] uint8 packed E2M1 + [N, K/16] E4M3 scales."""
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=w_u8.device)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    w_f32 = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], -1)
    sf_f32 = sf_u8.view(torch.float8_e4m3fn).to(torch.float32).repeat_interleave(16, dim=-1)
    return w_f32 * sf_f32 * (g_alpha * a_scale_q)


class TestSm120LowMMoe(unittest.TestCase):
    def test_cpu_module_import_and_disabled_default(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        self.assertEqual(sm120_lowm_moe._E, 512)
        self.assertEqual(sm120_lowm_moe._H, 2560)
        self.assertEqual(sm120_lowm_moe._I, 640)
        self.assertFalse(sm120_lowm_moe.is_enabled())
        self.assertFalse(sm120_lowm_moe._PERSISTENT_ENABLE_PDL)
        persistent_branch = inspect.getsource(sm120_lowm_moe.maybe_run_sm120_lowm_moe).split(
            "elif use_persistent:", 1
        )[1]
        persistent_branch = persistent_branch.split("    else:", 1)[0]
        self.assertIn("_PERSISTENT_ENABLE_PDL", persistent_branch)
        self.assertNotIn("\n            _ENABLE_PDL,\n", persistent_branch)

    def test_cpu_workspace_keys_are_stream_scoped(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        device = torch.device("cuda:0")
        streams = [SimpleNamespace(cuda_stream=11), SimpleNamespace(cuda_stream=22)]
        with mock.patch.object(torch.cuda, "current_stream", side_effect=streams):
            key1 = sm120_lowm_moe._workspace_key(device)
            key2 = sm120_lowm_moe._workspace_key(device)

        self.assertEqual(key1, (device, 11))
        self.assertEqual(key2, (device, 22))
        self.assertNotEqual(key1, key2)

    def test_cpu_workspace_cache_isolated_per_stream(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        device = torch.device("cuda:0")
        streams = [SimpleNamespace(cuda_stream=11), SimpleNamespace(cuda_stream=22)]
        sentinel = object()
        with mock.patch.object(sm120_lowm_moe, "_WORKSPACES", {}), mock.patch.object(
            torch.cuda, "current_stream", side_effect=streams
        ), mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ), mock.patch.object(
            torch, "empty", return_value=sentinel
        ), mock.patch.object(
            torch, "zeros", return_value=sentinel
        ):
            ws1 = sm120_lowm_moe._get_workspace(device)
            ws2 = sm120_lowm_moe._get_workspace(device)

            self.assertIsNot(ws1, ws2)
            self.assertEqual(len(sm120_lowm_moe._WORKSPACES), 2)

    def test_cpu_workspace_cache_is_single_writer_per_stream(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        device = torch.device("cuda:0")
        stream = SimpleNamespace(cuda_stream=44)
        sentinel = object()
        with mock.patch.object(sm120_lowm_moe, "_WORKSPACES", {}), mock.patch.object(
            torch.cuda, "current_stream", return_value=stream
        ), mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ), mock.patch.object(
            torch, "empty", return_value=sentinel
        ), mock.patch.object(
            torch, "zeros", return_value=sentinel
        ):
            with ThreadPoolExecutor(max_workers=8) as pool:
                workspaces = list(pool.map(lambda _: sm120_lowm_moe._get_workspace(device), range(32)))

            self.assertEqual(len({id(ws) for ws in workspaces}), 1)
            self.assertEqual(len(sm120_lowm_moe._WORKSPACES), 1)

    def test_cpu_persistent_capture_declines_unknown_occupancy(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        device = torch.device("cuda:0")
        with mock.patch.object(sm120_lowm_moe, "_PERSISTENT_CTAS_BY_DEV", {}), mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            self.assertIsNone(sm120_lowm_moe._get_persistent_ctas(device))
        self.assertEqual(sm120_lowm_moe._PERSISTENT_CTAS_BY_DEV, {})

    def test_cpu_capture_rejects_unwarmed_stream_workspace(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        device = torch.device("cuda:0")
        stream = SimpleNamespace(cuda_stream=33)
        with mock.patch.object(sm120_lowm_moe, "_WORKSPACES", {}), mock.patch.object(
            torch.cuda, "current_stream", return_value=stream
        ), mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            self.assertIsNone(sm120_lowm_moe._get_workspace(device))

    def test_cpu_capture_declines_before_loading_unwarmed_stream(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        device = torch.device("cuda:0")
        x = SimpleNamespace(is_cuda=True, device=device)
        quant_info = SimpleNamespace(
            quant_type="fp4",
            expert_tier=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            swiglu_limit=None,
        )
        runner_config = SimpleNamespace(moe_tp_size=1, moe_ep_size=1)
        with mock.patch.object(sm120_lowm_moe, "_ENABLED", True), mock.patch.object(
            sm120_lowm_moe, "_WORKSPACES", {}
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(12, 0)
        ), mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ), mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=55)
        ), mock.patch.object(sm120_lowm_moe, "_load_ext") as load_ext:
            result = sm120_lowm_moe.maybe_run_sm120_lowm_moe(
                x=x,
                x_sf=None,
                output=mock.sentinel.output,
                output_dtype=torch.bfloat16,
                topk_ids=mock.sentinel.ids,
                topk_weights=mock.sentinel.weights,
                w13_weight=mock.sentinel.w13,
                w2_weight=mock.sentinel.w2,
                quant_scales=None,
                quant_info=quant_info,
                runner_config=runner_config,
                vt_lens=None,
                oea_kwargs={},
                enable_alltoall=False,
                policy_kwargs={},
            )

        self.assertIsNone(result)
        load_ext.assert_not_called()

    def test_cpu_route_helper_declines_cold_capture_before_load(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        device = torch.device("cuda:0")
        ids = SimpleNamespace(
            is_cuda=True,
            ndim=2,
            shape=(1, TOPK),
            dtype=torch.int32,
            device=device,
            is_contiguous=lambda: True,
        )
        weights = SimpleNamespace(
            dtype=torch.float32,
            is_contiguous=lambda: True,
        )
        with mock.patch.object(sm120_lowm_moe, "_EXT", None), mock.patch.object(
            sm120_lowm_moe, "_WORKSPACES", {}
        ), mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ), mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=66)
        ), mock.patch.object(sm120_lowm_moe, "_load_ext") as load_ext:
            result = sm120_lowm_moe.run_route_only_prune(ids, weights)

        self.assertFalse(result)
        load_ext.assert_not_called()

    def test_cpu_direct_helper_declines_cold_capture_before_load(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        device = torch.device("cuda:0")
        x = SimpleNamespace(shape=(1, H), device=device)
        output = mock.sentinel.output
        ids = SimpleNamespace(shape=(1, TOPK))
        weights = SimpleNamespace(shape=(1, TOPK))
        w13 = SimpleNamespace(shape=(E, 2 * I, H // 2))
        w2 = SimpleNamespace(shape=(E, H, I // 2))
        scalar = SimpleNamespace(numel=lambda: 1, dtype=torch.float32)
        expert = SimpleNamespace(numel=lambda: E, dtype=torch.float32)
        scales = [scalar, mock.sentinel.w13_sf, expert, scalar, mock.sentinel.w2_sf, expert]
        with mock.patch.object(sm120_lowm_moe, "_EXT", None), mock.patch.object(
            sm120_lowm_moe, "_WORKSPACES", {}
        ), mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ), mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=77)
        ), mock.patch.object(sm120_lowm_moe, "_load_ext") as load_ext:
            result = sm120_lowm_moe.run_sm120_lowm_moe_direct(
                x=x,
                output=output,
                topk_ids=ids,
                topk_weights=weights,
                w13_weight=w13,
                w2_weight=w2,
                quant_scales=scales,
            )

        self.assertIsNone(result)
        load_ext.assert_not_called()

    def test_cpu_opt_in_paths_do_not_silently_fall_through_to_v2(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        ext = SimpleNamespace(forward_v3=object(), forward_persistent=object())
        cases = [
            (True, False, 1, "persistent_1k"),
            (True, False, 8, "persistent_1k"),
            (True, False, 9, None),
            (False, True, 15, None),
            (False, True, 16, "v3_fp4tc"),
            (True, True, 8, "persistent_1k"),
            (True, True, 12, None),
            (True, True, 16, "v3_fp4tc"),
            (False, False, 32, "v2_w4a16"),
        ]
        for persistent, v3, m, expected in cases:
            with self.subTest(persistent=persistent, v3=v3, m=m), mock.patch.multiple(
                sm120_lowm_moe,
                _PERSISTENT_ENABLED=persistent,
                _PERSISTENT_MAX_M=8,
                _V3_ENABLED=v3,
                _V3_MIN_M=16,
                _OUT_MODE=2,
            ):
                self.assertEqual(sm120_lowm_moe._select_fast_path(m, ext), expected)

    def test_cpu_v3_is_clamped_to_validated_max_m(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        self.assertEqual(sm120_lowm_moe._V3_MAX_M, 64)
        ext = SimpleNamespace(forward_v3=object(), forward_persistent=object())
        # (persistent, v3, global_max_m, m, expected) — the global gate may be
        # pushed to _MAX_M_HARD via env, but v3 must stay inside the validated
        # M<=_V3_MAX_M window and never silently fall through to v2.
        cases = [
            (False, True, 64, 64, "v3_fp4tc"),
            (False, True, 128, 64, "v3_fp4tc"),
            (False, True, 128, 65, None),
            (False, True, 128, 128, None),
            (True, True, 128, 8, "persistent_1k"),
            (True, True, 128, 65, None),
            (True, False, 128, 9, None),
        ]
        for persistent, v3, max_m, m, expected in cases:
            with self.subTest(persistent=persistent, v3=v3, max_m=max_m, m=m), mock.patch.multiple(
                sm120_lowm_moe,
                _PERSISTENT_ENABLED=persistent,
                _PERSISTENT_MAX_M=8,
                _V3_ENABLED=v3,
                _V3_MIN_M=16,
                _V3_MAX_M=64,
                _MAX_M=max_m,
                _OUT_MODE=2,
            ):
                self.assertEqual(sm120_lowm_moe._select_fast_path(m, ext), expected)

        # Degenerate config: _V3_MIN_M above the clamp leaves the v3 window
        # empty; v3 stays off instead of widening past the validated range.
        with self.subTest(empty_v3_window=True), mock.patch.multiple(
            sm120_lowm_moe,
            _PERSISTENT_ENABLED=False,
            _PERSISTENT_MAX_M=8,
            _V3_ENABLED=True,
            _V3_MIN_M=100,
            _V3_MAX_M=64,
            _MAX_M=128,
            _OUT_MODE=2,
        ):
            self.assertIsNone(sm120_lowm_moe._select_fast_path(64, ext))
            self.assertIsNone(sm120_lowm_moe._select_fast_path(128, ext))

    def test_cpu_eligibility_rejects_without_loading_extension(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        x = torch.empty((1, H), dtype=torch.bfloat16, device="meta")
        output = torch.empty_like(x)
        topk_ids = torch.empty((1, TOPK), dtype=torch.int32, device="meta")
        topk_weights = torch.empty((1, TOPK), dtype=torch.float32, device="meta")
        weights13 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8, device="meta")
        weights2 = torch.empty((E, H, I // 2), dtype=torch.uint8, device="meta")
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
            FlashInferCutlassMoeQuantInfo,
        )

        quant_info = FlashInferCutlassMoeQuantInfo(
            quant_type="fp4", w13_weight=weights13, w2_weight=weights2
        )
        runner_config = SimpleNamespace(
            is_gated=True,
            activation="silu",
            moe_tp_size=1,
            moe_ep_size=1,
        )
        with mock.patch.object(sm120_lowm_moe, "_ENABLED", True), mock.patch.object(
            sm120_lowm_moe, "_load_ext"
        ) as load_ext:
            result = sm120_lowm_moe.maybe_run_sm120_lowm_moe(
                x=x,
                x_sf=None,
                output=output,
                output_dtype=torch.bfloat16,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                w13_weight=weights13,
                w2_weight=weights2,
                quant_scales=None,
                quant_info=quant_info,
                runner_config=runner_config,
                vt_lens=None,
                oea_kwargs={},
                enable_alltoall=False,
                policy_kwargs={},
            )

        self.assertIsNone(result)
        load_ext.assert_not_called()

    def test_disabled_path_falls_back_before_extension_load(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        with mock.patch.object(sm120_lowm_moe, "_ENABLED", False), mock.patch.object(
            sm120_lowm_moe, "_load_ext"
        ) as load_ext:
            result = sm120_lowm_moe.maybe_run_sm120_lowm_moe(
                x=mock.sentinel.x,
                x_sf=None,
                output=mock.sentinel.output,
                output_dtype=torch.bfloat16,
                topk_ids=mock.sentinel.topk_ids,
                topk_weights=mock.sentinel.topk_weights,
                w13_weight=mock.sentinel.w13_weight,
                w2_weight=mock.sentinel.w2_weight,
                quant_scales=None,
                quant_info=mock.sentinel.quant_info,
                runner_config=mock.sentinel.runner_config,
                vt_lens=None,
                oea_kwargs={},
                enable_alltoall=False,
                policy_kwargs={},
            )

        self.assertIsNone(result)
        load_ext.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gpu_e4m3_conversion_exhaustive_bf16_bits(self):
        cap = torch.cuda.get_device_capability()
        if cap < (12, 0):
            self.skipTest(f"SM120 required, got {cap}")

        from sglang.srt.layers.moe import sm120_lowm_moe

        ext = sm120_lowm_moe._load_ext()
        if ext is None:
            if os.environ.get("SGLANG_SM120_LOWM_REQUIRE_TEST_BINDINGS") == "1":
                self.fail("required conversion gate extension was not built")
            self.skipTest("sm120_lowm_moe.so not built; set SGLANG_SM120_LOWM_MOE_SO")
        if not hasattr(ext, "test_e4m3x2_bf16_bcast"):
            if os.environ.get("SGLANG_SM120_LOWM_REQUIRE_TEST_BINDINGS") == "1":
                self.fail("required conversion gate extension was built without --test-bindings")
            self.skipTest("run required gate with --test-bindings and REQUIRE_TEST_BINDINGS=1")

        raw = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16)
        got = ext.test_e4m3x2_bf16_bcast(raw).view(torch.int16)

        byte_values = torch.arange(256, dtype=torch.uint8, device="cuda")
        lut = byte_values.view(torch.float8_e4m3fn).to(torch.float32).to(torch.bfloat16).view(torch.int16)
        lo = lut[raw.to(torch.long) & 0xFF]
        hi = lut[(raw.to(torch.long) >> 8) & 0xFF]
        want = torch.stack((lo, lo, hi, hi), dim=-1)
        torch.testing.assert_close(got, want, rtol=0, atol=0)

        # The E4M3 signed-zero and NaN encodings must retain the scalar-oracle policy.
        special = torch.tensor(
            [0x00, 0x80, 0x7F, 0xFF, 0x7F00, 0xFF80], dtype=torch.int32, device="cuda"
        ).to(torch.int16)
        special_got = ext.test_e4m3x2_bf16_bcast(special).view(torch.int16)
        special_lo = lut[special.to(torch.long) & 0xFF]
        special_hi = lut[(special.to(torch.long) >> 8) & 0xFF]
        special_want = torch.stack((special_lo, special_lo, special_hi, special_hi), dim=-1)
        torch.testing.assert_close(special_got, special_want, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gpu_persistent_two_stream_stress_and_occupancy_failure(self):
        cap = torch.cuda.get_device_capability()
        if cap < (12, 0):
            self.skipTest(f"SM120 required, got {cap}")

        from sglang.srt.layers.moe import sm120_lowm_moe

        ext = sm120_lowm_moe._load_ext()
        if ext is None:
            if os.environ.get("SGLANG_SM120_LOWM_REQUIRE_TEST_BINDINGS") == "1":
                self.fail("required persistent low-M extension was not built")
            self.skipTest("sm120_lowm_moe.so not built; set SGLANG_SM120_LOWM_MOE_SO")
        if not hasattr(ext, "forward_persistent"):
            if os.environ.get("SGLANG_SM120_LOWM_REQUIRE_TEST_BINDINGS") == "1":
                self.fail("required persistent low-M extension binding is unavailable")
            self.skipTest("persistent low-M extension is unavailable")

        dev = torch.device("cuda")
        streams = (torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev))
        workspaces = []
        for stream in streams:
            with torch.cuda.stream(stream):
                workspaces.append(sm120_lowm_moe._get_workspace(dev))
        self.assertIsNotNone(workspaces[0])
        self.assertIsNotNone(workspaces[1])
        self.assertIsNot(workspaces[0], workspaces[1])

        torch.manual_seed(73)
        w13 = torch.zeros((E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
        w2 = torch.zeros((E, H, I // 2), dtype=torch.uint8, device=dev)
        w13[:20].random_(0, 256)
        w2[:20].random_(0, 256)
        sf13 = torch.full(
            (E, 2 * I, H // 16), 0.5, dtype=torch.float32, device=dev
        ).to(torch.float8_e4m3fn)
        sf2 = torch.full(
            (E, H, I // 16), 0.5, dtype=torch.float32, device=dev
        ).to(torch.float8_e4m3fn)
        sf13 = _swizzle_128x4(sf13.view(torch.uint8)).view(torch.float8_e4m3fn)
        sf2 = _swizzle_128x4(sf2.view(torch.uint8)).view(torch.float8_e4m3fn)
        g1 = torch.full((E,), 0.02, dtype=torch.float32, device=dev)
        g2 = torch.full((E,), 0.02, dtype=torch.float32, device=dev)
        a1 = torch.tensor([0.5], dtype=torch.float32, device=dev)
        a2 = torch.tensor([0.5], dtype=torch.float32, device=dev)

        resident_ctas = 8
        max_resident = int(ext.query_max_persistent_ctas(dev.index or 0))
        self.assertLessEqual(resident_ctas, max_resident)

        def wait_stream(stream, timeout_s=30.0):
            event = torch.cuda.Event()
            with torch.cuda.stream(stream):
                event.record()
            deadline = time.monotonic() + timeout_s
            while not event.query():
                if time.monotonic() >= deadline:
                    self.fail(f"CUDA stream {stream.cuda_stream} exceeded {timeout_s}s watchdog")
                time.sleep(0.01)

        # Establish a deterministic eager reference for both boundary branches.
        refs = {}
        cases = {}
        case_events = {}
        for m in (1, 8):
            x = torch.randn((m, H), device=dev, dtype=torch.bfloat16).contiguous()
            ids = torch.stack(
                [torch.randperm(20, device=dev)[:TOPK] for _ in range(m)]
            ).to(torch.int32).contiguous()
            weights = torch.softmax(
                torch.randn((m, TOPK), device=dev, dtype=torch.float32), dim=-1
            ).contiguous()
            output = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
            cases[m] = (x, ids, weights)
            case_events[m] = torch.cuda.Event()
            case_events[m].record(torch.cuda.current_stream(dev))
            streams[0].wait_event(case_events[m])
            with torch.cuda.stream(streams[0]):
                ext.forward_persistent(
                    x,
                    ids,
                    weights,
                    w13,
                    sf13,
                    g1,
                    a1,
                    w2,
                    sf2,
                    g2,
                    a2,
                    output,
                    workspaces[0]["ws_int"],
                    workspaces[0]["ws_w"],
                    workspaces[0]["ws_act"],
                    workspaces[0]["ws_f32_out"],
                    workspaces[0]["ws_barrier"],
                    None,
                    None,
                    0.0,
                    1,
                    2,
                    64,
                    resident_ctas,
                    False,
                    True,
                )
            wait_stream(streams[0])
            refs[m] = output.clone()

        # M=1 finalize must loop the 20 required warps even below five CTAs.
        x, ids, weights = cases[1]
        streams[1].wait_event(case_events[1])
        for low_ctas in (1, 4, 5):
            low_output = torch.empty_like(refs[1])
            with torch.cuda.stream(streams[1]):
                ext.forward_persistent(
                    x,
                    ids,
                    weights,
                    w13,
                    sf13,
                    g1,
                    a1,
                    w2,
                    sf2,
                    g2,
                    a2,
                    low_output,
                    workspaces[1]["ws_int"],
                    workspaces[1]["ws_w"],
                    workspaces[1]["ws_act"],
                    workspaces[1]["ws_f32_out"],
                    workspaces[1]["ws_barrier"],
                    None,
                    None,
                    0.0,
                    1,
                    2,
                    64,
                    low_ctas,
                    False,
                    True,
                )
            wait_stream(streams[1])
            self.assertTrue(torch.equal(low_output, refs[1]), f"low CTAs={low_ctas}")

        # 1000 eager launches per stream, split across M=1 and M=8. Every
        # launch owns an output slot so no transient corruption is overwritten.
        outputs = [
            {m: [torch.empty_like(refs[m]) for _ in range(500)] for m in refs}
            for _ in streams
        ]
        for m in (1, 8):
            x, ids, weights = cases[m]
            for stream in streams:
                stream.wait_event(case_events[m])
            for repeat_idx in range(500):
                for stream_idx, stream in enumerate(streams):
                    with torch.cuda.stream(stream):
                        ext.forward_persistent(
                            x,
                            ids,
                            weights,
                            w13,
                            sf13,
                            g1,
                            a1,
                            w2,
                            sf2,
                            g2,
                            a2,
                            outputs[stream_idx][m][repeat_idx],
                            workspaces[stream_idx]["ws_int"],
                            workspaces[stream_idx]["ws_w"],
                            workspaces[stream_idx]["ws_act"],
                            workspaces[stream_idx]["ws_f32_out"],
                            workspaces[stream_idx]["ws_barrier"],
                            None,
                            None,
                            0.0,
                            1,
                            2,
                            64,
                            resident_ctas,
                            False,
                            True,
                        )
            for stream in streams:
                wait_stream(stream)
            for stream_idx in range(2):
                for output in outputs[stream_idx][m]:
                    self.assertTrue(torch.equal(output, refs[m]))

        # Two stream-local graphs, replayed 1000 times per graph, including M=8.
        graphs = {}
        graph_outputs = {}
        for stream_idx, stream in enumerate(streams):
            graph_outputs[stream_idx] = {}
            graphs[stream_idx] = {}
            for m in (1, 8):
                x, ids, weights = cases[m]
                graph_out = torch.empty_like(refs[m])
                graph_outputs[stream_idx][m] = graph_out
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        ext.forward_persistent(
                            x,
                            ids,
                            weights,
                            w13,
                            sf13,
                            g1,
                            a1,
                            w2,
                            sf2,
                            g2,
                            a2,
                            graph_out,
                            workspaces[stream_idx]["ws_int"],
                            workspaces[stream_idx]["ws_w"],
                            workspaces[stream_idx]["ws_act"],
                            workspaces[stream_idx]["ws_f32_out"],
                            workspaces[stream_idx]["ws_barrier"],
                            None,
                            None,
                            0.0,
                            1,
                            2,
                            64,
                            resident_ctas,
                            False,
                            True,
                        )
                    wait_stream(stream)
                    with torch.cuda.graph(graph, stream=stream):
                        ext.forward_persistent(
                            x,
                            ids,
                            weights,
                            w13,
                            sf13,
                            g1,
                            a1,
                            w2,
                            sf2,
                            g2,
                            a2,
                            graph_out,
                            workspaces[stream_idx]["ws_int"],
                            workspaces[stream_idx]["ws_w"],
                            workspaces[stream_idx]["ws_act"],
                            workspaces[stream_idx]["ws_f32_out"],
                            workspaces[stream_idx]["ws_barrier"],
                            None,
                            None,
                            0.0,
                            1,
                            2,
                            64,
                            resident_ctas,
                            False,
                            True,
                        )
                graphs[stream_idx][m] = graph

        for _ in range(1000):
            for m in (1, 8):
                for stream_idx, stream in enumerate(streams):
                    with torch.cuda.stream(stream):
                        graphs[stream_idx][m].replay()
            for stream in streams:
                wait_stream(stream)
            for stream_idx in range(2):
                for m in (1, 8):
                    self.assertTrue(torch.equal(graph_outputs[stream_idx][m], refs[m]))

        # The launch bounds permit at most six (M1) and four (M8) CTAs/SM, so
        # 7x the conservative minimum occupancy query is impossible for M1 too.

        x, ids, weights = cases[1]
        bad_output = torch.empty_like(refs[1])
        with torch.cuda.stream(streams[0]):
            with self.assertRaises(RuntimeError):
                ext.forward_persistent(
                    x,
                    ids,
                    weights,
                    w13,
                    sf13,
                    g1,
                    a1,
                    w2,
                    sf2,
                    g2,
                    a2,
                    bad_output,
                    workspaces[0]["ws_int"],
                    workspaces[0]["ws_w"],
                    workspaces[0]["ws_act"],
                    workspaces[0]["ws_f32_out"],
                    workspaces[0]["ws_barrier"],
                    None,
                    None,
                    0.0,
                    1,
                    2,
                    64,
                    max_resident * 7,
                    False,
                    True,
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gpu_routing_accuracy_and_cudagraph(self):
        cap = torch.cuda.get_device_capability()
        if cap < (12, 0):
            self.skipTest(f"SM120 required, got {cap}")

        from sglang.srt.layers.moe import sm120_lowm_moe

        ext = sm120_lowm_moe._load_ext()
        if ext is None:
            self.skipTest("sm120_lowm_moe.so not built; set SGLANG_SM120_LOWM_MOE_SO")

        dev = torch.device("cuda")
        ws = sm120_lowm_moe._get_workspace(dev)
        self.assertIsNotNone(ws)

        torch.manual_seed(42)
        # 1. Routing bit-parity across normal, P2, OEA-k6, L4-Q14 consensus, and VT!
        theta_q14 = int(round(0.14 * 16384.0))
        l4_cell = (3 | (theta_q14 << 16), 2 | (2 << 16))
        scenarios = [
            ("M1_norm", 1, None, None, 0.0),
            ("M4_p2", 4, None, None, 0.08),
            ("M8_k6", 8, None, (6, 2), 0.08),
            ("M16_L4cons", 16, None, l4_cell, 0.08),
            ("M16_VT3_L4cons", 16, 3, l4_cell, 0.08),
            ("M16_VT0_L4cons", 16, 0, l4_cell, 0.08),
            ("M32_p2", 32, None, None, 0.08),
            ("M48_p2", 48, None, None, 0.08),
            ("M64_p2", 64, None, None, 0.08),
        ]
        for name, m, vt_l, cell, tau in scenarios:
            # Concentrate experts into 0..40 so consensus/c_d>=9 buckets exercise thoroughly
            ids_t = torch.stack([torch.randperm(40, device=dev)[:TOPK] for _ in range(m)]).to(torch.int32).contiguous()
            w_t = torch.softmax(torch.randn((m, TOPK), device=dev, dtype=torch.float32), dim=-1).contiguous()
            vt_t = torch.tensor([vt_l], dtype=torch.int32, device=dev) if vt_l is not None else None
            oea_t = torch.tensor(list(cell), dtype=torch.int32, device=dev) if cell is not None else None

            ext.route_only(
                ids_t, w_t, ws["ws_int"], ws["ws_w"], vt_t, oea_t,
                tau, 1, 2, 64, True, False,
            )
            torch.cuda.synchronize()
            wi = ws["ws_int"].cpu().tolist()
            ww = ws["ws_w"].cpu().tolist()
            d_act = wi[0]
            act_e = wi[16 : 16 + d_act]
            r_start = wi[16 + E : 16 + E + d_act]
            r_cnt = wi[16 + 2 * E : 16 + 2 * E + d_act]
            p_tok = wi[16 + 3 * E :]

            got: dict[int, list[tuple[int, float]]] = {}
            for d in range(d_act):
                e_id = act_e[d]
                s0, cnt = r_start[d], r_cnt[d]
                got[e_id] = sorted((p_tok[s0 + k], ww[s0 + k]) for k in range(cnt))
            # Check 3-bucket LPT ordering: c>=9 before 3..8 before 1..2
            bkt = [0 if c >= 9 else (1 if c >= 3 else 2) for c in r_cnt]
            self.assertEqual(bkt, sorted(bkt), f"{name}: 3-bucket LPT order violated: {r_cnt}")

            ref = _ref_route_vtoea(ids_t.cpu().tolist(), w_t.cpu().tolist(), vt_L=vt_l, oea_cell=cell, prune_tau=tau)
            self.assertEqual(set(got.keys()), set(ref.keys()), f"{name}: active expert mismatch")
            for e_id in ref:
                self.assertEqual([t for t, _ in got[e_id]], [t for t, _ in sorted(ref[e_id])], f"{name}: e={e_id} tokens")

        # 2. Exact FP32 numerical parity (synthetic active expert pool 0..127 inside E=512 buffer)
        w13 = torch.zeros((E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
        w2 = torch.zeros((E, H, I // 2), dtype=torch.uint8, device=dev)
        w13[:128].random_(0, 256)
        w2[:128].random_(0, 256)
        # Positive finite E4M3 scales in [0.125, 1.5]
        sf13_lin = torch.full((E, 2 * I, H // 16), 0.5, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn).view(torch.uint8)
        sf2_lin = torch.full((E, H, I // 16), 0.5, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn).view(torch.uint8)
        sf13_lin[:128] = (0.25 + torch.rand((128, 2 * I, H // 16), device=dev)).to(torch.float8_e4m3fn).view(torch.uint8)
        sf2_lin[:128] = (0.25 + torch.rand((128, H, I // 16), device=dev)).to(torch.float8_e4m3fn).view(torch.uint8)
        sf13_swz = _swizzle_128x4(sf13_lin).view(torch.float8_e4m3fn)
        sf2_swz = _swizzle_128x4(sf2_lin).view(torch.float8_e4m3fn)

        g1 = torch.full((E,), 0.02, dtype=torch.float32, device=dev)
        g2 = torch.full((E,), 0.02, dtype=torch.float32, device=dev)
        a1 = torch.tensor([0.5], dtype=torch.float32, device=dev)
        a2 = torch.tensor([0.5], dtype=torch.float32, device=dev)

        # Cover dense high-c_d (pool=20: c_d up to >32) AND sparse mixed c_d=1/2/3+ (pool=64/128: exercises
        # unified in-kernel c_d<=2 GEMV + c_d>=3 TC paths simultaneously for both W8 and W4!)
        parity_cases = [
            (1, 20), (4, 20), (4, 40), (5, 20), (8, 20), (8, 64), (9, 20),
            (16, 20), (16, 128), (32, 20), (32, 128), (48, 20), (64, 20),
        ]
        for m, pool in parity_cases:
            x = (torch.randn((m, H), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
            ids_t = torch.stack([torch.randperm(pool, device=dev)[:TOPK] for _ in range(m)]).to(torch.int32).contiguous()
            w_t = torch.softmax(torch.randn((m, TOPK), device=dev, dtype=torch.float32), dim=-1).contiguous()
            out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)

            if (m, pool) == (1, 20):
                from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                    FlashInferCutlassMoeQuantInfo,
                )

                quant_info = FlashInferCutlassMoeQuantInfo(
                    quant_type="fp4",
                    w13_weight=w13,
                    w2_weight=w2,
                    quant_scales=[a1, sf13_swz, g1, a2, sf2_swz, g2],
                )
                runner_config = SimpleNamespace(
                    is_gated=True,
                    activation="silu",
                    moe_tp_size=1,
                    moe_ep_size=1,
                )
                with mock.patch.object(sm120_lowm_moe, "_ENABLED", True):
                    integrated = sm120_lowm_moe.maybe_run_sm120_lowm_moe(
                        x=x,
                        x_sf=None,
                        output=out,
                        output_dtype=torch.bfloat16,
                        topk_ids=ids_t,
                        topk_weights=w_t,
                        w13_weight=w13,
                        w2_weight=w2,
                        quant_scales=quant_info.quant_scales,
                        quant_info=quant_info,
                        runner_config=runner_config,
                        vt_lens=None,
                        oea_kwargs={},
                        enable_alltoall=False,
                        policy_kwargs={},
                    )
                self.assertIs(integrated, out, "eligible runtime hook fell back")
            else:
                ext.forward(
                    x, ids_t, w_t, w13, sf13_swz, g1, a1, w2, sf2_swz, g2, a2,
                    out, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                    None, None, 0.0, 1, 2, 64, 0, 2, True, True,
                )
            torch.cuda.synchronize()
            self.assertFalse(torch.isnan(out).any().item(), f"M={m}: NaN in output")
            self.assertFalse(torch.isinf(out).any().item(), f"M={m}: Inf in output")

            # Verify 100% bit-determinism across 20 runs!
            out_ref_det = out.clone()
            for r_idx in range(20):
                out.fill_(float("nan"))
                ext.forward(
                    x, ids_t, w_t, w13, sf13_swz, g1, a1, w2, sf2_swz, g2, a2,
                    out, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                    None, None, 0.0, 1, 2, 64, 0, 2, True, False,
                )
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(out, out_ref_det),
                    f"M={m}: non-deterministic output at run {r_idx}",
                )

            # Exact FP32 reference
            ref = torch.zeros((m, H), dtype=torch.float32, device=dev)
            x_f32 = x.to(torch.float32)
            active = sorted(set(ids_t.cpu().reshape(-1).tolist()))
            for e_id in active:
                w13_dq = _dequant_nvfp4_expert(w13[e_id], sf13_lin[e_id], float(g1[e_id]), float(a1[0]))
                w2_dq = _dequant_nvfp4_expert(w2[e_id], sf2_lin[e_id], float(g2[e_id]), float(a2[0]))
                w_up, w_gt = w13_dq[:I], w13_dq[I:]
                mask = ids_t == e_id
                rows_idx, cols_idx = mask.nonzero(as_tuple=True)
                xr = x_f32[rows_idx]
                u = xr @ w_up.t()
                g = xr @ w_gt.t()
                act = torch.nn.functional.silu(g) * u
                y = act @ w2_dq.t()
                ref.index_add_(0, rows_idx, y * w_t[rows_idx, cols_idx].unsqueeze(-1))

            out_f32 = out.to(torch.float32)
            rel_l2 = float((out_f32 - ref).norm() / (ref.norm() + 1e-8))
            cos = float(torch.nn.functional.cosine_similarity(out_f32.reshape(1, -1), ref.reshape(1, -1)).item())
            self.assertLess(rel_l2, 0.006, f"M={m}: relL2={rel_l2:.5f} >= 0.006")
            self.assertGreater(cos, 0.99998, f"M={m}: cos={cos:.6f} <= 0.99998")

        # 3. CUDA Graph capture + replay exact bit-parity (including the M=8 dispatch boundary)
        for m, vt_l in ((1, None), (4, 2), (8, 4), (16, 7), (64, 5)):
            x = torch.randn((m, H), device=dev, dtype=torch.bfloat16)
            ids_t = torch.stack([torch.randperm(20, device=dev)[:TOPK] for _ in range(m)]).to(torch.int32).contiguous()
            w_t = torch.softmax(torch.randn((m, TOPK), device=dev, dtype=torch.float32), dim=-1).contiguous()
            vt_t = (
                torch.tensor([vt_l] * (4 if m == 64 else 1), dtype=torch.int32, device=dev)
                if vt_l is not None
                else None
            )
            oea_t = torch.tensor(list(l4_cell), dtype=torch.int32, device=dev) if m <= 32 and vt_l is not None else None
            out_eager = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
            out_graph = torch.empty((m, H), dtype=torch.bfloat16, device=dev)

            ext.forward(
                x, ids_t, w_t, w13, sf13_swz, g1, a1, w2, sf2_swz, g2, a2,
                out_eager, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                vt_t, oea_t, 0.08 if vt_t is not None else 0.0, 1, 2, 64, 0, 2, True, False,
            )
            g_obj = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_obj):
                ext.forward(
                    x, ids_t, w_t, w13, sf13_swz, g1, a1, w2, sf2_swz, g2, a2,
                    out_graph, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                    vt_t, oea_t, 0.08 if vt_t is not None else 0.0, 1, 2, 64, 0, 2, True, False,
                )
            g_obj.replay()
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(out_eager, out_graph),
                f"CUDAGraph M={m} not bit-identical! max_abs={(out_eager.float() - out_graph.float()).abs().max().item()}",
            )


if __name__ == "__main__":
    unittest.main()
