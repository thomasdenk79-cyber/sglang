"""NVFP4 FP8-scratch launch plumbing (CPU only, no Triton launches).

Pins the wiring the numeric fidelity tests cannot see: the per-layer descale
(6 * global_scale) reaches the attention consumers, the gathers receive the
1/6 gather scale, the split-K CUDA-decode gate only opens for an NVFP4 pool
under the FP8 scratch, and an unknown scratch mode fails closed.
"""

import types
import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

HEADS, HALF_DIM, DIM = 2, 128, 256


def _module():
    from sglang.srt.layers.attention import qwen_sparse_attn_backend as qb

    return qb


def _backend(**attrs):
    obj = object.__new__(_module().QwenSparseAttnBackend)
    obj._fa2_scratch = {}
    obj._nvfp4_sparse_tables = {}
    obj._trtllm_sparse_tables = {}
    obj._trtllm_counters = {}
    obj._trtllm_workspace = None
    obj._cuda_graph_max_tokens = 0
    obj.compress_ratio = 1
    obj._uses_block_indices = lambda ti: False
    obj._nvfp4_scratch_dtype = torch.float8_e4m3fn
    obj._nvfp4_split_k_gate_inputs = (False, True, True, True, True)
    obj._nvfp4_split_k_requested = False
    obj._nvfp4_kv_plan_logged = True
    obj._qsa_fused_gather_counts = False
    obj._nvfp4_split_k_skip_notes = set()
    for key, value in attrs.items():
        setattr(obj, key, value)
    return obj


def _topk_indices(batch, topk, rows_valid=(37, 20)):
    idx = torch.full((batch, topk), -1, dtype=torch.int32)
    for r, n in enumerate(rows_valid):
        idx[r, :n] = torch.arange(n, dtype=torch.int32)
    return idx


def _scales():
    k_sf = torch.zeros(8, HEADS, DIM // 16, dtype=torch.uint8)
    v_sf = torch.zeros(8, HEADS, DIM // 16, dtype=torch.uint8)
    k_g = torch.tensor([0.75])
    v_g = torch.tensor([1.5])
    return (k_sf, v_sf, k_g, v_g)


class TestScratchModeAndGate(CustomTestCase):
    def test_fused_gather_counts_defaults_off(self):
        from sglang.srt.environ import envs

        with envs.SGLANG_OPT_QSA_FUSED_GATHER_COUNTS.override(False):
            self.assertFalse(envs.SGLANG_OPT_QSA_FUSED_GATHER_COUNTS.get())
            envs.SGLANG_OPT_QSA_FUSED_GATHER_COUNTS.clear()
            self.assertFalse(envs.SGLANG_OPT_QSA_FUSED_GATHER_COUNTS.get())

    def test_mtp_shared_selection_keeps_tail_after_padding(self):
        state = _module().QSAMTPSharedSparseIndices(
            layer_ids=[3], num_requests=2, token_topk=4, tail_width=3, device="cpu"
        )
        requests = torch.tensor([0, 1])
        selected = torch.tensor([[0, 1, -1, -1], [1, -1, 3, -1]])
        state.capture(selected, requests, torch.tensor([2, 4]), 3)

        for positions, expected in (
            ([4, 5], [[0, 1, 2, 3, 4, -1, -1], [1, 3, 4, 5, -1, -1, -1]]),
            ([2, 4], [[0, 1, 2, -1, -1, -1, -1], [1, 3, 4, -1, -1, -1, -1]]),
        ):
            result = state.lookup(requests, torch.tensor(positions), 3)
            self.assertEqual(result.tolist(), expected)
        self.assertTrue(torch.equal(state.indices[0, :2, :4], selected))

    def test_mtp_shared_selection_excludes_future_and_empty_slots(self):
        state = _module().QSAMTPSharedSparseIndices(
            layer_ids=[3], num_requests=2, token_topk=3, tail_width=2, device="cpu"
        )
        requests = torch.tensor([0, 1])
        selected = torch.tensor([[2, 0, 7], [-1, -1, -1]])
        state.capture(selected, requests, torch.tensor([3, 5]), 3)
        result = state.lookup(requests, torch.tensor([3, 0]), 3)
        self.assertEqual(result.tolist(), [[2, 0, 3, -1, -1], [-1] * 5])

    def test_scratch_is_bf16_unless_fp8_is_requested(self):
        from sglang.srt.environ import envs

        mode = envs.SGLANG_QSA_NVFP4_SCRATCH
        with mode.override("fp8"):
            self.assertIs(
                _module()._nvfp4_scratch_dtype_from_mode(mode.get()),
                torch.float8_e4m3fn,
            )
            mode.clear()
            self.assertIs(
                _module()._nvfp4_scratch_dtype_from_mode(mode.get()), torch.bfloat16
            )

    def test_scratch_mode_parses(self):
        qb = _module()
        self.assertIs(qb._nvfp4_scratch_dtype_from_mode("fp8"), torch.float8_e4m3fn)
        self.assertIs(qb._nvfp4_scratch_dtype_from_mode("bf16"), torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "fp8.*bf16"):
            qb._nvfp4_scratch_dtype_from_mode("fp4")

    def test_split_k_gate_only_fp8_nvfp4(self):
        qb = _module()
        args = (True, True, True, True, True)
        self.assertTrue(qb._nvfp4_sparse_decode_eligible(*args))
        for i in range(5):
            broken = list(args)
            broken[i] = False
            self.assertFalse(
                qb._nvfp4_sparse_decode_eligible(*broken),
                f"requirement {i} is not enforced",
            )

    def test_gather_scales_fp8_recipe(self):
        scales_in = _scales()
        scales, k_d, v_d = _backend()._nvfp4_fp8_gather_scales(scales_in)
        self.assertIs(scales[0], scales_in[0])
        self.assertIs(scales[1], scales_in[1])
        for got in scales[2:]:
            self.assertEqual(tuple(got.shape), (1,))
            self.assertTrue(torch.allclose(got, torch.full_like(got, 1 / 6)))
        self.assertEqual(tuple(k_d.shape), ())
        self.assertEqual(float(k_d), 0.75 * 6.0)
        self.assertEqual(float(v_d), 1.5 * 6.0)

    def test_gather_scales_bf16_mode_is_passthrough(self):
        scales_in = _scales()
        scales, k_d, v_d = _backend(
            _nvfp4_scratch_dtype=torch.bfloat16
        )._nvfp4_fp8_gather_scales(scales_in)
        self.assertEqual(scales, scales_in)
        self.assertIsNone(k_d)
        self.assertIsNone(v_d)

    def test_zero_global_scale_does_not_poison_scratch(self):
        # g=0 must give a zero gather scale (plain dequant yields zeros), not 0/0.
        scales, k_d, _ = _backend()._nvfp4_fp8_gather_scales(
            (_scales()[0], _scales()[1], torch.zeros(1), torch.ones(1))
        )
        self.assertEqual(float(scales[2]), 0.0)
        self.assertEqual(float(k_d), 0.0)

    def _hook_warning(self, scratch):
        import os
        from unittest import mock

        from sglang.srt.arg_groups import kv_cache_hook as hook

        cfg = types.SimpleNamespace(
            kv_cache_dtype="nvfp4",
            disaggregation_mode="null",
            enable_lmcache=False,
            attn_cp_size=1,
            enable_unified_cache_external_linker=False,
            enable_hierarchical_cache=False,
        )
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_ENABLE_QSA_SPARSE_DECODE_CUDA": "1",
                    "SGLANG_QSA_NVFP4_SCRATCH": scratch,
                },
            ),
            mock.patch.object(hook.logger, "warning") as warn,
        ):
            hook._check_qsa_kv4_compatibility(cfg)
        return [c.args[0] for c in warn.call_args_list if "SPARSE_DECODE" in c.args[0]]

    def test_hook_warns_on_bf16_scratch_only(self):
        self.assertEqual(self._hook_warning("fp8"), [])
        warned = self._hook_warning("bf16")
        self.assertEqual(len(warned), 1)
        self.assertIn("bf16", warned[0])


class TestTrtllmLaunchFolding(CustomTestCase):
    def _run(self, scratch_dtype, fused_counts=False, graph=False):
        qb = _module()
        obj = _backend(
            _nvfp4_scratch_dtype=scratch_dtype,
            _qsa_fused_gather_counts=fused_counts,
        )
        batch, q_heads, topk = 2, 4, 37
        q = torch.randn(batch, q_heads, DIM)
        k_buffer = torch.zeros(8, HEADS, HALF_DIM, dtype=torch.uint8)
        v_buffer = torch.zeros_like(k_buffer)
        req_to_token = torch.arange(8 * 96, dtype=torch.int32).reshape(8, 96)
        obj.req_to_token_pool = types.SimpleNamespace(req_to_token=req_to_token)
        metadata = types.SimpleNamespace(
            is_cuda_graph=graph,
            sequence_lengths=torch.tensor([90, 40], dtype=torch.int32),
            fa2_valid_counts=torch.full((batch,), -7, dtype=torch.int32)
            if graph
            else None,
            row_req_pool_indices=None,
        )
        forward_batch = types.SimpleNamespace(
            req_pool_indices=torch.tensor([3, 5], dtype=torch.int32),
            batch_size=batch,
        )
        layer = types.SimpleNamespace(scaling=0.125)
        topk_indices = torch.full((batch, topk), -1, dtype=torch.int32)
        topk_indices[0, :37] = torch.arange(37, dtype=torch.int32)
        topk_indices[1, :20] = torch.arange(20, dtype=torch.int32)
        launches = {}
        obj._trtllm_counters = {
            (batch, q_heads, q.device): torch.zeros(1, dtype=torch.uint8)
        }

        def fake_compact(*args, **kwargs):
            launches["compact"] = (args, kwargs)
            if kwargs["valid_counts"] is not None:
                kwargs["valid_counts"].copy_(
                    (topk_indices >= 0).sum(-1).to(torch.int32)
                )

        def fake_counts(seq_lens, indices, valid, b, t):
            launches["counts"] = True
            valid.copy_((indices[:b] >= 0).sum(-1).to(torch.int32))

        def fake_decode(**kwargs):
            launches["decode"] = kwargs
            return torch.full((batch, q_heads, DIM), 2.0)

        scales = _scales()
        orig = (
            qb.qwen_sparse_kv_extraction_compact_nvfp4_triton,
            qb.qwen_sparse_valid_counts_triton,
        )
        qb.qwen_sparse_kv_extraction_compact_nvfp4_triton = fake_compact
        qb.qwen_sparse_valid_counts_triton = fake_counts
        try:
            out = obj._forward_trtllm_sparse(
                q,
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                metadata,
                topk_indices,
                fake_decode,
                nvfp4=scales,
            )
        finally:
            qb.qwen_sparse_kv_extraction_compact_nvfp4_triton = orig[0]
            qb.qwen_sparse_valid_counts_triton = orig[1]
        return out, launches, q, scales

    def test_opt_in_counts_reach_paged_decode(self):
        for enabled, graph in ((False, False), (True, False), (True, True)):
            with self.subTest(enabled=enabled, graph=graph):
                _, launches, _, _ = self._run(torch.bfloat16, enabled, graph)
                counts = launches["decode"]["seq_lens"]
                self.assertEqual(counts.tolist(), [37, 20])
                self.assertEqual("counts" in launches, not enabled)
                self.assertIs(
                    launches["compact"][1]["valid_counts"],
                    counts if enabled else None,
                )

    def test_fp8_mode_reaches_kernels(self):
        out, launches, q, scales = self._run(torch.float8_e4m3fn)
        args, _ = launches["compact"]
        k_g_got, v_g_got = args[4], args[5]
        self.assertTrue(torch.allclose(k_g_got, torch.full_like(k_g_got, 1 / 6)))
        self.assertTrue(torch.allclose(v_g_got, torch.full_like(v_g_got, 1 / 6)))
        self.assertIs(args[11].dtype, torch.float8_e4m3fn)  # out_k
        self.assertIs(args[12].dtype, torch.float8_e4m3fn)  # out_v
        decode = launches["decode"]
        self.assertTrue(
            torch.equal(decode["query"], (q * (scales[2] * 6.0)).contiguous())
        )
        self.assertTrue(
            torch.allclose(out, torch.full_like(out, 2.0 * float(scales[3] * 6.0)))
        )

    def test_bf16_mode_is_bit_identical_passthrough(self):
        out, launches, q, scales = self._run(torch.bfloat16)
        args, _ = launches["compact"]
        self.assertIs(args[2], scales[0])  # same scale tensors, untouched
        self.assertIs(args[4], scales[2])  # raw global scale, no 1/6
        self.assertIs(args[11].dtype, q.dtype)
        self.assertTrue(torch.equal(launches["decode"]["query"], q.contiguous()))
        self.assertTrue(torch.all(out == 2.0))


class TestSplitKLaunchOnScratch(CustomTestCase):
    def _run(self, scratch_dtype=torch.float8_e4m3fn, q_heads=8):
        qb = _module()
        obj = _backend(_nvfp4_scratch_dtype=scratch_dtype, _cuda_graph_max_tokens=8)
        batch, topk = 2, 37
        q = torch.randn(batch, q_heads, DIM)
        k_buffer = torch.zeros(8, HEADS, HALF_DIM, dtype=torch.uint8)
        v_buffer = torch.zeros_like(k_buffer)
        obj.req_to_token_pool = types.SimpleNamespace(
            req_to_token=torch.arange(8 * 96, dtype=torch.int32).reshape(8, 96)
        )
        metadata = types.SimpleNamespace(
            is_cuda_graph=False,
            sequence_lengths=torch.tensor([90, 40], dtype=torch.int32),
            fa2_valid_counts=None,
            row_req_pool_indices=None,
        )
        forward_batch = types.SimpleNamespace(
            req_pool_indices=torch.tensor([3, 5], dtype=torch.int32),
            batch_size=batch,
        )
        layer = types.SimpleNamespace(scaling=0.125)
        topk_indices = torch.full((batch, topk), -1, dtype=torch.int32)
        topk_indices[0, :37] = torch.arange(37, dtype=torch.int32)
        topk_indices[1, :20] = torch.arange(20, dtype=torch.int32)
        launches = {}

        def fake_compact(*args, **kwargs):
            launches["compact"] = args

        def fake_counts(seq_lens, indices, valid, b, t):
            valid.copy_((indices[:b] >= 0).sum(-1).to(torch.int32))

        def fake_decode(**kwargs):
            launches["decode"] = kwargs
            return torch.ones(batch, q_heads, DIM)

        orig = (
            qb.qwen_sparse_kv_extraction_compact_nvfp4_triton,
            qb.qwen_sparse_valid_counts_triton,
            qb.qsa_sparse_decode,
        )
        qb.qwen_sparse_kv_extraction_compact_nvfp4_triton = fake_compact
        qb.qwen_sparse_valid_counts_triton = fake_counts
        qb.qsa_sparse_decode = fake_decode
        try:
            out = obj._forward_nvfp4_sparse_decode(
                q,
                layer,
                forward_batch,
                metadata,
                topk_indices,
                k_buffer,
                v_buffer,
                _scales(),
            )
        finally:
            (
                qb.qwen_sparse_kv_extraction_compact_nvfp4_triton,
                qb.qwen_sparse_valid_counts_triton,
                qb.qsa_sparse_decode,
            ) = orig
        return out, launches, q

    def test_identity_table_and_descale_reach_split_k(self):
        out, launches, q = self._run()
        decode = launches["decode"]
        stride = 64
        self.assertIs(decode["k_cache"].dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(decode["k_cache"].shape), (8 * stride, HEADS, DIM))
        slots = decode["req_to_token"]
        rows, cols = torch.arange(8)[:, None], torch.arange(stride)[None, :]
        self.assertTrue(torch.equal(slots, rows * stride + cols))
        self.assertTrue(
            torch.equal(
                decode["indices"],
                torch.arange(stride, dtype=torch.int32).expand(2, stride),
            )
        )
        self.assertTrue(
            torch.equal(
                decode["row_req_pool_indices"], torch.arange(2, dtype=torch.int32)
            )
        )
        self.assertEqual(decode["seq_lens"].tolist(), [37, 20])
        self.assertTrue(torch.allclose(decode["q"], q * (0.75 * 6.0)))
        self.assertTrue(torch.allclose(out, torch.full_like(out, 1.5 * 6.0)))

    def test_bf16_scratch_defers_to_trtllm_path(self):
        out, _, _ = self._run(scratch_dtype=torch.bfloat16)
        self.assertIsNone(out)

    def test_abi_rejects_cannot_express(self):
        out, _, _ = self._run(q_heads=8 * 17)  # q/kv ratio 17 > 16
        self.assertIsNone(out)

    def _run_graph(self, counts_buffer):
        qb = _module()
        obj = _backend(
            _nvfp4_scratch_dtype=torch.float8_e4m3fn, _cuda_graph_max_tokens=8
        )
        batch, topk = 2, 37
        q = torch.randn(batch, 8, DIM)
        k_buffer = torch.zeros(8, HEADS, HALF_DIM, dtype=torch.uint8)
        v_buffer = torch.zeros_like(k_buffer)
        obj.req_to_token_pool = types.SimpleNamespace(
            req_to_token=torch.arange(8 * 96, dtype=torch.int32).reshape(8, 96)
        )
        metadata = types.SimpleNamespace(
            is_cuda_graph=True,
            sequence_lengths=torch.tensor([90, 40], dtype=torch.int32),
            fa2_valid_counts=counts_buffer,
            row_req_pool_indices=None,
        )
        forward_batch = types.SimpleNamespace(
            req_pool_indices=torch.tensor([3, 5], dtype=torch.int32),
            batch_size=batch,
        )
        launches = {}

        def fake_compact(*args, **kwargs):
            launches["compact"] = args

        def fake_decode(**kwargs):
            launches["decode"] = kwargs
            return torch.ones(batch, 8, DIM)

        orig = (
            qb.qwen_sparse_kv_extraction_compact_nvfp4_triton,
            qb.qsa_sparse_decode,
        )
        qb.qwen_sparse_kv_extraction_compact_nvfp4_triton = fake_compact
        qb.qsa_sparse_decode = fake_decode
        try:
            out = obj._forward_nvfp4_sparse_decode(
                q,
                types.SimpleNamespace(scaling=0.125),
                forward_batch,
                metadata,
                _topk_indices(batch, topk),
                k_buffer,
                v_buffer,
                _scales(),
            )
        finally:
            (
                qb.qwen_sparse_kv_extraction_compact_nvfp4_triton,
                qb.qsa_sparse_decode,
            ) = orig
        return out, launches

    def test_graph_mode_fill_produces_valid_counts(self):
        # Bug regression (round-1 P0): under CUDA-graph capture the split-K path
        # must launch the valid-counts fill itself; a capture that skips it
        # replays a kernel reading a stale (typically zero) buffer forever.
        counts = torch.full((4,), 999, dtype=torch.int32)  # stale sentinel
        out, launches = self._run_graph(counts)
        self.assertIsNotNone(out)
        decode = launches["decode"]
        self.assertEqual(decode["seq_lens"].tolist(), [37, 20])
        self.assertEqual(decode["seq_lens"].data_ptr(), counts.data_ptr())
        self.assertEqual(counts[:2].tolist(), [37, 20])  # filled in place

    def test_graph_mode_without_counts_buffer_defers_to_trtllm(self):
        out, launches = self._run_graph(None)
        self.assertIsNone(out)
        self.assertNotIn("decode", launches)

    def test_identity_table_cache_is_bounded(self):
        # Bug regression (round-1 P2): the table cache keyed on the eager row
        # count grew without bound under drifting batch sizes; rows must round
        # up to shared capacity mirrors and the cache must evict.
        qb = _module()
        obj = _backend(_nvfp4_scratch_dtype=torch.float8_e4m3fn)
        for rows in range(1, 40):
            slots, columns, row_index = obj._nvfp4_sparse_decode_tables(rows, 32, "cpu")
            cap = slots.shape[0]
            self.assertGreaterEqual(cap, rows)
            self.assertTrue(
                cap & (cap - 1) == 0, f"rows {rows}: cap {cap} not a bucket"
            )
            self.assertEqual(tuple(row_index.shape), (cap,))
            self.assertLessEqual(
                len(obj._nvfp4_sparse_tables), qb._NVFP4_SPARSE_TABLE_CACHE
            )
        # rows inside one bucket share a single mirror (sliced by the caller)
        small = obj._nvfp4_sparse_decode_tables(5, 32, "cpu")
        big = obj._nvfp4_sparse_decode_tables(8, 32, "cpu")
        self.assertIs(small[0], big[0])
        # distinct strides are distinct keys; eviction caps the dict
        for stride in range(64, 64 * 41, 64):
            obj._nvfp4_sparse_decode_tables(2, stride, "cpu")
        self.assertLessEqual(
            len(obj._nvfp4_sparse_tables), qb._NVFP4_SPARSE_TABLE_CACHE
        )
        self.assertEqual(len(obj._nvfp4_sparse_tables), qb._NVFP4_SPARSE_TABLE_CACHE)


class TestNVFP4FA2FallbackDtype(CustomTestCase):
    def _run(self):
        qb = _module()
        obj = _backend(_nvfp4_scratch_dtype=torch.float8_e4m3fn)
        batch, topk = 2, 40
        q = torch.randn(batch, 8, DIM).to(torch.bfloat16)
        k_buffer = torch.zeros(8, HEADS, HALF_DIM, dtype=torch.uint8)
        v_buffer = torch.zeros_like(k_buffer)
        scales = _scales()
        obj.req_to_token_pool = types.SimpleNamespace(
            req_to_token=torch.arange(8 * 96, dtype=torch.int32).reshape(8, 96)
        )
        metadata = types.SimpleNamespace(
            is_cuda_graph=False,
            sequence_lengths=torch.tensor([90, 40], dtype=torch.int32),
            fa2_valid_counts=None,
            row_req_pool_indices=None,
        )
        forward_batch = types.SimpleNamespace(
            req_pool_indices=torch.tensor([3, 5], dtype=torch.int32),
            batch_size=batch,
        )
        seen = {}

        def fake_compact(*args):
            seen["compact"] = args

        def fake_cu_seqlens(seq_lens, indices, valid, cu_k, b, t):
            valid.copy_(torch.full((b,), 7, dtype=torch.int32))
            cu_k.copy_(torch.arange(b + 1, dtype=torch.int32) * 7)

        def fake_varlen(**kwargs):
            seen["varlen"] = kwargs
            return torch.full((batch, 8, DIM), 3.0, dtype=torch.bfloat16)

        orig = (
            qb.qwen_sparse_kv_extraction_compact_nvfp4_triton,
            qb.qwen_sparse_fa2_cu_seqlens_triton,
            qb._resolve_flash_attn_varlen_func,
        )
        qb.qwen_sparse_kv_extraction_compact_nvfp4_triton = fake_compact
        qb.qwen_sparse_fa2_cu_seqlens_triton = fake_cu_seqlens
        qb._resolve_flash_attn_varlen_func = lambda: fake_varlen
        try:
            out = obj._forward_fa2_fallback(
                q,
                types.SimpleNamespace(scaling=0.125),
                forward_batch,
                metadata,
                torch.zeros(batch, topk, dtype=torch.int32),
                k_buffer,
                v_buffer,
                HEADS,
                DIM,
                scales,
            )
        finally:
            (
                qb.qwen_sparse_kv_extraction_compact_nvfp4_triton,
                qb.qwen_sparse_fa2_cu_seqlens_triton,
                qb._resolve_flash_attn_varlen_func,
            ) = orig
        return out, seen, q, scales

    def test_fp8_scratch_mode_still_packs_bf16_for_varlen(self):
        # Bug regression (round-1 P1): flash_attn varlen (and the SM121 QSA
        # capture) require q/k/v in one dtype; feeding them the FP8 scratch
        # made every varlen-fallback decode raise, so this consumer must
        # override SGLANG_QSA_NVFP4_SCRATCH=fp8 and never descale.
        out, seen, q, scales = self._run()
        args = seen["compact"]
        self.assertIs(args[4], scales[2])  # raw global scales, no 1/6 gather
        self.assertIs(args[5], scales[3])
        self.assertIs(args[11].dtype, torch.bfloat16)
        self.assertIs(args[12].dtype, torch.bfloat16)
        self.assertIs(seen["varlen"]["k"], args[11])
        self.assertIs(seen["varlen"]["v"], args[12])
        self.assertIs(seen["varlen"]["q"], q)  # untouched: no k-descale fold
        self.assertTrue(bool((out == 3.0).all()))  # no v-descale fold


class TestNVFP4SplitKPlanLog(CustomTestCase):
    def test_gate_reason_names_first_unmet_requirement(self):
        f = _module()._nvfp4_sparse_decode_gate_reason
        self.assertIsNone(f(True, True, True, True, True))
        needles = [
            "SGLANG_ENABLE_QSA_SPARSE_DECODE_CUDA",
            "bf16",
            "not NVFP4",
            "SM120",
            "sharding",
        ]
        for i, needle in enumerate(needles):
            broken = [True] * 5
            broken[i] = False
            self.assertIn(needle, f(*broken), f"requirement {i} has no reason text")
        self.assertIn("SPARSE_DECODE_CUDA", f(False, False, False, False, False))

    def _obj(self, gate_inputs, requested=False, logged=False):
        return _backend(
            _nvfp4_scratch_dtype=(
                torch.float8_e4m3fn if gate_inputs[1] else torch.bfloat16
            ),
            _nvfp4_split_k_gate_inputs=tuple(gate_inputs),
            _nvfp4_split_k_requested=requested,
            _nvfp4_kv_plan_logged=logged,
        )

    def test_plan_log_reports_open_gate_once(self):
        qb = _module()
        obj = self._obj((True, True, True, True, True), requested=True)
        with self.assertLogs(qb.__name__, level="INFO") as cm:
            obj._log_nvfp4_kv_plan()
        self.assertTrue(
            any("scratch=fp8 split_k=on" in m for m in cm.output), cm.output
        )
        self.assertTrue(obj._nvfp4_kv_plan_logged)

    def test_requested_but_closed_gate_warns(self):
        qb = _module()
        obj = self._obj((True, False, True, True, True), requested=True)
        with self.assertLogs(qb.__name__, level="WARNING") as cm:
            obj._log_nvfp4_kv_plan()
        self.assertTrue(
            any(
                "split_k=off (SGLANG_QSA_NVFP4_SCRATCH is bf16)" in m for m in cm.output
            ),
            cm.output,
        )

    def test_split_k_skip_note_logs_once_per_reason(self):
        qb = _module()
        obj = self._obj((True, True, True, True, True))
        with self.assertLogs(qb.__name__, level="INFO") as cm:
            for _ in range(3):
                obj._note_nvfp4_split_k_skip("rows 3 != batch 2 (verify)")
        self.assertEqual(sum("rows 3 != batch 2" in m for m in cm.output), 1)


if __name__ == "__main__":
    unittest.main()
