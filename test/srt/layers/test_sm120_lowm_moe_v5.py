# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Correctness and determinism tests for opt-in SM120 low-M MoE v5 paths."""
from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

E, H, I, TOPK = 512, 2560, 640, 10


def _swizzle_128x4(scales: torch.Tensor) -> torch.Tensor:
    e, rows, blocks = scales.shape
    return (
        scales.view(e, rows // 128, 4, 32, blocks // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .view(e, rows, blocks)
    )


def _make_inputs(m: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pool = 24 if m >= 16 else 32
    x = torch.randn((m, H), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.5
    ids = torch.stack(
        [torch.randperm(pool, device="cuda", generator=gen)[:TOPK] for _ in range(m)]
    ).to(torch.int32)
    weights = torch.softmax(
        torch.randn((m, TOPK), dtype=torch.float32, device="cuda", generator=gen), dim=-1
    )
    w13 = torch.zeros((E, 2 * I, H // 2), dtype=torch.uint8, device="cuda")
    w2 = torch.zeros((E, H, I // 2), dtype=torch.uint8, device="cuda")
    w13[:pool] = torch.randint(0, 256, (pool, 2 * I, H // 2), device="cuda", generator=gen)
    w2[:pool] = torch.randint(0, 256, (pool, H, I // 2), device="cuda", generator=gen)
    sf13 = torch.full((E, 2 * I, H // 16), 0.5, dtype=torch.float32, device="cuda")
    sf2 = torch.full((E, H, I // 16), 0.5, dtype=torch.float32, device="cuda")
    sf13[:pool] = 0.25 + torch.rand((pool, 2 * I, H // 16), device="cuda", generator=gen)
    sf2[:pool] = 0.25 + torch.rand((pool, H, I // 16), device="cuda", generator=gen)
    sf13 = _swizzle_128x4(sf13.to(torch.float8_e4m3fn).view(torch.uint8)).view(torch.float8_e4m3fn)
    sf2 = _swizzle_128x4(sf2.to(torch.float8_e4m3fn).view(torch.uint8)).view(torch.float8_e4m3fn)
    g1 = torch.full((E,), 0.02, dtype=torch.float32, device="cuda")
    g2 = torch.full((E,), 0.02, dtype=torch.float32, device="cuda")
    a1 = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    a2 = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    return x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    b = expected.float().reshape(-1)
    cosine = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    relative = ((a - b).norm() / (b.norm() + 1e-12)).item()
    return float(cosine), float(relative)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestSm120LowMMoeV5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.get_device_capability() < (12, 0):
            raise unittest.SkipTest(f"SM120 required, got {torch.cuda.get_device_capability()}")
        from sglang.srt.layers.moe import sm120_lowm_moe

        cls.moe = sm120_lowm_moe
        cls.ext = sm120_lowm_moe._load_ext()
        if cls.ext is None:
            raise unittest.SkipTest("sm120_lowm_moe.so is unavailable")
        cls.ws = sm120_lowm_moe._get_workspace(torch.device("cuda"))

    def _v2(self, args, check_inputs=True):
        x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2 = args
        output = torch.empty_like(x)
        self.ext.forward(
            x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2,
            output, self.ws["ws_int"], self.ws["ws_w"], self.ws["ws_act"], self.ws["ws_f32_out"],
            None, None, 0.08, 1, 2, 64, 0, 2, True, check_inputs,
        )
        return output

    def test_persistent_matches_v2_and_is_deterministic(self):
        ctas = self.moe._get_persistent_ctas(torch.device("cuda"), self.ext)
        self.assertGreaterEqual(ctas, 188)
        for m in (1, 4, 8):
            args = _make_inputs(m, 100 + m)
            reference = self._v2(args)
            x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2 = args
            output = torch.empty_like(x)
            self.ext.forward_persistent(
                x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2,
                output, self.ws["ws_int"], self.ws["ws_w"], self.ws["ws_act"], self.ws["ws_f32_out"],
                self.ws["ws_barrier"], None, None, 0.08, 1, 2, 64, ctas, False, True,
            )
            torch.cuda.synchronize()
            cosine, relative = _relative_error(output, reference)
            self.assertGreater(cosine, 0.9999, f"M={m}: cosine={cosine}, rel={relative}")
            self.assertLess(relative, 0.001 if m <= 4 else 0.008)
            first = output.clone()
            for run in range(20):
                output.zero_()
                self.ext.forward_persistent(
                    x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2,
                    output, self.ws["ws_int"], self.ws["ws_w"], self.ws["ws_act"], self.ws["ws_f32_out"],
                    self.ws["ws_barrier"], None, None, 0.08, 1, 2, 64, ctas, False, False,
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(output, first), f"M={m}, run={run} is non-deterministic")

    def test_fp4_tc_v3_matches_v2_and_is_deterministic(self):
        for m in (16, 32, 52):
            args = _make_inputs(m, 200 + m)
            reference = self._v2(args)
            x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2 = args
            output = torch.empty_like(x)
            self.ext.forward_v3(
                x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2,
                output, self.ws["ws_int"], self.ws["ws_w"], self.ws["ws_act"],
                self.ws["ws_act_fp4"], self.ws["ws_act_sf"], self.ws["ws_x_fp4"],
                self.ws["ws_x_sf"], self.ws["ws_x_inv_gs"], self.ws["ws_f32_out"],
                None, None, 0.08, 1, 2, 64, 0, True, True,
            )
            torch.cuda.synchronize()
            cosine, relative = _relative_error(output, reference)
            self.assertGreater(cosine, 0.985, f"M={m}: cosine={cosine}, rel={relative}")
            self.assertLess(relative, 0.18, f"M={m}: cosine={cosine}, rel={relative}")
            first = output.clone()
            for run in range(20):
                output.zero_()
                self.ext.forward_v3(
                    x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2,
                    output, self.ws["ws_int"], self.ws["ws_w"], self.ws["ws_act"],
                    self.ws["ws_act_fp4"], self.ws["ws_act_sf"], self.ws["ws_x_fp4"],
                    self.ws["ws_x_sf"], self.ws["ws_x_inv_gs"], self.ws["ws_f32_out"],
                    None, None, 0.08, 1, 2, 64, 0, True, False,
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(output, first), f"M={m}, run={run} is non-deterministic")


if __name__ == "__main__":
    unittest.main()
