"""Wide-verify fast paths (QFN-T1-WIDE-VERIFY): W8A16 17..128 rows and HC MIX2 17..128 rows.

Run: python -m unittest test.srt.layers.test_wide_verify (GPU required).
"""

import os

os.environ.setdefault("QWEN_EP_HC_WIDE", "1")
os.environ.setdefault("QWEN_J_WIDE_FP8LIN", "1")
os.environ.setdefault("QWEN_I_WIDE_LMHEAD", "1")

import unittest

import torch

HC, HS, LR, EPS = 4, 2560, 320, 1e-6
K = HC * HS
WIDE_ROWS = (17, 24, 32, 33, 48, 64, 65, 96, 128)


def _bf16_ulp(t: torch.Tensor) -> torch.Tensor:
    t = t.float().abs().clamp_min(2.0**-126)
    return torch.exp2(torch.floor(torch.log2(t)) - 7)


def _within_ulps(a: torch.Tensor, b: torch.Tensor, ulps: int = 1):
    """Summation-order equivalence: |a - b| <= ulps bf16 ulps of the larger magnitude,
    or <= 2^-12 of the row's max magnitude (fp32 cancellation floor for results near 0).
    Returns (ok, max diff, bit-equal share)."""
    diff = (a.float() - b.float()).abs()
    mag = torch.maximum(a.float().abs(), b.float().abs())
    floor = mag.amax(dim=-1, keepdim=True) * 2.0**-12
    bound = torch.maximum(ulps * _bf16_ulp(mag), floor)
    return bool((diff <= bound).all()), diff.max().item(), torch.eq(a, b).float().mean().item()


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestW8A16Wide(unittest.TestCase):
    SHAPES = ((2560, 6144), (16384, 2560), (13312, 2560), (1280, 2560), (2560, 640), (248320, 2560))

    def _weights(self, n, k, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        w = torch.empty(n, k, device="cuda", dtype=torch.float8_e4m3fn)
        for i in range(0, n, 8192):  # chunked: the GPU may be shared with a server
            rows = min(8192, n - i)
            w[i:i + rows] = (torch.randn(rows, k, device="cuda", generator=g) * 0.05).to(w.dtype)
        s = torch.rand(n, device="cuda", generator=g) * 0.02 + 0.001
        return w, s

    def test_matches_fp32_reference_and_gemv(self):
        from sglang.kernels.ops.gemm import hillclimb_wide_gemm as hw
        from sglang.srt.layers.quantization.w8a16_gemv import prealloc, w8a16_gemv

        dev = torch.device("cuda")
        prealloc(dev)
        hw.prealloc(dev)
        stats = []
        for n, k in self.SHAPES:
            w, s = self._weights(n, k, n + k)
            for m in WIDE_ROWS:
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                self.assertTrue(hw.supported(x, w, s))
                y = hw.w8a16_gemv_wide(x, w, s)
                ref = torch.cat(
                    [(x.float() @ w[i:i + 8192].float().t() * s[i:i + 8192]) for i in range(0, n, 8192)],
                    dim=1,
                ).to(torch.bfloat16)
                # Same epilogue as the GEMV (fp32 acc * scale -> bf16); only the
                # fp32 summation order differs, so at most 1 bf16 ulp.
                ok, dmax, eq = _within_ulps(y, ref)
                self.assertTrue(ok, (n, k, m, dmax))
                gemv = torch.cat([w8a16_gemv(x[i:i + 16], w, s) for i in range(0, m, 16)])
                ok, dmax, eq = _within_ulps(y, gemv)
                self.assertTrue(ok, (n, k, m, dmax))
                stats.append(eq)
            del w
            torch.cuda.empty_cache()
        print(f"W8A16 wide vs GEMV: bit-equal share min {min(stats):.4f}")

    def test_row_bounds(self):
        from sglang.kernels.ops.gemm import hillclimb_wide_gemm as hw

        w, s = self._weights(1280, 2560, 1)
        for m, ok in ((16, False), (17, True), (128, True), (129, False)):
            x = torch.randn(m, 2560, device="cuda", dtype=torch.bfloat16)
            self.assertEqual(hw.supported(x, w, s), ok, m)

    def test_cuda_graph(self):
        from sglang.kernels.ops.gemm import hillclimb_wide_gemm as hw

        hw.prealloc(torch.device("cuda"))
        w, s = self._weights(2560, 6144, 7)
        xs = [torch.randn(m, 6144, device="cuda", dtype=torch.bfloat16) for m in (48, 64, 128)]
        eager = [hw.w8a16_gemv_wide(x, w, s) for x in xs]
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = [hw.w8a16_gemv_wide(x, w, s) for x in xs]
        g.replay()
        torch.cuda.synchronize()
        for a, b in zip(outs, eager):
            self.assertTrue(torch.equal(a, b))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestHCMix2Wide(unittest.TestCase):
    def setUp(self):
        from sglang.srt.layers.hc_mix2_triton import quantize_hc_mix2_weights_fp8

        torch.manual_seed(1234)
        self.norm_w = torch.randn(K, device="cuda", dtype=torch.bfloat16) * 0.02
        w_down = torch.randn(LR, K, device="cuda", dtype=torch.bfloat16) * 0.02
        w_up = torch.randn(K, LR, device="cuda", dtype=torch.bfloat16) * 0.02
        self.fp8 = quantize_hc_mix2_weights_fp8(w_down, w_up)

    def _mix(self, x):
        from sglang.srt.layers.hc_mix2_triton import hc_norm_mix2

        wd, sd, wu, su = self.fp8
        return hc_norm_mix2(x, self.norm_w, EPS, wd, wu, HC, HS, None, sd, su)

    def _chunked(self, x):
        parts = [self._mix(x[i:i + 16]) for i in range(0, x.shape[0], 16)]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])

    def test_matches_16_row_path(self):
        from sglang.srt.layers.hc_mix2_triton import hc_mix2_max_rows, hc_norm_mix2_supported

        self.assertEqual(hc_mix2_max_rows(), 128)
        wd, _, wu, _ = self.fp8
        worst, min_eq = 0.0, 1.0
        for rows in WIDE_ROWS:
            x = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16)
            self.assertTrue(hc_norm_mix2_supported(x, self.norm_w, wd, wu, HC, HS))
            mixed, normed = self._mix(x)
            ref_mixed, ref_normed = self._chunked(x)
            # K0 is per (row, branch): normed is bit-identical.
            self.assertTrue(torch.equal(normed, ref_normed), rows)
            # t_raw is a device-scope atomic split-K sum (order not reproducible
            # even on the 16-row path), so mixed agrees within 1 bf16 ulp.
            ok, dmax, eq = _within_ulps(mixed, ref_mixed)
            self.assertTrue(ok, (rows, dmax))
            worst = max(worst, dmax)
            min_eq = min(min_eq, eq)
        print(f"HC MIX2 wide vs 16-row chunks: max |diff| {worst:.3e}, bit-equal share min {min_eq:.4f}")
        x = torch.randn(129, K, device="cuda", dtype=torch.bfloat16)
        self.assertFalse(hc_norm_mix2_supported(x, self.norm_w, wd, wu, HC, HS))

    def test_cuda_graph(self):
        xs = [torch.randn(r, K, device="cuda", dtype=torch.bfloat16) for r in (24, 64, 128)]
        for x in xs:
            self._mix(x)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = [self._mix(x) for x in xs]
        for x in xs:
            x.copy_(torch.randn_like(x))
        g.replay()
        torch.cuda.synchronize()
        for x, (mixed, normed) in zip(xs, outs):
            ref_mixed, ref_normed = self._chunked(x)
            self.assertTrue(torch.equal(normed, ref_normed))
            self.assertTrue(_within_ulps(mixed, ref_mixed)[0])


if __name__ == "__main__":
    unittest.main()
