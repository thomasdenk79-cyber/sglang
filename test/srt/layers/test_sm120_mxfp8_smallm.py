"""Exactness of the SM120 small-M MXFP8 GEMM against FlashInfer CUTLASS.

Real Qwen3.8-Flash-Next MXFP8 projection shapes (TP1), M in 1..64, plus CUDA
graph replay. Exact mode (SGLANG_MXFP8_SMALLM=1) must be bit-identical; split-K
mode (=2) changes the fp32 summation order and is checked for a bounded bf16
ulp distance on outputs that are not cancellation residues.
"""

import os
import unittest

import torch


def _sm120():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12


# (N, K): GDN in_proj_qkvz, attention qkv_proj, GDN out_proj / attention o_proj,
# shared expert gate_up_proj, shared expert down_proj, indexer index_qk_proj.
SHAPES = [(16384, 2560), (13312, 2560), (2560, 6144), (1280, 2560), (2560, 640), (640, 2560)]
MS = [1, 2, 3, 4, 7, 8, 9, 12, 16, 17, 24, 31, 32, 48, 64]


def _bf16_ulp(a, b):
    ai = a.view(torch.int16).int()
    bi = b.view(torch.int16).int()
    ai = torch.where(ai < 0, -32768 - ai, ai)
    bi = torch.where(bi < 0, -32768 - bi, bi)
    return (ai - bi).abs()


@unittest.skipUnless(_sm120(), "SM120 only")
class TestSm120Mxfp8SmallM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from flashinfer import block_scale_interleave

        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

        torch.manual_seed(0)
        cls.q = staticmethod(flashinfer_mxfp8_quantize)
        cls.weights = {}
        for n, k in SHAPES:
            wb = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
            w, ws = flashinfer_mxfp8_quantize(wb, is_sf_swizzled_layout=False)
            ws = ws.view(n, k // 32).contiguous()
            cls.weights[(n, k)] = (w, ws, block_scale_interleave(ws).contiguous())

    def _run(self, mode, x, w, ws, wsw):
        from sglang.srt.layers.quantization.fp8_utils import (
            flashinfer_mxfp8_blockscaled_linear,
        )

        os.environ["SGLANG_MXFP8_SMALLM"] = str(mode)
        try:
            return flashinfer_mxfp8_blockscaled_linear(
                x, w, wsw, backend="cutlass", weight_scale_linear=ws
            )
        finally:
            os.environ.pop("SGLANG_MXFP8_SMALLM", None)

    def _check(self, mode):
        from sglang.kernels.ops.gemm.sm120_mxfp8_smallm import use_mxfp8_smallm

        worst = 0
        for (n, k), (w, ws, wsw) in self.weights.items():
            for m in MS:
                if not use_mxfp8_smallm(m, n, k, mode):
                    continue
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                x *= torch.rand(m, 1, device="cuda", dtype=torch.bfloat16) * 4
                ref = self._run(0, x, w, ws, wsw)
                out = self._run(mode, x, w, ws, wsw)
                if mode == 1:
                    self.assertTrue(torch.equal(ref, out), f"{n=} {k=} {m=}")
                else:
                    big = ref.float().abs() >= ref.float().abs().amax() * 1e-2
                    worst = max(worst, _bf16_ulp(ref, out)[big].max().item())
                    torch.testing.assert_close(out, ref, rtol=2e-2, atol=1e-2)
        return worst

    def test_exact_bitwise(self):
        self._check(1)

    def test_splitk_close(self):
        worst = self._check(2)
        self.assertLessEqual(worst, 2)

    def test_cuda_graph_replay(self):
        w, ws, wsw = self.weights[(2560, 6144)]
        x = torch.randn(12, 6144, device="cuda", dtype=torch.bfloat16)
        os.environ["SGLANG_MXFP8_SMALLM"] = "1"
        try:
            from sglang.srt.layers.quantization.fp8_utils import (
                flashinfer_mxfp8_blockscaled_linear,
            )

            fn = lambda: flashinfer_mxfp8_blockscaled_linear(
                x, w, wsw, backend="cutlass", weight_scale_linear=ws
            )
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fn()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y = fn()
            x.copy_(torch.randn_like(x))
            g.replay()
            torch.cuda.synchronize()
        finally:
            os.environ.pop("SGLANG_MXFP8_SMALLM", None)
        self.assertTrue(torch.equal(y, self._run(0, x, w, ws, wsw)))


if __name__ == "__main__":
    unittest.main()
