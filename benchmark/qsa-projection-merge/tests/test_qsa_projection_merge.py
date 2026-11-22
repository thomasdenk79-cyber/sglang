# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the QSA projection-merge gate.

These guard the *decision instrument*, not the engine: the merge must be
row-equivalent, must really remove one GEMM, must keep the MXFP8 scale layout
contract, and the gate must refuse a regression. No GPU, no checkpoint and no
engine change is required; run them before spending an owner GPU window.

    python3 -m pytest benchmark/qsa-projection-merge/tests -q
"""

import importlib.util
import sys
import unittest
from pathlib import Path

import torch

BENCH = Path(__file__).resolve().parents[1] / "bench_qsa_projection_merge.py"
PKG = Path(__file__).resolve().parents[3] / "python" / "sglang"
SRT = PKG / "srt"


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench_qsa_merge", BENCH)
    module = importlib.util.module_from_spec(spec)
    # @dataclass resolves string annotations through sys.modules, so the
    # module has to be registered before it is executed.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench()


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class TestMergeEquivalence(unittest.TestCase):
    """The merged GEMM must produce exactly the rows the two separate ones do."""

    K = 2560  # production hidden size, a multiple of the 32-wide MXFP8 group
    QKV_N = bench.DEFAULT_QKV_OUTPUT_SIZE
    IDX_N = bench.DEFAULT_INDEXER_OUTPUT_SIZE

    def setUp(self):
        torch.manual_seed(0)
        self.qkv = torch.randn(self.QKV_N, self.K, dtype=torch.bfloat16) * 0.02
        self.idx = torch.randn(self.IDX_N, self.K, dtype=torch.bfloat16) * 0.02
        self.x = torch.randn(4, self.K, dtype=torch.bfloat16)

    def test_shapes_are_the_production_ones(self):
        # 24 q heads * 2 (attn_output_gate) * 256 + 2 kv * 256 + 2 v * 256
        self.assertEqual(self.QKV_N, 12288 + 512 + 512)
        self.assertEqual(self.QKV_N + self.IDX_N, 13952)
        self.assertEqual(self.K % bench.MXFP8_K_GROUP, 0)

    def test_rows_match_after_concat(self):
        merged = torch.cat([self.qkv, self.idx], dim=0)
        a_qkv = self.x @ self.qkv.t()
        a_idx = self.x @ self.idx.t()
        b = self.x @ merged.t()
        self.assertTrue(torch.equal(b[:, : self.QKV_N], a_qkv))
        self.assertTrue(torch.equal(b[:, self.QKV_N :], a_idx))

    def test_unequal_n_does_not_leak(self):
        # A port that slices with the wrong N would mix indexer rows into qkv.
        merged = torch.cat([self.qkv, self.idx], dim=0)
        b = self.x @ merged.t()
        self.assertFalse(torch.equal(b[:, : self.IDX_N],
                                     b[:, self.QKV_N : self.QKV_N + self.IDX_N]))


class TestGemmAccounting(unittest.TestCase):
    """One GEMM instead of two is the whole premise; count the dispatches."""

    def setUp(self):
        torch.manual_seed(0)
        self.qkv = torch.randn(512, 128, dtype=torch.bfloat16)
        self.idx = torch.randn(64, 128, dtype=torch.bfloat16)
        self.merged = torch.cat([self.qkv, self.idx], dim=0)
        self.x = torch.randn(1, 128, dtype=torch.bfloat16)

    def _count(self, fn):
        from torch.utils._python_dispatch import TorchDispatchMode

        seen = []

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                # str(OpOverload) is "aten.mm.default"; the schema name is
                # "aten::mm". Match the latter, which is what stays stable.
                name = getattr(func, "_schema", None)
                name = name.name if name is not None else str(func)
                if name in ("aten::mm", "aten::linear", "aten::matmul"):
                    seen.append(name)
                return func(*args, **(kwargs or {}))

        with Mode():
            fn()
        return len(seen)

    def test_separate_two_merged_one(self):
        self.assertEqual(
            self._count(lambda: (self.x @ self.qkv.t(), self.x @ self.idx.t())), 2)
        self.assertEqual(self._count(lambda: self.x @ self.merged.t()), 1)


class TestMxfp8ScaleContract(unittest.TestCase):
    """Scale handling must stay 1x32-group correct under row concat."""

    K = 2560

    def _pack(self, n):
        """Valid F8_E4M3 codes (no NaN patterns) plus spread-out ue8m0 scales."""
        codes = torch.randn(n, self.K).clamp(-4, 4).to(torch.float8_e4m3fn)
        scale = torch.randint(120, 135, (n, self.K // bench.MXFP8_K_GROUP),
                              dtype=torch.uint8)
        return codes, scale

    def test_dequant_matches_the_engine_helper(self):
        from sglang.srt.layers.quantization.mxfp8_block_convert import (
            dequant_mxfp8_2d_to_bf16,
        )

        codes, scale = self._pack(16)
        mine = bench._dequant_mxfp8(codes, scale, torch)
        theirs = dequant_mxfp8_2d_to_bf16(codes, scale)
        self.assertTrue(torch.equal(mine, theirs))

    def test_row_scales_survive_concat(self):
        a_codes, a_scale = self._pack(8)
        b_codes, b_scale = self._pack(4)
        codes = torch.cat([a_codes, b_codes], dim=0)
        scale = torch.cat([a_scale, b_scale], dim=0)
        deq = bench._dequant_mxfp8(codes, scale, torch)
        self.assertTrue(torch.equal(
            deq[:8], bench._dequant_mxfp8(a_codes, a_scale, torch)))
        self.assertTrue(torch.equal(
            deq[8:], bench._dequant_mxfp8(b_codes, b_scale, torch)))


class TestGateLogic(unittest.TestCase):
    """The gate must not pass a regression, and must not be measured on CPU."""

    def _cmp(self, mode, m, sep, mrg, launches=None):
        return bench.Comparison(
            mode=mode, m=m, merged_n=bench.DEFAULT_QKV_OUTPUT_SIZE
            + bench.DEFAULT_INDEXER_OUTPUT_SIZE, k=bench.DEFAULT_HIDDEN_SIZE,
            separate_kernel_us=sep, merged_kernel_us=mrg, speedup=sep / mrg,
            separate_wall_us=sep, merged_wall_us=mrg, wall_speedup=sep / mrg,
            separate_launches=launches, merged_launches=launches)

    def _args(self, json_out="x.json"):
        return bench.parse_args(["--json-out", json_out])

    def test_gate_passes_when_faster_everywhere(self):
        cmps = [self._cmp("mxfp8", m, 20.0, 12.0) for m in (1, 2, 4, 8, 16)]
        self.assertTrue(bench._report_gate(cmps, self._args()))

    def test_gate_fails_on_decode_regression(self):
        good = [self._cmp("mxfp8", m, 20.0, 12.0) for m in (4, 8, 16)]
        bad = [self._cmp("mxfp8", 1, 20.0, 24.0)]  # merged slower at M=1
        self.assertFalse(bench._report_gate(good + bad, self._args()))

    def test_gate_fails_without_json_artifact(self):
        cmps = [self._cmp("mxfp8", m, 20.0, 12.0) for m in (1, 2)]
        self.assertFalse(bench._report_gate(cmps, self._args(json_out=None)))

    def test_gate_fails_when_launches_grow(self):
        cmps = [self._cmp("mxfp8", 1, 20.0, 12.0, launches=2),
                bench.Comparison(
                    mode="mxfp8", m=1, merged_n=13952, k=2560,
                    separate_kernel_us=20.0, merged_kernel_us=12.0, speedup=20 / 12,
                    separate_wall_us=20.0, merged_wall_us=12.0, wall_speedup=20 / 12,
                    separate_launches=2, merged_launches=3)]
        self.assertFalse(bench._report_gate(cmps, self._args()))

    def test_no_cuda_exits_two(self):
        if torch.cuda.is_available():
            self.skipTest("this host has a GPU")
        self.assertEqual(bench.main(["--modes", "bf16"]), 2)


class TestSourceStructure(unittest.TestCase):
    """Guards against porting into a tree that no longer looks like this one."""

    def test_indexer_projection_is_still_a_separate_linear(self):
        src = _read(SRT / "layers" / "attention" / "qsa" / "qsa_indexer.py")
        self.assertIn("index_qk_proj", src)
        self.assertIn("ReplicatedLinear", src)
        self.assertNotIn("fuse_indexer_projection", src)

    def test_indexer_overlap_threshold_is_configured(self):
        src = _read(SRT / "models" / "qwen4_exp.py")
        self.assertIn("_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD", src)

    def test_mtp_index_reuse_drops_the_target_indexer(self):
        # If this ever changes, the merge's savings are smaller than assumed.
        src = _read(SRT / "layers" / "attention" / "qwen_sparse_attn_backend.py")
        self.assertIn("should_reuse_mtp_sparse_indices", src)

    def test_qk_norm_rope_gate_is_already_fused(self):
        # vllm#57097's first half must not be ported a second time.
        src = _read(SRT / "models" / "qwen3_5.py")
        self.assertIn("fused_qk_gemma_rmsnorm_rope_gate", src)

    def test_indexer_prep_and_store_are_already_fused(self):
        src = _read(PKG / "kernels" / "ops" / "attention" / "qsa_indexer.py")
        self.assertIn("qsa_index_q_norm_rope_store", src)
        self.assertIn("qsa_index_k_compress_store", src)


if __name__ == "__main__":
    unittest.main()
