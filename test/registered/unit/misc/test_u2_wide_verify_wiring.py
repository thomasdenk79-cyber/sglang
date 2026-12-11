"""Static CPU gate for the opt-in wide-verify paths (QFN-T1-WIDE-VERIFY).

The numeric and CUDA-graph proofs live in ``test/srt/layers/test_wide_verify.py``
and require a GPU.  This gate keeps the default-off launch wiring honest on
hosts without torch: every fast path must remain behind its explicit flag, the
wide FP8 path must run only after the narrow W8A16 GEMV refuses a shape, and
HC MIX2 must advertise its row ceiling from the same switch used by dispatch.
"""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PY = ROOT / "python" / "sglang"


class TestU2WideVerifyWiring(unittest.TestCase):
    def read(self, *parts: str) -> str:
        return (PY / Path(*parts)).read_text(encoding="utf-8")

    def test_fp8_wide_flags_are_explicit_and_default_off(self):
        text = self.read("kernels", "ops", "gemm", "hillclimb_wide_gemm.py")
        self.assertIn('MIN_M = 17', text)
        self.assertIn('MAX_M = 128', text)
        self.assertIn('_flag("QWEN_J_WIDE_FP8LIN")', text)
        self.assertIn('_flag("QWEN_I_WIDE_LMHEAD")', text)
        self.assertIn('os.environ.get(name, "0")', text)

    def test_fp8_method_gates_and_orders_wide_dispatch(self):
        text = self.read("srt", "layers", "quantization", "fp8.py")
        self.assertIn('QWEN_J_WIDE_FP8LIN', text)
        self.assertIn('QWEN_I_WIDE_LMHEAD', text)
        self.assertIn('def _is_lm_head(layer)', text)
        self.assertIn('def _w8a16_wide_tag(', text)
        cls = text.split("class Fp8LinearMethod(", 1)[1].split("\nclass ", 1)[0]
        apply = cls.split("    def apply(\n", 1)[1]
        gemv = apply.index("if self._w8a16_gemv_ok(layer, x):")
        wide = apply.index("wide_tag = self._w8a16_wide_tag(layer, x)")
        kernel = apply.index("w8a16_gemv_wide(x, layer.weight.t(), layer.weight_scale")
        self.assertLess(gemv, wide)
        self.assertLess(wide, kernel)
        process = cls.split("    def process_weights_after_loading(self, layer: Module)", 1)[1]
        process = process.split("    def _w8a16_gemv_ok(", 1)[0]
        self.assertIn("hillclimb_wide_gemm.prealloc(layer.weight.device)", process)

    def test_hc_mix2_uses_one_row_ceiling_for_support_and_dispatch(self):
        mix = self.read("srt", "layers", "hc_mix2_triton.py")
        hyper = self.read("srt", "layers", "hyperconnection.py")
        self.assertIn('QWEN_EP_HC_WIDE', mix)
        self.assertIn('_HC_MIX2_WIDE_MAX_ROWS = 128', mix)
        self.assertIn('def hc_mix2_max_rows()', mix)
        self.assertIn('1 <= hyper_input.shape[0] <= hc_mix2_max_rows()', mix)
        self.assertIn('rows_pad = _rows_bucket(rows)', mix)
        self.assertIn('config = _wide_config(config, rows_pad)', mix)
        self.assertIn('hc_mix2_max_rows', hyper)
        self.assertIn('1 <= hyper_input.shape[0] <= hc_mix2_max_rows()', hyper)


if __name__ == "__main__":
    unittest.main()
