"""Static wiring gate for the FP8 W8A16 GEMV (SGLANG_FP8_W8A16_GEMV).

U2 carried layers/quantization/w8a16_gemv.py but Fp8LinearMethod never called
it, so the launcher flag had no reader. This pins the A05 reader without torch.
"""

import unittest
from pathlib import Path

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"


class TestU2Fp8W8A16GemvWiring(unittest.TestCase):
    def setUp(self):
        self.text = (SRT / "layers" / "quantization" / "fp8.py").read_text()

    def test_env_flag_read(self):
        self.assertIn(
            '_W8A16_GEMV_ENABLED = _os.environ.get("SGLANG_FP8_W8A16_GEMV", "0") == "1"',
            self.text,
        )

    def test_linear_apply_dispatches_to_gemv(self):
        cls = self.text.split("class Fp8LinearMethod(", 1)[1].split("\nclass ", 1)[0]
        self.assertIn("def _w8a16_gemv_ok(self, layer", cls)
        self.assertIn("def apply_into(", cls)
        apply = cls.split("    def apply(\n", 1)[1]
        marlin = apply.index("apply_fp8_marlin_linear")
        gemv = apply.index("if self._w8a16_gemv_ok(layer, x):")
        mx = apply.index("mxfp8_view = ")
        self.assertLess(marlin, gemv)
        self.assertLess(gemv, mx)
        self.assertIn("w8a16_gemv(x, layer.weight.t(), layer.weight_scale)", apply)

    def test_gemv_module_present(self):
        text = (SRT / "layers" / "quantization" / "w8a16_gemv.py").read_text()
        self.assertIn("def w8a16_gemv(", text)
        self.assertIn("out: Optional[torch.Tensor] = None", text)


class TestU2Fp8W8a16GemvPrealloc(unittest.TestCase):
    def test_scratch_preallocated_before_capture(self):
        from pathlib import Path

        text = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/srt/layers/quantization/fp8.py"
        ).read_text()
        body = text.split("    def process_weights_after_loading(self, layer: Module)", 1)[1]
        body = body.split("    def _w8a16_gemv_ok(", 1)[0]
        self.assertIn("prealloc(layer.weight.device)", body)


if __name__ == "__main__":
    unittest.main()
