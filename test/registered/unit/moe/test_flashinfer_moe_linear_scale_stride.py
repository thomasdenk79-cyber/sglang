"""Regression guard for FlashInfer MoE linear activation-scale addressing."""
from pathlib import Path
import unittest


ROOT = Path(__file__).parents[4]
OVERLAYS = ("vt", "vtoea")


class TestFlashInferMoeLinearScaleStride(unittest.TestCase):
    def test_linear_input_uses_unpadded_column_stride(self):
        for overlay in OVERLAYS:
            path = (
                ROOT
                / "flashinfer-overlays"
                / overlay
                / "flashinfer/data/csrc/fused_moe/cutlass_backend"
                / "cutlass_fused_moe_kernels.cuh"
            )
            source = path.read_text()
            self.assertIn("int64_t const input_num_cols = 0", source, overlay)
            self.assertIn(
                "(input_num_cols ? input_num_cols : num_cols) / VecSize", source, overlay
            )
            self.assertIn(
                "fc1_act_sf_flat, input_sf, swizzled_input_sf, hidden_size", source, overlay
            )

    def test_swizzled_layout_keeps_padded_destination_stride(self):
        for overlay in OVERLAYS:
            source = (
                ROOT
                / "flashinfer-overlays"
                / overlay
                / "flashinfer/data/csrc/fused_moe/cutlass_backend"
                / "cutlass_fused_moe_kernels.cuh"
            ).read_text()
            self.assertIn("num_cols / VecSize,", source)
            self.assertIn("QuantizationSFLayout::SWIZZLED_128x4", source)


if __name__ == "__main__":
    unittest.main()
