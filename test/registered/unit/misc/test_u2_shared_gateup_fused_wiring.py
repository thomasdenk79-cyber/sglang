"""Static wiring gate for the fused shared-expert gate_up + SiLU GEMV.

SGLANG_SHARED_GATEUP_FUSED (A05 default "0") had no reader in U2. This pins
the Qwen2MoeMLP call site and the kernel entry points without importing torch.
"""

import unittest
from pathlib import Path

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"


class TestU2SharedGateupFusedWiring(unittest.TestCase):
    def setUp(self):
        self.text = (SRT / "models" / "qwen2_moe.py").read_text()

    def test_env_flag_read_with_a05_default(self):
        self.assertIn(
            '_SHARED_GATEUP_FUSED = os.environ.get("SGLANG_SHARED_GATEUP_FUSED", "0") == "1"',
            self.text,
        )

    def test_layer_gate_requires_w8a16_gemv(self):
        gate = self.text.split("def _gateup_fused_layer_ok(", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("_W8A16_GEMV_ENABLED", gate)
        self.assertIn("isinstance(method, Fp8LinearMethod)", gate)

    def test_mlp_forward_tries_fused_first(self):
        mlp = self.text.split("class Qwen2MoeMLP(", 1)[1].split("\nclass ", 1)[0]
        fwd = mlp.split("    def forward(", 1)[1]
        self.assertLess(
            fwd.index("fused = self._gateup_silu_fused(x)"),
            fwd.index("self.gate_up_proj(x)"),
        )
        self.assertIn("w8a16_gemv_silu_mul_supported(", mlp)

    def test_kernel_present(self):
        text = (SRT / "layers" / "quantization" / "w8a16_gemv.py").read_text()
        self.assertIn("def w8a16_gemv_silu_mul(", text)
        self.assertIn("def w8a16_gemv_silu_mul_supported(", text)


if __name__ == "__main__":
    unittest.main()
