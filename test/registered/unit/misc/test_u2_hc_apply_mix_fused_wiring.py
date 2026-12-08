"""U2-P14: R7 attention->FFN combine_then_mix seam stays wired
(torch-free static checks)."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MODEL = ROOT / "python/sglang/srt/models/qwen4_exp.py"
GATED = ROOT / "python/sglang/srt/layers/layer_boundary/residual/gated.py"
HC = ROOT / "python/sglang/srt/layers/hyperconnection.py"


def _func(path, name):
    src = path.read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise AssertionError(f"{name} not found in {path}")


class TestHcApplyMixFusedWiring(unittest.TestCase):
    def test_model_passes_callback(self):
        src = MODEL.read_text()
        self.assertIn("attn_fused=self._attn_combine_then_mix", src)
        body = _func(MODEL, "_attn_combine_then_mix")
        self.assertIn('"_apply_mix_fused"', body)
        self.assertIn("attn_tp_size != 1", body)
        self.assertIn("return None", body)
        self.assertIn(
            "self.attn_hyper_connection.combine_then_mix(\n"
            "            hidden_states, residuals, self.mlp_hyper_connection", body
        )

    def test_state_uses_callback(self):
        body = _func(GATED, "update_and_read_ffn_input")
        self.assertIn("self.attn_combine_then_mix(", body)

    def test_flag_sets_attr(self):
        src = HC.read_text()
        self.assertIn("envs.SGLANG_HC_APPLY_MIX_FUSED.get()", src)
        self.assertIn("self._apply_mix_fused = bool(self._gate_early)", src)


if __name__ == "__main__":
    unittest.main()
