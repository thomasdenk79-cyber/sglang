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
    def test_cross_layer_eligibility_uses_model_ple_numbering(self):
        from types import SimpleNamespace

        tree = ast.parse(MODEL.read_text())
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"_has_ple", "_can_defer_hc_to_next_layer"}]
        ns = {}
        exec(compile(tree, str(MODEL), "exec"), ns)
        config = SimpleNamespace(num_hidden_layers=5, ple_layer_ids=[3])
        can_defer = ns["_can_defer_hc_to_next_layer"]
        self.assertEqual([can_defer(config, i, pp_size=1, start_layer=0, end_layer=5)
                          for i in range(5)], [True, False, True, True, False])
        self.assertFalse(can_defer(config, 2, pp_size=2, start_layer=0, end_layer=3))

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

    def test_mix2_provider_is_complete_and_import_is_guarded(self):
        tree = ast.parse(HC.read_text())
        provider = "sglang.srt.layers.hc_mix2_triton"
        imports = [node for node in ast.walk(tree)
                   if isinstance(node, ast.ImportFrom) and node.module == provider]
        required = {alias.name for node in imports for alias in node.names}
        module = ast.parse(HC.with_name("hc_mix2_triton.py").read_text())
        defined = {node.name for node in module.body if isinstance(node, ast.FunctionDef)}
        self.assertFalse(required - defined, required - defined)

        # A non-null gate slot does not imply MIX2: mix() also produces
        # partials on the plain split-gate route in the exact profile.
        seam = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                    and node.name == "combine_then_mix")
        guard = next(node for node in seam.body if isinstance(node, ast.If)
                     and any(imp in node.body for imp in imports))
        self.assertIn("next_hc._mix2_supported(hyper_input)", ast.unparse(guard.test))


if __name__ == "__main__":
    unittest.main()
