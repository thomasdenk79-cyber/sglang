"""U2-P14: R6 shared-gate-early join is handed to the HC combine
(torch-free static checks)."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MOE = ROOT / "python/sglang/srt/models/qwen2_moe.py"
MODEL = ROOT / "python/sglang/srt/models/qwen4_exp.py"
HC = ROOT / "python/sglang/srt/layers/hyperconnection.py"


def _func(path, name, cls=None):
    src = path.read_text()
    tree = ast.parse(src)
    if cls is not None:
        tree = next(
            n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls
        )
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise AssertionError(f"{name} not found in {path}")


class TestSharedGateEarlyWiring(unittest.TestCase):
    def test_block_gate(self):
        src = MOE.read_text()
        self.assertIn("_SHARED_GATE_EARLY = envs.SGLANG_SHARED_GATE_EARLY.get()", src)
        self.assertIn("_shared_join_consumer = False", src)
        ok = _func(MOE, "_shared_gate_early_ok")
        for cond in (
            "self._shared_join_consumer",
            "not defer_finalize",
            "self.tp_size == 1",
            "_SHARED_GATE_EARLY_MAX_ROWS",
        ):
            self.assertIn(cond, ok)

    def test_forward_defers_join(self):
        body = _func(MOE, "forward", "Qwen2MoeSparseMoeBlock")
        self.assertIn("self._pending_shared_join = None", body)
        self.assertIn("self._pending_shared_join = (shared_output, early_gate)", body)
        self.assertLess(
            body.index("self._pending_shared_join = (shared_output"),
            body.index("fused_gate_sigmoid_mul_add("),
        )
        dual = _func(MOE, "forward_normal_dual_stream")
        self.assertIn("self._shared_expert_gate_early(hidden_states)", dual)

    def test_model_consumes_join(self):
        src = MODEL.read_text()
        self.assertIn("self.mlp._shared_join_consumer = True", src)
        body = _func(MODEL, "_ffn_combine")
        self.assertIn("_pending_shared_join", body)
        self.assertIn("shared_output, shared_gate", body)
        stage = _func(MODEL, "_run_ffn_stage")
        self.assertLess(
            stage.index("self.mlp._pending_shared_join = None"),
            stage.index("qwen4_decode_moe(\n"),
        )

    def test_hc_combine_takes_join(self):
        body = _func(HC, "combine", "GatedResidual")
        self.assertIn("shared_output=shared_output", body)
        self.assertIn("shared_gate=shared_gate", body)



class TestSharedGateEarlySpGuard(unittest.TestCase):
    def test_sp_path_excluded(self):
        src = (ROOT / "python/sglang/srt/models/qwen2_moe.py").read_text()
        body = src[src.index("def _shared_gate_early_ok"):]
        body = body[: body.index("\n    def ", 10)]
        self.assertIn("not get_forward().sp_active", body)

if __name__ == "__main__":
    unittest.main()
