"""Verify the ordinary-mode output arity against both pinned overlays, without CUDA."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


class TestCutlassChunkContract(unittest.TestCase):
    def test_ordinary_overlay_output_arity(self):
        runner = ROOT / "python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py"
        retry = next(node for node in ast.parse(runner.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name == "_call_cutlass_moe_with_oom_retry")
        check = next(node.test for node in ast.walk(retry) if isinstance(node, ast.If)
                     and ast.unparse(node.test).startswith("len(result)"))
        for variant in ("vt", "vtoea"):
            core = ROOT / "flashinfer-overlays" / variant / "flashinfer/fused_moe/core.py"
            op = next(node for node in ast.walk(ast.parse(core.read_text()))
                      if isinstance(node, ast.FunctionDef) and node.name == "cutlass_fused_moe"
                      and any("register_custom_op" in ast.unparse(d) for d in node.decorator_list))
            expr = op.body[-1].value
            self.assertEqual(ast.unparse(expr.test), "min_latency_mode")
            slots = expr.orelse.elts
            self.assertEqual(ast.unparse(slots[0]), "output")
            self.assertFalse(eval(compile(ast.Expression(check), str(runner), "eval"),
                                  {"result": slots}), variant)


if __name__ == "__main__":
    unittest.main()
