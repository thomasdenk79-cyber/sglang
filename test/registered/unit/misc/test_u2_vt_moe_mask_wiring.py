"""U2-P13: VT verify-tail MoE masking stays wired (torch-free static checks)."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUNNER = ROOT / "python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py"
MODEL = ROOT / "python/sglang/srt/models/qwen4_exp.py"
VT = ROOT / "python/sglang/srt/speculative/vt_kernels.py"


def _func(path, name):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(path.read_text(), node)
    raise AssertionError(f"{name} not found in {path}")


class TestVtMoeMaskWiring(unittest.TestCase):
    def test_runner_masks_tail(self):
        src = RUNNER.read_text()
        self.assertIn("_VT_ENABLED = vt_tau() > 0", src)
        body = _func(RUNNER, "_run_flashinfer_cutlass")
        self.assertIn("vt_lens = active_lengths()", body)
        self.assertIn("mask_verify_tail_(topk_ids, topk_weights)", body)
        self.assertIn('{"vt_lens": vt_lens}', body)
        # The mask must run before the routes reach the CUTLASS call.
        self.assertLess(
            body.index("mask_verify_tail_(topk_ids"),
            body.index("_prepare_input("),
        )

    def test_model_enters_verify_context(self):
        body = _func(MODEL, "_run_ffn_stage")
        self.assertIn("verify_moe_context", body)
        self.assertIn("forward_mode.is_target_verify()", body)
        self.assertIn("forward_batch.batch_size == 1", body)
        self.assertIn("_VT_TAU > 0", body)

    def test_length_reaches_cutlass_only_for_supported_layout(self):
        from types import SimpleNamespace

        func = next(n for n in ast.walk(ast.parse(RUNNER.read_text()))
                    if isinstance(n, ast.FunctionDef) and n.name == "_run_flashinfer_cutlass")
        call = next(n for n in ast.walk(func) if isinstance(n, ast.Call)
                    and ast.unparse(n.func) == "_call_cutlass_moe_with_oom_retry")
        expansion, = [kw.value for kw in call.keywords if kw.arg is None]
        code = compile(ast.Expression(expansion), str(RUNNER), "eval")
        lens = object()
        for value, alltoall, ep, expected in (
            (lens, False, 1, {"vt_lens": lens}), (None, False, 1, {}),
            (lens, True, 1, {}), (lens, False, 2, {}),
        ):
            self.assertEqual(eval(code, {"vt_lens": value, "enable_alltoall": alltoall,
                                         "runner_config": SimpleNamespace(moe_ep_size=ep)}), expected)

    def test_mxfp4_route_masks_tail_and_passes_supported_lengths(self):
        from types import SimpleNamespace

        func = next(n for n in ast.walk(ast.parse(RUNNER.read_text()))
                    if isinstance(n, ast.FunctionDef)
                    and n.name == "_fused_experts_flashinfer_mxfp4_cutlass")
        body = ast.get_source_segment(RUNNER.read_text(), func)
        self.assertIn("vt_lens = active_lengths()", body)
        self.assertIn("mask_verify_tail_(topk_ids, topk_weights)", body)
        self.assertLess(body.index("mask_verify_tail_(topk_ids"),
                        body.index("_call_cutlass_moe_with_oom_retry("))
        call = next(n for n in ast.walk(func) if isinstance(n, ast.Call)
                    and ast.unparse(n.func) == "_call_cutlass_moe_with_oom_retry")
        expansion = [kw.value for kw in call.keywords if kw.arg is None
                     and "vt_lens" in ast.unparse(kw.value)]
        self.assertEqual(len(expansion), 1)
        code = compile(ast.Expression(expansion[0]), str(RUNNER), "eval")
        lens = object()
        for value, ep, expected in (
            (lens, 1, {"vt_lens": lens}), (None, 1, {}), (lens, 2, {})
        ):
            self.assertEqual(eval(code, {"vt_lens": value,
                                         "runner_config": SimpleNamespace(moe_ep_size=ep)}),
                             expected)

    def test_vt_helpers_exist(self):
        src = VT.read_text()
        for name in ("verify_moe_context", "active_lengths", "mask_verify_tail_"):
            self.assertIn(f"def {name}(", src)


if __name__ == "__main__":
    unittest.main()
