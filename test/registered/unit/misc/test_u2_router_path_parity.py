"""U2-P14: router logits stay bf16 so SGLANG_ROUTER_FAST_TOPK reaches the
packed-key softmax router (torch-free static checks)."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MOE = ROOT / "python/sglang/srt/models/qwen2_moe.py"
TOPK = ROOT / "python/sglang/srt/layers/moe/topk.py"
RFAST = ROOT / "python/sglang/kernels/ops/moe/moe_router_softmax_fast.py"
GEMV = ROOT / "python/sglang/srt/layers/quantization/w8a16_gemv.py"


def _func(path, name):
    src = path.read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise AssertionError(f"{name} not found in {path}")


class TestRouterPathParity(unittest.TestCase):
    def test_bias_free_router_uses_bf16_gemv(self):
        body = _func(MOE, "_forward_router_logits")
        self.assertIn("if bias is None:", body)
        self.assertIn("return bf16_gemv(hidden_states, weight)", body)
        # The bias-free branch must come before the fp32-output router_gemv.
        self.assertLess(
            body.index("return bf16_gemv("), body.index("return router_gemv(")
        )
        self.assertIn("def bf16_gemv(", GEMV.read_text())

    def test_fast_topk_needs_bf16_logits(self):
        body = _func(RFAST, "covered")
        self.assertIn("scores.dtype == torch.bfloat16", body)

    def test_fused_topk_tries_rfast_first(self):
        body = _func(TOPK, "fused_topk")
        self.assertIn("if _router_fast_topk:", body)
        self.assertIn("_rfast.route_softmax_fast(", body)
        self.assertLess(
            body.index("_rfast.route_softmax_fast("),
            body.rindex("_jit_moe_fused_gate(\n                gating_output,\n                None,"),
        )


if __name__ == "__main__":
    unittest.main()
