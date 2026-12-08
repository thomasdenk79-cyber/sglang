"""Run the quantized head's real selection code without an accelerator."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[4]


class TestDraftLogitsBuffer(unittest.TestCase):
    def test_direct_output_and_stock_fallback(self):
        path = ROOT / 'python/sglang/srt/layers/logits_processor.py'
        tree = ast.parse(path.read_text())
        head = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                    and n.name == '_compute_lm_head')
        tree.body = [ast.parse('from __future__ import annotations').body[0], head]
        ns = dict(torch=SimpleNamespace(float32='fp32'), should_apply_lm_head_quant_method=lambda *_: True)
        exec(compile(tree, str(path), 'exec'), ns)
        for enabled, scale, tp, dp, width, bias, direct in (
            (True, None, False, False, 64, None, True),
            (False, None, False, False, 64, None, False),
            (True, 0.5, False, False, 64, None, False),
            (True, None, True, False, 64, None, False),
            (True, None, False, True, 64, None, False),
            (True, None, False, False, 65, None, False),
            (True, None, False, False, 64, object(), False),
        ):
            ns['_DRAFT_LOGITS_OUT'] = enabled
            proc = SimpleNamespace(logit_scale=scale, do_tensor_parallel_all_gather=tp,
                                   do_tensor_parallel_all_gather_dp_attn=dp, vocab_size=64)
            buf = SimpleNamespace(dim=lambda: 2, dtype='fp32', stride=lambda _: 1, shape=(1, width))
            method = Mock()
            method.apply_into.return_value = buf
            result = ns['_compute_lm_head'](proc, object(), SimpleNamespace(quant_method=method), bias, out=buf)
            self.assertIs(result, buf if direct else method.apply.return_value)
            self.assertEqual(method.apply_into.called, direct)


if __name__ == '__main__':
    unittest.main()
