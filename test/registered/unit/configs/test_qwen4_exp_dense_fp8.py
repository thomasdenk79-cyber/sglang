"""CPU regression test for the selective Qwen4-Exp dense-FP8 loader.

Provenance: the selector module is ported from the qualified NVFP4 donor
snapshot of sglang @ 0fd0cd30dc64583aea61b7821a3ca6f771e91ddb. The routing in
``ModelOptFp4Config.get_quant_method`` is an adaptation of the same design that
lets checkpoint-excluded ``*.linear_attn.*`` layers reach the G-DENSE
``maybe_pack_dense_nvfp4`` hook.

CPU-only: the selector module has no GPU or sglang-runtime imports.
"""

from __future__ import annotations

import unittest

from sglang.srt.qwen4_exp_dense_fp8 import (
    QWEN4_EXP_DENSE_FP8_CATEGORIES,
    QWEN4_EXP_DENSE_FP8_DEFAULT,
    normalize_qwen4_exp_dense_fp8_categories,
    parse_qwen4_exp_dense_fp8_categories,
    select_qwen4_exp_dense_fp8_category,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

PROBE = "model.language_model.layers.0.linear_attn.in_proj_qkvz"


class TestQwen4ExpDenseFp8Selector(CustomTestCase):
    def test_default_contains_linear_attn(self):
        cats = parse_qwen4_exp_dense_fp8_categories(QWEN4_EXP_DENSE_FP8_DEFAULT)
        self.assertIn("linear_attn", cats)
        self.assertEqual(
            normalize_qwen4_exp_dense_fp8_categories("default"),
            QWEN4_EXP_DENSE_FP8_DEFAULT,
        )

    def test_linear_attn_selected(self):
        cats = parse_qwen4_exp_dense_fp8_categories(QWEN4_EXP_DENSE_FP8_DEFAULT)
        self.assertEqual(select_qwen4_exp_dense_fp8_category(PROBE, cats), "linear_attn")
        out = PROBE.replace("in_proj_qkvz", "out_proj")
        self.assertEqual(select_qwen4_exp_dense_fp8_category(out, cats), "linear_attn")

    def test_opt_out_and_exclusions(self):
        self.assertIsNone(select_qwen4_exp_dense_fp8_category(PROBE, frozenset()))
        self.assertIsNone(
            select_qwen4_exp_dense_fp8_category(PROBE, frozenset({"shared_expert"}))
        )
        indexer = "model.language_model.layers.0.linear_attn.indexer"
        self.assertIsNone(
            select_qwen4_exp_dense_fp8_category(
                indexer, parse_qwen4_exp_dense_fp8_categories("indexer")
            )
        )

    def test_unknown_category_rejected(self):
        with self.assertRaises(ValueError):
            normalize_qwen4_exp_dense_fp8_categories("not_a_category")
        with self.assertRaises(ValueError):
            normalize_qwen4_exp_dense_fp8_categories("")


if __name__ == "__main__":
    unittest.main()
