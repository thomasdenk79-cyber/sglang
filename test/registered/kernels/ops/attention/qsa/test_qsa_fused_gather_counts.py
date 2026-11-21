import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _load_cases():
    path = (
        Path(__file__).resolve().parents[4]
        / "unit/layers/attention/test_qsa_nvfp4_kv.py"
    )
    spec = importlib.util.spec_from_file_location("_qsa_nvfp4_kv_tests", path)
    cases = importlib.util.module_from_spec(spec)
    test_utils = types.ModuleType("sglang.test.test_utils")
    test_utils.CustomTestCase = unittest.TestCase
    with mock.patch.dict(sys.modules, {"sglang.test.test_utils": test_utils}):
        spec.loader.exec_module(cases)
    return cases


def _require_cuda():
    if os.environ.get("TRITON_INTERPRET") == "1":
        reason = "CUDA tests cannot use the Triton interpreter"
    elif not torch.cuda.is_available():
        reason = "CUDA tests require an available GPU"
    else:
        return
    if envs.SGLANG_IS_IN_CI.get():
        raise RuntimeError(reason)
    raise unittest.SkipTest(reason)


class TestQSAFusedGatherCountsCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _require_cuda()
        cls.cases = _load_cases()
        if cls.cases.DEVICE != "cuda":
            raise RuntimeError("CUDA tests did not select the CUDA device")
        cls.cases.TestQSANVFP4Gathers.setUpClass.__func__(cls)

    def test_fused_counts_match_separate_pass_and_gather(self):
        self.cases.TestQSANVFP4Gathers.test_fused_counts_match_separate_pass_and_gather(
            self
        )

    def test_fused_counts_cover_full_non_power_of_two_topk(self):
        self.cases.TestQSANVFP4Gathers.test_fused_counts_cover_full_non_power_of_two_topk(
            self
        )

    def test_mtp_shared_tail_survives_nvfp4_pack(self):
        self.cases.TestQSANVFP4Gathers.test_mtp_shared_tail_survives_nvfp4_pack(self)


class TestQSANVFP4RecipeCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _require_cuda()
        cls.cases = _load_cases()

    def _method(self, num_layers=12):
        return self.cases.TestQSANVFP4Recipe._method(self, num_layers)

    def test_buffers_have_linear_scales_and_no_workspace(self):
        self.cases.TestQSANVFP4Recipe.test_buffers_have_linear_scales_and_no_workspace(
            self
        )

    def test_cell_size_counts_codes_and_scales_only(self):
        self.cases.TestQSANVFP4Recipe.test_cell_size_counts_codes_and_scales_only(self)

    def test_plain_reads_fail_loudly(self):
        self.cases.TestQSANVFP4Recipe.test_plain_reads_fail_loudly(self)

    def test_global_scale_rows_cover_model_layer_ids(self):
        self.cases.TestQSANVFP4Recipe.test_global_scale_rows_cover_model_layer_ids(self)

    def test_rejects_other_fp4_recipes(self):
        self.cases.TestQSANVFP4Recipe.test_rejects_other_fp4_recipes(self)

    def test_block_format_constants_match_the_quantizer(self):
        self.cases.TestQSANVFP4Recipe.test_block_format_constants_match_the_quantizer(
            self
        )


if __name__ == "__main__":
    unittest.main()
