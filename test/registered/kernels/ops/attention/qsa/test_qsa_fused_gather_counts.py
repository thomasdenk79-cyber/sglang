import importlib.util
import os
import unittest
from pathlib import Path

import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_test_path = (
    Path(__file__).resolve().parents[4] / "unit/layers/attention/test_qsa_nvfp4_kv.py"
)
_spec = importlib.util.spec_from_file_location("_qsa_nvfp4_kv_tests", _test_path)
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


@unittest.skipUnless(
    os.environ.get("TRITON_INTERPRET") != "1" and torch.cuda.is_available(),
    "requires CUDA without the Triton interpreter",
)
class TestQSAFusedGatherCountsCUDA(_cases.TestQSANVFP4Gathers):
    pass


def _require_cuda():
    if os.environ.get("TRITON_INTERPRET") == "1":
        raise RuntimeError("CUDA CI cannot use the Triton interpreter")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA CI requires an available GPU")
    if _cases.DEVICE != "cuda" or TestQSAFusedGatherCountsCUDA.__dict__.get(
        "__unittest_skip__", False
    ):
        raise RuntimeError("CUDA CI collected skipped or non-CUDA kernel tests")


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    if envs.SGLANG_IS_IN_CI.get():
        suite.addTest(unittest.FunctionTestCase(_require_cuda))
    suite.addTests(
        TestQSAFusedGatherCountsCUDA(name.rsplit(".", 1)[1])
        for name in _cases.FUSED_COUNT_TESTS
    )
    return suite


if __name__ == "__main__":
    unittest.main()
