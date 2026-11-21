import importlib.util
import os
import unittest
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_test_path = (
    Path(__file__).resolve().parents[4] / "unit/layers/attention/test_qsa_nvfp4_kv.py"
)
_spec = importlib.util.spec_from_file_location("_qsa_nvfp4_kv_tests", _test_path)
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


@unittest.skipUnless(
    torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
    "requires CUDA without the Triton interpreter",
)
class TestQSAFusedGatherCountsCUDA(_cases.TestQSANVFP4Gathers):
    pass


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        TestQSAFusedGatherCountsCUDA(name.rsplit(".", 1)[1])
        for name in _cases.FUSED_COUNT_TESTS
    )


if __name__ == "__main__":
    unittest.main()
