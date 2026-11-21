import importlib.util
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=150, suite="base-a-test-cpu")

_DIR = Path(__file__).resolve().parent
_CASES = _DIR / "test_qsa_nvfp4_kv.py"
_CUDA_TEST = (
    _DIR.parents[2] / "kernels/ops/attention/qsa/test_qsa_fused_gather_counts.py"
)
_INTERPRETER_TESTS = (
    "TestQSANVFP4Gathers.test_fused_counts_match_separate_pass_and_gather",
    "TestQSANVFP4Gathers.test_fused_counts_cover_full_non_power_of_two_topk",
)

_CPU_RUNNER = """
import builtins, json, os, runpy, sys, types, unittest

def no_cuda(*args, **kwargs):
    raise BaseException("CUDA initialization in CPU interpreter")

original_import = builtins.__import__
loading_torch = True
def guarded_import(name, *args, **kwargs):
    if name == "pynvml":
        if loading_torch:
            raise ImportError("NVML disabled in CPU interpreter")
        raise BaseException("NVML import in CPU interpreter")
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
import torch
loading_torch = False
torch.cuda.is_available = lambda: False
torch.cuda.device_count = lambda: 0
torch.cuda._lazy_init = no_cuda
# CustomTestCase's CI class setup probes NVML; these CPU cases start no servers.
test_utils = types.ModuleType("sglang.test.test_utils")
test_utils.CustomTestCase = unittest.TestCase
sys.modules["sglang.test.test_utils"] = test_utils
assert os.environ.get("CUDA_VISIBLE_DEVICES") == json.loads(sys.argv[2])
sys.argv = [sys.argv[1], *sys.argv[3:]]
runpy.run_path(sys.argv[0], run_name="__main__")
"""

_CUDA_GUARD_RUNNER = """
import builtins, runpy, sys, torch

def no_cuda(*args, **kwargs):
    raise BaseException("CUDA initialization in guard test")

original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name in ("pynvml", "sglang.test.test_utils"):
        raise BaseException("GPU-probing import in guard test: " + name)
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
torch.cuda.is_available = lambda: False
torch.cuda._lazy_init = no_cuda
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""

_RECIPE_SELECTION_RUNNER = """
import builtins, importlib.util, sys, types, unittest
from pathlib import Path

def no_cuda(*args, **kwargs):
    raise BaseException("CUDA initialization in recipe selection test")

original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "pynvml":
        raise ImportError("NVML disabled in recipe selection test")
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
import torch, sglang
torch.cuda.is_available = lambda: False
torch.cuda.device_count = lambda: 0
torch.cuda._lazy_init = no_cuda

# Quantization's unrelated package initializer imports FlashInfer, which probes
# CUDA at import time. Load the real recipe modules without that initializer.
package = types.ModuleType("sglang.srt.layers.quantization")
package.__path__ = [str(Path(sglang.__path__[0]) / "srt/layers/quantization")]
sys.modules[package.__name__] = package

spec = importlib.util.spec_from_file_location("_qsa_cuda_suite", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._require_cuda = lambda: None
cases = module._load_cases()
loader = unittest.defaultTestLoader
original = set(loader.getTestCaseNames(cases.TestQSANVFP4Recipe))
selected = set(loader.getTestCaseNames(module.TestQSANVFP4RecipeCUDA))
assert len(original) == 6 and selected == original, (original, selected)
result = unittest.TextTestRunner(verbosity=2).run(
    loader.loadTestsFromTestCase(module.TestQSANVFP4RecipeCUDA)
)
assert result.testsRun == 6 and result.wasSuccessful() and not result.skipped
"""


# CustomTestCase performs a CI NVML idle check even for CPU-only tests.
class TestQSAFusedCountsCPU(unittest.TestCase):
    def test_interpreter(self):
        import json

        env = dict(os.environ, TRITON_INTERPRET="1")
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _CPU_RUNNER,
                str(_CASES),
                json.dumps(os.environ.get("CUDA_VISIBLE_DEVICES")),
                *_INTERPRETER_TESTS,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Ran 2 tests", result.stderr)
        self.assertNotIn("skipped=", result.stderr)

    def test_fresh_cpu_process_preserves_visibility(self):
        for value in ("", "-1", "GPU-synthetic"):
            with self.subTest(value=value):
                result = subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "TestQSAFusedCountsCPU.test_interpreter",
                    ],
                    env=dict(
                        os.environ, CUDA_VISIBLE_DEVICES=value, SGLANG_IS_IN_CI="true"
                    ),
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("Ran 1 test", result.stderr)
                self.assertNotIn("skipped=", result.stderr)

    def test_named_cuda_ci_selection_fails_closed(self):
        selectors = (
            "TestQSAFusedGatherCountsCUDA.test_fused_counts_match_separate_pass_and_gather",
            "TestQSANVFP4RecipeCUDA.test_buffers_have_linear_scales_and_no_workspace",
        )
        for selector in selectors:
            for visible in ("", "-1", "GPU-synthetic"):
                for interpret, message in (
                    ("0", "require an available GPU"),
                    ("1", "cannot use the Triton interpreter"),
                ):
                    with self.subTest(
                        selector=selector, visible=visible, interpret=interpret
                    ):
                        result = subprocess.run(
                            [
                                sys.executable,
                                "-c",
                                _CUDA_GUARD_RUNNER,
                                str(_CUDA_TEST),
                                selector,
                            ],
                            env=dict(
                                os.environ,
                                CUDA_VISIBLE_DEVICES=visible,
                                SGLANG_IS_IN_CI="true",
                                TRITON_INTERPRET=interpret,
                            ),
                            capture_output=True,
                            text=True,
                            timeout=60,
                        )
                        self.assertNotEqual(
                            result.returncode, 0, result.stdout + result.stderr
                        )
                        self.assertIn(message, result.stderr)

    def test_named_cuda_local_selection_skips(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _CUDA_GUARD_RUNNER,
                str(_CUDA_TEST),
                "TestQSAFusedGatherCountsCUDA.test_fused_counts_match_separate_pass_and_gather",
            ],
            env=dict(os.environ, SGLANG_IS_IN_CI="false", TRITON_INTERPRET="0"),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("skipped=1", result.stderr)

    def test_registered_cuda_recipe_selection_executes_all_cases(self):
        from sglang.test.ci.ci_register import HWBackend, collect_tests

        registrations = collect_tests([str(_CUDA_TEST)])
        runner_path = _DIR.parents[3] / "run_suite.py"
        spec = importlib.util.spec_from_file_location("_qsa_test_runner", runner_path)
        runner = importlib.util.module_from_spec(spec)
        ci_utils = types.ModuleType("sglang.test.ci.ci_utils")
        ci_utils.run_unittest_files = lambda *args, **kwargs: None
        with mock.patch.dict(sys.modules, {"sglang.test.ci.ci_utils": ci_utils}):
            spec.loader.exec_module(runner)
        runner.validate_all_suites(registrations)
        selected, skipped = runner.filter_tests(
            registrations, HWBackend.CUDA, ["base-b-test-1-gpu-small"]
        )
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].filename, str(_CUDA_TEST))
        self.assertEqual(skipped, [])
        unrelated, _ = runner.filter_tests(
            registrations, HWBackend.CUDA, ["base-a-test-1-gpu-small"]
        )
        self.assertEqual(unrelated, [])
        result = subprocess.run(
            [sys.executable, "-c", _RECIPE_SELECTION_RUNNER, str(_CUDA_TEST)],
            env=dict(os.environ, TRITON_INTERPRET="0"),
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Ran 6 tests", result.stderr)
        self.assertNotIn("skipped=", result.stderr)


if __name__ == "__main__":
    unittest.main()
