"""CPU contract for the opt-in CuTe DSL 4.6.2 disk cache."""

import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.kernels.jit import cute_dsl_cache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _FakeBaseDSL:
    calls = []

    def _func(self, func_body, *args, **kwargs):
        self.calls.append((func_body, args, kwargs))
        return "func"

    def compile_and_cache(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "compile"


class CuteDslCacheTests(unittest.TestCase):
    def setUp(self):
        cute_dsl_cache.enable_cute_dsl_cache.cache_clear()

    def tearDown(self):
        cute_dsl_cache.enable_cute_dsl_cache.cache_clear()

    @staticmethod
    def _cutlass(version="4.6.2"):
        cutlass = types.ModuleType("cutlass")
        cutlass.__version__ = version
        base = types.ModuleType("cutlass.base_dsl")
        dsl = types.ModuleType("cutlass.base_dsl.dsl")
        dsl.BaseDSL = _FakeBaseDSL
        cutlass.base_dsl = base
        base.dsl = dsl
        return {
            "cutlass": cutlass,
            "cutlass.base_dsl": base,
            "cutlass.base_dsl.dsl": dsl,
        }

    def test_installs_once_and_creates_private_cache_dir(self):
        original_func = _FakeBaseDSL._func
        original_compile = _FakeBaseDSL.compile_and_cache
        with tempfile.TemporaryDirectory() as parent:
            cache = Path(parent) / "cute"
            with patch.dict(sys.modules, self._cutlass()), patch.dict(
                os.environ, {"CUTE_DSL_CACHE_DIR": str(cache)}
            ):
                cute_dsl_cache.enable_cute_dsl_cache()
                wrapped_func = _FakeBaseDSL._func
                wrapped_compile = _FakeBaseDSL.compile_and_cache
                cute_dsl_cache.enable_cute_dsl_cache()
            self.assertTrue(cache.is_dir())
            self.assertEqual(stat.S_IMODE(cache.stat().st_mode), 0o700)
            self.assertIsNot(wrapped_func, original_func)
            self.assertIsNot(wrapped_compile, original_compile)
            self.assertIs(_FakeBaseDSL._func, wrapped_func)
            self.assertIs(_FakeBaseDSL.compile_and_cache, wrapped_compile)
            _FakeBaseDSL._func = original_func
            _FakeBaseDSL.compile_and_cache = original_compile

    def test_wrong_cutlass_version_leaves_base_dsl_untouched(self):
        original_func = _FakeBaseDSL._func
        original_compile = _FakeBaseDSL.compile_and_cache
        with tempfile.TemporaryDirectory() as cache, patch.dict(
            sys.modules, self._cutlass("4.6.1")
        ), patch.dict(os.environ, {"CUTE_DSL_CACHE_DIR": cache}):
            cute_dsl_cache.enable_cute_dsl_cache()
        self.assertIs(_FakeBaseDSL._func, original_func)
        self.assertIs(_FakeBaseDSL.compile_and_cache, original_compile)

    def test_missing_cutlass_is_a_warning_only_noop(self):
        original = _FakeBaseDSL._func
        with patch.dict(sys.modules, {"cutlass": None}), self.assertLogs(
            cute_dsl_cache.logger, level="WARNING"
        ) as captured:
            self.assertIsNone(cute_dsl_cache.enable_cute_dsl_cache())
        self.assertIn("Unable to import CuTe DSL for persistence", captured.output[0])
        self.assertIs(_FakeBaseDSL._func, original)


if __name__ == "__main__":
    unittest.main()
