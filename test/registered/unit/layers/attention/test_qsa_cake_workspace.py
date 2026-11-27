"""QSA NVFP4 Cake decode: workspace counter aliasing, the staged fix and fail-closed loading.

FlashInfer v0.7.4's standalone Cake backend (shipped by the pinned wheel) zeroes a
caller workspace's fused-merge counters once per (storage, rows * kv_heads). A call
with fewer rows places its partials inside a wider call's counter slot, so the wider
call later launches on stale counters. scripts/cake_qsa/cake_counter_fix.py stages a
per-call in-stream zero; SGLang refuses the unfixed backend when Cake is requested.
"""

import ast
import hashlib
import importlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.qsa import cake_decode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_REPO = Path(__file__).resolve().parents[5]
_FIX_DIR = _REPO / "scripts" / "cake_qsa"
ROWS_WIDE, ROWS_NARROW, QO_HEADS, KV_HEADS, SPLITS = 80, 32, 32, 2, 4


def _upstream_cake():
    return importlib.import_module("flashinfer.experimental.cake_qsa_nvfp4.cake_backend")


def _counter_fix():
    if str(_FIX_DIR) not in sys.path:
        sys.path.insert(0, str(_FIX_DIR))
    return importlib.import_module("cake_counter_fix")


def _stale(counters: torch.Tensor) -> int:
    return int(counters.view(torch.int32).ne(0).sum())


class TestCakeWorkspaceAlias(CustomTestCase):
    def test_upstream_backend_is_the_unfixed_revision(self):
        path = Path(_upstream_cake().__file__)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertIn(digest, cake_decode.UNFIXED_CAKE_BACKEND_SHA256)
        self.assertEqual(digest, _counter_fix().CAKE_BACKEND_V074_SHA256)

    def test_narrow_partials_overlap_wide_counters(self):
        cb = _upstream_cake()
        wide = cb._layout(ROWS_WIDE, QO_HEADS, KV_HEADS, SPLITS)
        narrow = cb._layout(ROWS_NARROW, QO_HEADS, KV_HEADS, SPLITS)
        counter_end = wide[0][0] + wide[0][1]
        self.assertEqual(counter_end, ROWS_WIDE * KV_HEADS * 4)
        self.assertLess(narrow[1][0], counter_end)

    def test_reused_workspace_carries_stale_counters_without_the_fix(self):
        cb = _upstream_cake()
        raw = torch.zeros(
            cb.qsa_workspace_bytes(ROWS_WIDE, QO_HEADS, KV_HEADS, SPLITS), dtype=torch.uint8
        )
        wide = cb._layout(ROWS_WIDE, QO_HEADS, KV_HEADS, SPLITS)
        narrow = cb._layout(ROWS_NARROW, QO_HEADS, KV_HEADS, SPLITS)
        _, _, counters = cb._carve(raw, wide, ROWS_WIDE, QO_HEADS, KV_HEADS, SPLITS, counters=True)
        self.assertEqual(_stale(counters), 0)
        partial_out, _, _ = cb._carve(
            raw, narrow, ROWS_NARROW, QO_HEADS, KV_HEADS, SPLITS, counters=True
        )
        partial_out.fill_(1.0)  # what a narrow fused decode writes
        _, _, counters = cb._carve(raw, wide, ROWS_WIDE, QO_HEADS, KV_HEADS, SPLITS, counters=True)
        overlap = (wide[0][1] - narrow[1][0]) // 4
        self.assertEqual(_stale(counters), overlap)  # 96 of 160 counters
        counters.zero_()  # the staged fix, issued before every fused launch
        self.assertEqual(_stale(counters), 0)


class TestCakeCounterFixStaging(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        src = Path(_upstream_cake().__file__).parent
        self.pkg = Path(self._tmp.name) / "cake_qsa_nvfp4"
        shutil.copytree(src, self.pkg, ignore=shutil.ignore_patterns("__pycache__", "aot"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_fix_is_idempotent_and_reproduces_the_gpu_proven_bytes(self):
        fix = _counter_fix()
        self.assertEqual(fix.apply_counter_fix(self.pkg), "patched")
        self.assertEqual(fix.apply_counter_fix(self.pkg), "already-fixed")
        digest = hashlib.sha256((self.pkg / "cake_backend.py").read_bytes()).hexdigest()
        self.assertEqual(digest, fix.CAKE_BACKEND_FIXED_SHA256)
        self.assertNotIn(digest, cake_decode.UNFIXED_CAKE_BACKEND_SHA256)

    def test_unknown_revision_is_refused(self):
        backend = self.pkg / "cake_backend.py"
        backend.write_bytes(backend.read_bytes() + b"\n# drift\n")
        with self.assertRaises(SystemExit):
            _counter_fix().apply_counter_fix(self.pkg)

    def test_every_caller_workspace_launch_zeroes_counters_first(self):
        _counter_fix().apply_counter_fix(self.pkg)
        tree = ast.parse((self.pkg / "cake_backend.py").read_text())
        fn = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "qsa_sparse_paged_attention"
        )
        branch = None
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and ast.unparse(node.test) == "views is not None"
            ):
                branch = node
        self.assertIsNotNone(branch, "caller-workspace branch not found")
        body = [ast.unparse(s) for s in branch.body]
        zero = "if fused:\n    arguments[_SLOT_COUNTERS].zero_()"
        self.assertIn(zero, body)
        launch = next(i for i, s in enumerate(body) if s.startswith("_launch("))
        self.assertLess(body.index(zero), launch)


class TestCakePackageNotices(CustomTestCase):
    def test_builder_ships_license_notice_and_modification_record(self):
        if str(_FIX_DIR) not in sys.path:
            sys.path.insert(0, str(_FIX_DIR))
        builder = importlib.import_module("build_cake_qsa_sm120")
        with tempfile.TemporaryDirectory() as tmp:
            src, pkg = Path(tmp) / "src", Path(tmp) / "pkg"
            src.mkdir()
            pkg.mkdir()
            with self.assertRaises(SystemExit):
                builder.write_notices(src, pkg)
            (src / "LICENSE").write_text("Apache License 2.0\n")
            (src / "NOTICE").write_text("FlashInfer\n")
            builder.write_notices(src, pkg)
            self.assertEqual((pkg / "LICENSE").read_text(), "Apache License 2.0\n")
            self.assertEqual((pkg / "NOTICE").read_text(), "FlashInfer\n")
            record = (pkg / "MODIFICATIONS.md").read_text()
            for name in _counter_fix().MODIFIED_FILES:
                self.assertIn(f"`{name}`", record)


class TestCakeFailClosed(CustomTestCase):
    def setUp(self):
        patcher = mock.patch.multiple(cake_decode, _module=None, _load_error=None, _identity=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _fake_package(self, text: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pkg = Path(tmp.name) / "cake_qsa_nvfp4"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "cake_backend.py").write_text(text)
        for name in ("cake_qsa_nvfp4", "cake_qsa_nvfp4.cake_backend"):
            self.addCleanup(sys.modules.pop, name, None)
            sys.modules.pop(name, None)
        self.addCleanup(lambda: sys.path.remove(tmp.name) if tmp.name in sys.path else None)
        return Path(tmp.name)

    def _require(self, path: str, device=None):
        with mock.patch.object(cake_decode.envs.SGLANG_QSA_CAKE_PATH, "get", return_value=path):
            return cake_decode.require_cake(device)

    def test_missing_package_raises(self):
        with self.assertRaisesRegex(RuntimeError, "not loadable"):
            self._require("/nonexistent/cake-qsa")

    def test_unfixed_backend_is_refused(self):
        text = "def is_supported(device=None):\n    return True\n"
        root = self._fake_package(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        with mock.patch.object(cake_decode, "UNFIXED_CAKE_BACKEND_SHA256", frozenset({digest})):
            with self.assertRaisesRegex(RuntimeError, "unfixed FlashInfer v0.7.4"):
                self._require(str(root))

    def test_unsupported_device_is_refused(self):
        root = self._fake_package("def is_supported(device=None):\n    return False\n")
        with self.assertRaisesRegex(RuntimeError, "does not support device"):
            self._require(str(root), device=torch.device("cpu"))

    def test_fixed_backend_loads_and_reports_identity(self):
        text = "def is_supported(device=None):\n    return True\n"
        root = self._fake_package(text)
        mod = self._require(str(root), device=torch.device("cpu"))
        path, digest = cake_decode.loaded_identity()
        self.assertEqual(Path(path), root / "cake_qsa_nvfp4" / "cake_backend.py")
        self.assertEqual(digest, hashlib.sha256(text.encode()).hexdigest())
        self.assertIs(mod, sys.modules["cake_qsa_nvfp4.cake_backend"])

    def test_backend_never_falls_back_when_cake_is_requested(self):
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

        q = torch.zeros(2, 4, 256, dtype=torch.bfloat16)
        layer = SimpleNamespace(scaling=256**-0.5, layer_id=0)
        call = QwenSparseAttnBackend._forward_nvfp4_cake_decode
        with mock.patch.object(cake_decode, "require_cake", side_effect=RuntimeError("not loadable")):
            with self.assertRaisesRegex(RuntimeError, "not loadable"):
                call(SimpleNamespace(), q, layer, None, None, None, None, None, None)
        k_bad = torch.zeros(8, 2, 64, dtype=torch.uint8)  # head dim 128, Cake needs 256
        with mock.patch.object(cake_decode, "require_cake", return_value=object()):
            with self.assertRaisesRegex(RuntimeError, "cannot serve this call: head dim"):
                call(SimpleNamespace(), q, layer, None, None, None, k_bad, None, None)


if __name__ == "__main__":
    unittest.main()
