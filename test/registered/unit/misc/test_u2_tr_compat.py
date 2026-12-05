"""CPU contract for the dormant TR tactic-rows compatibility loader (tr_compat.py).

The approved tactic-rows policy is intentionally not shipped and serve-fast.sh
rejects SGLANG_TACTIC_ROWS!=0 in this release, so tr_compat.install() must be a
no-op by default and every path through the loader fails closed: strict
environment gates (tactic rows on, both FlashInfer JIT switches, normal edition
only), the shipped policy SHA256 pin, cache/workspace boundary checks,
.so-in-workspace library checks, and a PolicyError wrapper for the API hooks.
"""

import contextlib
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]
POLICY_SHA256 = "5f2eb929cbf6b33dc05f98a093a736f9d14555d8464ddb17b627718812d05c1c"
CONTROLLED = (
    "SGLANG_TACTIC_ROWS",
    "FLASHINFER_DISABLE_JIT",
    "FLASHINFER_P2_NO_NINJA",
    "FLASH_NEXT_EDITION",
    "SGLANG_CACHE_DIR",
    "FLASHINFER_WORKSPACE_BASE",
    "SGLANG_TACTIC_ROWS_APPROVED_SHA256",
)


def load_tr_compat():
    spec = importlib.util.spec_from_file_location(
        "_flash_next_tr_compat_u2", ROOT / "tr_compat.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def tr_env(**values):
    """Fully controlled view of every key tr_compat reads, leak-free."""
    saved = {key: os.environ.get(key) for key in CONTROLLED}
    for key in CONTROLLED:
        os.environ.pop(key, None)
    for key, value in values.items():
        if value is not None:
            os.environ[key] = str(value)
    try:
        yield
    finally:
        for key in CONTROLLED:
            os.environ.pop(key, None)
            if saved[key] is not None:
                os.environ[key] = saved[key]


class TestU2TrCompat(unittest.TestCase):
    def setUp(self):
        self.tr = load_tr_compat()
        self.base = tempfile.mkdtemp(prefix="u2-a10-tr-")
        self.addCleanup(shutil.rmtree, self.base, True)
        self.cache = str(Path(self.base) / "cache")
        self.workspace = str(Path(self.base) / "fi")

    def _happy(self, **override):
        env = {
            "SGLANG_TACTIC_ROWS": "1",
            "FLASHINFER_DISABLE_JIT": "1",
            "FLASHINFER_P2_NO_NINJA": "1",
            "FLASH_NEXT_EDITION": "normal",
            "SGLANG_CACHE_DIR": self.cache,
            "FLASHINFER_WORKSPACE_BASE": self.workspace,
            "SGLANG_TACTIC_ROWS_APPROVED_SHA256": POLICY_SHA256,
        }
        env.update(override)
        return tr_env(**env)

    def test_install_is_a_noop_without_tactic_rows(self):
        # The default launcher environment keeps SGLANG_TACTIC_ROWS at 0;
        # install() must return None and import nothing new (the flashinfer
        # chain is only touched on the active path; compare against a
        # snapshot so in-process imports by sibling modules cannot lie).
        before = {k for k in __import__("sys").modules if k.startswith("flashinfer")}
        with tr_env(SGLANG_TACTIC_ROWS="0"):
            self.assertIsNone(self.tr.install())
        self.assertEqual(
            {k for k in __import__("sys").modules if k.startswith("flashinfer")},
            before)

    def test_rejects_missing_jit_switches(self):
        with tr_env(SGLANG_TACTIC_ROWS="1"):
            with self.assertRaisesRegex(ValueError, "FLASHINFER_DISABLE_JIT"):
                self.tr._paths()

    def test_normal_edition_only(self):
        with self._happy(FLASH_NEXT_EDITION="hyperpro"):
            with self.assertRaisesRegex(ValueError, "normal edition"):
                self.tr._paths()

    def test_approved_sha_pin_is_the_shipped_constant(self):
        self.assertEqual(self.tr._POLICY_SHA256, POLICY_SHA256)
        with self._happy(SGLANG_TACTIC_ROWS_APPROVED_SHA256="0" * 64):
            with self.assertRaisesRegex(ValueError, "approved policy SHA256"):
                self.tr._paths()
        with self._happy():
            cache, workspace, root = self.tr._paths()
            self.assertEqual((cache, workspace, root),
                             (Path(self.cache).resolve(),
                              Path(self.workspace).resolve(),
                              Path(self.base).resolve()))

    def test_path_hygiene(self):
        with self._happy(SGLANG_CACHE_DIR="relative/cache"):
            with self.assertRaisesRegex(ValueError, "absolute path"):
                self.tr._paths()
        outside = str(Path(self.base).parent / "elsewhere-fi")
        with self._happy(FLASHINFER_WORKSPACE_BASE=outside):
            with self.assertRaisesRegex(ValueError, "share a cache root"):
                self.tr._paths()

    def test_library_must_be_so_inside_workspace(self):
        workspace = Path(self.workspace)
        workspace.mkdir(parents=True)
        stray_txt = workspace / "lib.so.txt"
        stray_txt.write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, r"\.so files in the configured workspace"):
            self.tr._library(str(stray_txt), workspace)
        outside = Path(self.base) / "outside.so"
        outside.write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "workspace"):
            self.tr._library(str(outside), workspace)
        good = workspace / "libtr.so"
        good.write_bytes(b"x")
        self.assertEqual(self.tr._library(str(good), workspace), good.resolve())

    def test_shipped_policy_absent_loader_stays_dormant(self):
        # The policy file is intentionally not shipped in this release.
        self.assertEqual(self.tr._POLICY_FILE.parent.name, "tactic_rows")
        self.assertFalse(self.tr._POLICY_FILE.exists())
        self.assertFalse((ROOT / "policies").exists())

    def test_install_policy_paths_wraps_api_and_fails_closed(self):
        class PolicyError(Exception):
            pass

        class Api:
            EDITION = "normal"
            _LOCK = threading.Lock()
            _POLICY = None

            def load_policy(self, *, capturing=False):
                return "original"

            def verify_runtime(self, library, **kwargs):
                return ("verified", str(library))

        Api.PolicyError = PolicyError  # class scope cannot alias the outer name inline
        api = Api()
        original = api.load_policy
        with self._happy():
            self.tr.install_policy_paths(api)
            self.assertIsNot(api.load_policy, original)
            self.assertTrue(api.load_policy._flash_next_compat)
            self.assertEqual(api._PRIVATE_ROOT, Path(self.base).resolve())
            # Policy not shipped => the wrapped loader fails closed with the
            # API's own PolicyError, never a raw traceback.
            with self.assertRaises(api.PolicyError):
                api.load_policy(capturing=False)
            # Idempotent: a second call keeps the first wrapper.
            wrapped = api.load_policy
            self.tr.install_policy_paths(api)
            self.assertIs(api.load_policy, wrapped)
            # verify_runtime keeps the original contract for a legal library.
            workspace = Path(self.workspace)
            workspace.mkdir(parents=True)
            so = workspace / "kernel.so"
            so.write_bytes(b"x")
            self.assertEqual(api.verify_runtime(str(so)), ("verified", str(so.resolve())))
            with self.assertRaises(api.PolicyError):
                api.verify_runtime(str(Path(self.base) / "outside.so"))


if __name__ == "__main__":
    unittest.main()
