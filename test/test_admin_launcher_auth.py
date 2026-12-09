# SPDX-License-Identifier: Apache-2.0
"""Admin-key provenance checks for the local launcher."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


def _server_module():
    spec = importlib.util.spec_from_file_location("u2_server_launcher", ROOT / "server.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestAdminLauncherAuth(unittest.TestCase):
    def test_legacy_admin_key_is_migrated_to_sglang_env(self):
        server = _server_module()
        environ = {"FLASH_NEXT_ADMIN_API_KEY": "legacy-key"}

        server._migrate_legacy_admin_key(environ)

        self.assertEqual(environ, {"SGLANG_ADMIN_API_KEY": "legacy-key"})

    def test_sglang_admin_key_wins_over_legacy_env(self):
        server = _server_module()
        environ = {
            "SGLANG_ADMIN_API_KEY": "sglang-key",
            "FLASH_NEXT_ADMIN_API_KEY": "legacy-key",
        }

        server._migrate_legacy_admin_key(environ)

        self.assertEqual(environ, {"SGLANG_ADMIN_API_KEY": "sglang-key"})

    def test_launcher_preserves_sglang_admin_key_as_env_provenance(self):
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(ROOT),
            "PYTHON": sys.executable,
            "TARGET_MODEL": str(ROOT),
            "TOKEN_MAP": "none",
            "CONC": "8",
            "CUDA_VISIBLE_DEVICES": "",
            "SGLANG_ADMIN_API_KEY": "env-key",
            "FLASH_NEXT_EDITION": "normal",
        }

        result = subprocess.run(
            ["bash", str(ROOT / "serve-fast.sh"), "wa", "--print"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        launch = json.loads(result.stdout)
        self.assertEqual(launch["env"]["SGLANG_ADMIN_API_KEY"], "<redacted>")
        self.assertNotIn("FLASH_NEXT_ADMIN_API_KEY", launch["env"])
        self.assertFalse(any("admin-api-key" in arg for arg in launch["argv"]))
        self.assertNotIn("env-key", result.stdout)

    def test_explicit_admin_key_stays_in_argv_and_wins(self):
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(ROOT),
            "PYTHON": sys.executable,
            "TARGET_MODEL": str(ROOT),
            "TOKEN_MAP": "none",
            "CONC": "8",
            "CUDA_VISIBLE_DEVICES": "",
            "SGLANG_ADMIN_API_KEY": "env-key",
            "FLASH_NEXT_EDITION": "normal",
        }

        result = subprocess.run(
            [
                "bash",
                str(ROOT / "serve-fast.sh"),
                "wa",
                "--print",
                "--admin-api-key=cli-key",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        launch = json.loads(result.stdout)
        self.assertIn("--admin-api-key=<redacted>", launch["argv"])
        self.assertNotIn("cli-key", result.stdout)


if __name__ == "__main__":
    unittest.main()
