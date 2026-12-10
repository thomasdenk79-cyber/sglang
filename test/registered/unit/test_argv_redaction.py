# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CPU coverage for the launcher's argv/env redaction.

Ported from the integration reference (u1/merge-20261205), adapted to the
U2 launcher chain: serve-local.sh keeps the admin key in the environment
(SGLANG_ADMIN_API_KEY, with FLASH_NEXT_ADMIN_API_KEY accepted as the
deprecated spelling; U2-P26g env-provenance decision) instead of appending
it to the server argv. The launcher's ``--print`` branch inlines a copy of
``redacted_argv``; this test pins the copy to the module implementation
and to the real ServerArgs parser, and checks both CLI forms (split and
``--option=value``), abbreviations, hidden values and the print/log paths
for the two admin-key environment spellings.
"""

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sglang.srt.arg_groups.overrides import (
    _NONSECRET_TOKEN_OPTIONS,
    _sensitive_argv_options,
    redacted_argv,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


SUFFIXES = (
    "key", "token", "secret", "password", "passwd", "auth", "cred", "creds",
    "credential", "credentials",
)
REPO_ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = REPO_ROOT / "serve-local.sh"
SERVER_ENTRY = REPO_ROOT / "server.py"


class TestArgvRedaction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        cls.parser = parser
        options = {
            option.lstrip("-").lower().replace("_", "-")
            for action in parser._actions
            for option in action.option_strings
            if option.startswith("--")
        }
        cls.sensitive = {
            name
            for name in options - _NONSECRET_TOKEN_OPTIONS
            if name.endswith(SUFFIXES)
        }
        cls.nonsensitive_prefixes = {
            name
            for name in options - cls.sensitive
            if any(option.startswith(name) for option in cls.sensitive)
        }

    def check_both(self, args, expected, admin_api_key="test-admin-secret"):
        """The module redactor and the launcher's --print output must agree
        on every user argument, and the secrets must not leak anywhere."""
        original = list(args)
        self.assertEqual(redacted_argv(args), expected)
        self.assertEqual(args, original)
        with tempfile.TemporaryDirectory() as folder:
            env = {
                "PATH": os.defpath,
                "HOME": folder,
                "XDG_CACHE_HOME": str(Path(folder) / "cache"),
                "TARGET_MODEL": folder,
                "PYTHON": sys.executable,
                "FLASH_NEXT_ADMIN_API_KEY": admin_api_key,
                "SGLANG_TEST_TOKEN": "test-env-secret",
            }
            result = subprocess.run(
                ["bash", str(LAUNCHER), "--print", *args],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        printed = json.loads(result.stdout)
        user_args_start = len(printed["argv"]) - len(args)
        launcher_args = printed["argv"][:user_args_start]
        user_args = printed["argv"][user_args_start:]
        self.assertEqual(user_args, expected)
        # The U2 launcher never puts the admin key into the command line
        # (U2-P26g): it stays in the environment, redacted in the print.
        self.assertFalse(
            any(arg.startswith("--admin-api-key") for arg in launcher_args)
        )
        self.assertEqual(printed["env"]["SGLANG_ADMIN_API_KEY"], "<redacted>")
        self.assertEqual(printed["env"]["SGLANG_TEST_TOKEN"], "<redacted>")
        self.assertNotIn("FLASH_NEXT_ADMIN_API_KEY", printed["env"])
        self.assertNotIn(admin_api_key, result.stdout + result.stderr)
        self.assertNotIn("test-env-secret", result.stdout + result.stderr)
        for arg, redacted in zip(args, expected):
            if arg != redacted:
                secret = arg if redacted == "<redacted>" else arg.partition("=")[2]
                if secret == "--" or secret in launcher_args:
                    # Structural tokens can occur in the launcher's own arguments.
                    self.assertNotIn(secret, user_args)
                    self.assertNotIn(secret, result.stderr)
                else:
                    self.assertNotIn(secret, result.stdout + result.stderr)

    def test_launcher_keeps_admin_key_out_of_cmdline_in_env(self):
        """The child sees the admin key through SGLANG_ADMIN_API_KEY only:
        the resolved value (supplied, deprecated-spelling migrated, or
        randomly generated) never reaches the process command line."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stub = root / "python-stub"
            stub.write_text(
                '#!/bin/bash\nfor arg in "$@"; do\n'
                '  if [ "${arg##*/}" = server.py ]; then\n'
                '    cat "/proc/$$/cmdline" > "${0%/*}/cmdline"\n'
                '    printf %s "${SGLANG_ADMIN_API_KEY-unset}" > "${0%/*}/key"\n'
                "    exit 0\n"
                "  fi\n"
                "done\n"
                + f'exec {sys.executable!r} "$@"\n'
            )
            stub.chmod(0o700)
            base_env = {
                "PATH": os.defpath,
                "HOME": folder,
                "XDG_CACHE_HOME": str(root / "cache"),
                "TARGET_MODEL": folder,
                "PYTHON": str(stub),
            }
            for supplied_key in (
                "test-launcher-admin-key",
                "-test-launcher-admin-key",
                None,
            ):
                with self.subTest(supplied_key=supplied_key):
                    env = base_env.copy()
                    if supplied_key is not None:
                        env["FLASH_NEXT_ADMIN_API_KEY"] = supplied_key
                    subprocess.run(
                        ["bash", str(LAUNCHER)],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=True,
                    )
                    key = (root / "key").read_text()
                    if supplied_key is None:
                        self.assertRegex(key, r"\A[0-9a-f]{64}\Z")
                    else:
                        self.assertEqual(key, supplied_key)
                    cmdline = (root / "cmdline").read_bytes()
                    self.assertNotIn(key.encode(), cmdline)
                    self.assertFalse(
                        any(
                            arg.startswith(b"--admin-api-key")
                            for arg in cmdline.split(b"\0")
                        )
                    )

    def test_server_migrates_legacy_admin_key(self):
        """server.py pops the deprecated spelling before anything else
        runs (so no child inherits it) and migrates it into
        SGLANG_ADMIN_API_KEY without appending any argv flag; an explicit
        SGLANG_ADMIN_API_KEY wins, and an empty legacy value stops."""
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / "sglang"
            cli = package / "cli"
            cli.mkdir(parents=True)
            (package / "__init__.py").touch()
            (cli / "__init__.py").touch()
            (cli / "main.py").write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "import subprocess\n"
                "def main():\n"
                "    child = subprocess.run(\n"
                "        [sys.executable, '-c',\n"
                "         \"import os; print(os.environ.get('SGLANG_ADMIN_API_KEY', 'unset'))\"],\n"
                "        capture_output=True, text=True, timeout=5, check=True)\n"
                "    print(json.dumps({\n"
                "        'cmdline': Path('/proc/self/cmdline').read_text().split('\\0'),\n"
                "        'argv': sys.argv[1:],\n"
                "        'legacy': os.environ.get('FLASH_NEXT_ADMIN_API_KEY', 'unset'),\n"
                "        'key': os.environ.get('SGLANG_ADMIN_API_KEY', 'unset'),\n"
                "        'child': child.stdout.strip(),\n"
                "    }))\n"
                "    return 0\n"
            )
            command = [sys.executable, "-B", str(SERVER_ENTRY)]
            cache_env_names = (
                "CUDA_VISIBLE_DEVICES",
                "SGLANG_CACHE_DIR",
                "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR",
                "XDG_CACHE_HOME",
                "CUDA_CACHE_PATH",
            )
            base_env = {
                name: os.environ[name]
                for name in cache_env_names
                if name in os.environ
            }
            base_env.update(PATH=os.defpath, PYTHONPATH=folder)
            cases = (
                # (legacy key, explicit SGLANG_ADMIN_API_KEY, expected key)
                ("-test-server-admin-key", None, "-test-server-admin-key"),
                ("test-server-admin-key", "explicit-wins", "explicit-wins"),
                ("", None, None),
                (None, None, "unset"),
            )
            for key, explicit, expected in cases:
                with self.subTest(key=key, explicit=explicit):
                    args = ["serve", "--model-path", "dummy"]
                    env = base_env.copy()
                    if key is not None:
                        env["FLASH_NEXT_ADMIN_API_KEY"] = key
                    if explicit is not None:
                        env["SGLANG_ADMIN_API_KEY"] = explicit
                    result = subprocess.run(
                        [*command, *args],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    if key == "":
                        self.assertEqual(result.returncode, 2)
                        self.assertEqual(
                            result.stderr,
                            "[server] FLASH_NEXT_ADMIN_API_KEY must not be empty\n",
                        )
                        self.assertEqual(result.stdout, "")
                        continue
                    self.assertEqual(result.returncode, 0, result.stderr)
                    observed = json.loads(result.stdout)
                    self.assertEqual(observed["legacy"], "unset")
                    self.assertEqual(observed["key"], expected or "unset")
                    self.assertEqual(observed["child"], expected or "unset")
                    self.assertEqual(observed["cmdline"], [*command, *args, ""])
                    self.assertEqual(observed["argv"], args)
                    if key is not None and key != "":
                        self.assertNotIn(key, "\0".join(observed["cmdline"]))

    def check_hidden_flags(self, flags):
        args, expected = [], []
        for index, flag in enumerate(flags):
            args.extend((flag, f"hidden-split-{index}", f"{flag}=hidden-joined-{index}"))
            expected.extend((flag, "<redacted>", f"{flag}=<redacted>"))
        self.check_both(args, expected)

    def test_embedded_lists_match_real_parser(self):
        self.assertEqual(
            _NONSECRET_TOKEN_OPTIONS,
            frozenset({
                "bucket-time-to-first-token", "kt-max-deferred-experts-per-token",
            }),
        )
        self.assertEqual(
            _sensitive_argv_options(), (self.sensitive, self.nonsensitive_prefixes)
        )
        # Parse only the isolated --print Python, without importing it.
        code = LAUNCHER.read_text().split("-I -B -c '\n", 1)[1]
        code = code.rsplit("\n' \"${CMD[@]}\"", 1)[0]
        embedded = {
            node.targets[0].id: (
                frozenset(ast.literal_eval(node.value.args[0]))
                if isinstance(node.value, ast.Call)
                else ast.literal_eval(node.value)
            )
            for node in ast.parse(code).body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in (
                "_NONSECRET_TOKEN_OPTIONS", "sensitive_options", "nonsensitive_prefixes",
            )
        }
        self.assertEqual(embedded["_NONSECRET_TOKEN_OPTIONS"], _NONSECRET_TOKEN_OPTIONS)
        self.assertEqual(embedded["sensitive_options"], self.sensitive)
        self.assertEqual(embedded["nonsensitive_prefixes"], self.nonsensitive_prefixes)

    def test_required_abbreviations(self):
        self.check_hidden_flags(
            ("--api-k", "--ssl-keyfile-pass", "--admin-api", "--hf-tok", "--apikey")
        )

    def test_sensitive_option_boundaries(self):
        cases = (
            (["--api-k"], ["--api-k"]),
            (
                ["--api-k", "--admin-api-key", "direct-admin-secret"],
                ["--api-k", "--admin-api-key", "<redacted>"],
            ),
            (["--api-k", "-12345"], ["--api-k", "<redacted>"]),
            (
                ["--admin-api-key", "-FAKE"],
                ["--admin-api-key", "<redacted>"],
            ),
            (["--api-key", "-a b"], ["--api-key", "<redacted>"]),
            (
                ["--api-k", "--", "hidden-value-after-separator"],
                ["--api-k", "<redacted>", "<redacted>"],
            ),
            (["--admin-api-key=-FAKE"], ["--admin-api-key=<redacted>"]),
            (["--api-key", "-dashkey"], ["--api-key", "<redacted>"]),
            (
                ["--api-k", "--service-key", "chained-secret"],
                ["--api-k", "<redacted>", "<redacted>"],
            ),
            (
                ["--api-k", "--admin-api-key", "hidden-value-after-option"],
                ["--api-k", "--admin-api-key", "<redacted>"],
            ),
            (
                ["--ssl-keyfile-pass", "--port", "8000"],
                ["--ssl-keyfile-pass", "<redacted>", "8000"],
            ),
        )
        for args, expected in cases:
            with self.subTest(args=args):
                self.check_both(args, expected)

    def test_dash_prefixed_admin_env_key(self):
        secret = "-FAKE" + os.urandom(16).hex()
        self.check_both([], [], admin_api_key=secret)
        parsed = self.parser.parse_args(
            ["--model-path", "dummy", f"--admin-api-key={secret}"]
        )
        self.assertEqual(parsed.admin_api_key, secret)

    def test_all_parser_sensitive_prefixes(self):
        flags = sorted({
            "--" + name[:length]
            for name in self.sensitive
            for length in range(1, len(name) + 1)
            if name[:length] not in self.nonsensitive_prefixes
        })
        self.check_hidden_flags(flags)

    def test_suffix_and_prefix_normalization(self):
        flags = [
            prefix + suffix.upper()
            for prefix in ("--", "---SeRvIcE_", "-service-")
            for suffix in SUFFIXES
        ]
        flags.extend(("--API_K", "--SSL_KEYFILE_PASS", "--ADMIN_API", "--HF_TOK"))
        self.check_hidden_flags(flags)

    def test_nonsensitive_values_stay_visible(self):
        pairs = (
            ("--ssl-keyfile", "/tmp/ssl-key.pem"),
            ("--SSL_KEYFILE", "/tmp/other-key.pem"),
            ("--speculative-num-draft-tokens", "8"),
            ("--speculative-token-map", "/tmp/token-map.json"),
            ("--bucket-time-to-first-token", "0.5"),
            ("--kt-max-deferred-experts-per-token", "4"),
            ("--tokenizer-path", "/tmp/tokenizer"),
            ("--key-file", "/tmp/key-file"),
            ("--secret-config", "/tmp/secret-config"),
            ("--password-file", "/tmp/password-file"),
            ("--auth-backend", "backend"),
            ("--credentials-file", "/tmp/credentials-file"),
        )
        args = ["python3", "-P", "-B", "/tmp/server.py", "serve"]
        args.extend(arg for flag, value in pairs for arg in (flag, value, f"{flag}={value}"))
        self.check_both(args, args.copy())


if __name__ == "__main__":
    unittest.main()
