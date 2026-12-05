# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""A06 R3 pin: the boot-GC handoff. The A10/C01 launcher chain
(`serve-fast.sh`/`server.py`) may boot the launcher with GC disabled via
`SGLANG_IMPORT_GC_OFF=1` to keep import-time collection off the critical
path; every process that inherits or reuses that state must re-enable GC
once its own imports are done, or the whole tree runs GC-less forever.

Two consumers ported here: the Engine launcher re-enables right after
`_launch_scheduler_processes` returns (the first collection then sweeps the
import garbage while the scheduler boots), and `run_detokenizer_process`
re-enables at the very start, before its named, plugin-heavy work.

The key is read raw via `os.environ` (R3 exclusion: it must never enter
`environ.py`), so the launcher-side export is the only producer.

Detokenizer proof is behavioural (the function runs on CPU with stubbed
process helpers). The Engine method `_launch_subprocesses` is too heavy to
execute on CPU, so its placement is asserted on the AST and the extracted
guarded statement is exec'd against a recording `gc` — the same shape as
the PLE-join gate.
"""

import ast
import contextlib
import os
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.entrypoints import engine as engine_mod
from sglang.srt.managers import detokenizer_manager as dtm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]
KEY = "SGLANG_IMPORT_GC_OFF"


def _stub_manager(calls):
    return SimpleNamespace(
        event_loop=lambda: calls.append("event_loop"),
        multi_http_worker_event_loop=lambda: calls.append("multi"),
        maybe_clear_socket_mapping=lambda: None,
    )


class TestDetokenizerBootGc(unittest.TestCase):
    def _call(self, order):
        dtm.run_detokenizer_process(
            SimpleNamespace(),
            SimpleNamespace(),
            detokenizer_manager_class=lambda *a: _stub_manager(order),
        )

    def _enter(self, stack, order):
        stack.enter_context(
            patch.object(
                dtm, "kill_itself_when_parent_died", side_effect=lambda: order.append("kill")
            )
        )
        stack.enter_context(
            patch.object(
                dtm.setproctitle, "setproctitle", side_effect=lambda *a: order.append("proctitle")
            )
        )
        stack.enter_context(
            patch.object(dtm, "load_plugins", side_effect=lambda: order.append("plugins"))
        )
        stack.enter_context(patch.object(dtm, "configure_logger", side_effect=lambda *a: None))
        stack.enter_context(patch.object(dtm, "publish", side_effect=lambda *a, **k: None))
        stack.enter_context(patch.object(dtm.psutil, "Process"))
        stack.enter_context(
            patch.object(
                dtm, "get_serving", return_value=SimpleNamespace(tokenizer_worker_num=1)
            )
        )

    def test_key_on_reenables_gc_before_the_named_work(self):
        order = []
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {KEY: "1"}))
            stack.enter_context(
                patch("gc.enable", side_effect=lambda: order.append("gc_after_kill"))
            )
            self._enter(stack, order)
            self._call(order)
        # GC is back on after the watchdog install and before the named,
        # plugin-heavy work begins.
        self.assertEqual(order, ["kill", "gc_after_kill", "proctitle", "plugins", "event_loop"])

    def test_key_unset_leaves_gc_untouched(self):
        os.environ.pop(KEY, None)
        order = []
        with contextlib.ExitStack() as stack:
            enable = stack.enter_context(patch("gc.enable"))
            self._enter(stack, order)
            self._call(order)
        enable.assert_not_called()
        self.assertEqual(order, ["kill", "proctitle", "plugins", "event_loop"])

    def test_gate_reads_the_raw_env_only(self):
        # Raw os.environ read: the key must never gain an environ.py entry
        # (binding R3 exclusion; same rule as SGLANG_IMPORT_GC_MAX_S).
        src = Path(dtm.__file__).read_text(encoding="utf-8")
        self.assertIn('os.environ.get("SGLANG_IMPORT_GC_OFF", "0")', src)
        from sglang.srt import environ

        self.assertFalse(
            any(
                "SGLANG_IMPORT_GC_OFF" in name
                for name in dir(environ) + dir(environ.envs)
            )
        )


class TestEngineBootGc(unittest.TestCase):
    PATH = REPO / "python" / "sglang" / "srt" / "entrypoints" / "engine.py"

    def _fences(self):
        text = self.PATH.read_text(encoding="utf-8")
        tree = ast.parse(text)
        cls = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.ClassDef) and n.name == "Engine"
        )
        fn = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "_launch_subprocesses"
        )
        launch_at = fence_at = None
        for i, stmt in enumerate(fn.body):
            if (
                isinstance(stmt, ast.Assign)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "_launch_scheduler_processes"
            ):
                launch_at = i
            if isinstance(stmt, ast.If) and KEY in ast.get_source_segment(text, stmt):
                fence_at = i
        return text, fn, launch_at, fence_at

    def test_fence_is_after_the_scheduler_launch_in_the_same_body(self):
        _, _, launch_at, fence_at = self._fences()
        self.assertIsNotNone(launch_at, "_launch_scheduler_processes assignment moved")
        self.assertIsNotNone(
            fence_at, "SGLANG_IMPORT_GC_OFF fence missing in _launch_subprocesses"
        )
        self.assertLess(launch_at, fence_at, "GC re-enable must run after the scheduler spawn")
        # The launcher module already owns the raw imports; no new import hunk.
        self.assertTrue(hasattr(engine_mod, "gc") or "import gc" in self.PATH.read_text(encoding="utf-8"))

    def test_executed_fence_enables_gc_only_for_key_1(self):
        text, fn, _, fence_at = self._fences()
        fence = fn.body[fence_at]
        code = textwrap.dedent(ast.get_source_segment(text, fence))
        for value, expect_call in (("1", True), ("0", False), (None, False)):
            fake_gc = SimpleNamespace(enable=MagicMock())
            fake_os = SimpleNamespace(environ={} if value is None else {KEY: value})
            exec(
                compile(code, "<engine-boot-gc-fence>", "exec"),
                {"os": fake_os, "gc": fake_gc},
            )
            if expect_call:
                fake_gc.enable.assert_called_once_with()
            else:
                fake_gc.enable.assert_not_called()


if __name__ == "__main__":
    unittest.main()
