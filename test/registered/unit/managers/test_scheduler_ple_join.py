# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""A06 R3 pin: the scheduler joins the deferred PLE table loads before it
reports ready over the init pipe. Without `ple_defer.wait_all("scheduler
ready")` between `Scheduler(...)` and `pipe_writer.send(get_init_info())` the
parent proceeds to serve while the PLE worker threads are still filling the
tables, and the first forwards read partially loaded embeddings.

The real `run_scheduler_process` cannot run on CPU (the Scheduler ctor needs a
device), so the honest proof follows the A06 none-mode sizing style: assert
the placement structurally on the AST, then exec the extracted statement
slice with a stubbed Scheduler and a recording `wait_all` to prove the order
ctor -> wait_all -> pipe send. Fragility: the slice is located by the
`Scheduler(server_args, port_args)` assignment and the
`pipe_writer.send(scheduler.get_init_info())` expression; renaming either
moves the gate, which is intended.
"""

import ast
import inspect
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.model_loader import ple_defer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]
SCHEDULER_SRC = REPO / "python" / "sglang" / "srt" / "managers" / "scheduler.py"
SOURCE = SCHEDULER_SRC.read_text(encoding="utf-8")


def _try_body():
    """The `try` body of run_scheduler_process that creates the Scheduler."""
    tree = ast.parse(SOURCE)
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "run_scheduler_process"
    )
    for node in ast.walk(fn):
        if not isinstance(node, ast.Try):
            continue
        if any(
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "Scheduler"
            for stmt in node.body
        ):
            return node.body
    raise AssertionError("no try-body creating Scheduler() in run_scheduler_process")


def _is_send(stmt):
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "send"
        and isinstance(stmt.value.func.value, ast.Name)
        and stmt.value.func.value.id == "pipe_writer"
    )


def _is_ctor(stmt):
    return (
        isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == "Scheduler"
    )


def _is_wait_all(stmt):
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "wait_all"
        and isinstance(stmt.value.func.value, ast.Name)
        and stmt.value.func.value.id == "ple_defer"
        and any(
            isinstance(a, ast.Constant) and a.value == "scheduler ready"
            for a in stmt.value.args
        )
    )


def _index(stmts, predicate, what):
    for i, stmt in enumerate(stmts):
        if predicate(stmt):
            return i
    raise AssertionError(f"missing statement: {what}")


class TestSchedulerPleJoin(unittest.TestCase):
    def test_wait_all_is_structurally_between_ctor_and_the_init_send(self):
        body = _try_body()
        ctor_at = _index(body, _is_ctor, "scheduler = Scheduler(...)")
        import_at = _index(
            body,
            lambda s: isinstance(s, ast.ImportFrom)
            and s.module == "sglang.srt.model_loader"
            and [a.name for a in s.names] == ["ple_defer"],
            "from sglang.srt.model_loader import ple_defer",
        )
        wait_at = _index(body, _is_wait_all, "ple_defer.wait_all('scheduler ready')")
        send_at = _index(body, _is_send, "pipe_writer.send(scheduler.get_init_info())")
        # All of them inside the same try; the join strictly precedes ready.
        self.assertLess(ctor_at, wait_at)
        self.assertLess(import_at, wait_at)
        self.assertLess(wait_at, send_at)
        # The deferred OEA hunk must not have crept in with this card.
        names = {
            f.func.attr
            for stmt in body
            for f in ast.walk(stmt)
            if isinstance(f, ast.Call) and isinstance(f.func, ast.Attribute)
        }
        self.assertNotIn("mark_serving", names)

    def test_executed_join_calls_wait_all_before_the_pipe_send(self):
        body = _try_body()
        ctor_at = _index(body, _is_ctor, "scheduler = Scheduler(...)")
        send_at = _index(body, _is_send, "pipe_writer.send(...)")
        lines = SOURCE.splitlines(keepends=True)
        code = textwrap.dedent("".join(lines[body[ctor_at].lineno - 1 : body[send_at].end_lineno]))

        order = []
        pipe_writer = MagicMock()
        pipe_writer.send.side_effect = lambda *a, **k: order.append("pipe_send")

        class _StubScheduler:
            def __init__(self, server_args, port_args):
                order.append("scheduler_ctor")

            def get_init_info(self):
                return {"stub": True}

        globals_dict = {
            "Scheduler": _StubScheduler,
            "get_foundry_adapter": lambda: SimpleNamespace(
                log_init_summary=lambda: None
            ),
            "server_args": SimpleNamespace(),
            "port_args": SimpleNamespace(),
            "pipe_writer": pipe_writer,
        }
        with patch.object(
            ple_defer,
            "wait_all",
            side_effect=lambda where: order.append(("wait_all", where)),
        ):
            exec(compile(code, "<ple-join-slice>", "exec"), globals_dict)

        self.assertEqual(
            order,
            ["scheduler_ctor", ("wait_all", "scheduler ready"), "pipe_send"],
        )
        # The readiness payload is still what the parent expects.
        pipe_writer.send.assert_called_once_with({"stub": True})

    def test_producer_wait_all_is_importable_and_takes_where(self):
        self.assertTrue(callable(ple_defer.wait_all))
        params = list(inspect.signature(ple_defer.wait_all).parameters)
        self.assertEqual(params, ["where"])
        # No deferred jobs: the real join is an immediate no-op (CPU-safe).
        ple_defer.wait_all("cpu-gate-empty-join")


if __name__ == "__main__":
    unittest.main()
