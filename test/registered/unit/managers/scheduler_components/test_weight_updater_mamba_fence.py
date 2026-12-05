# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""A06 R3 pin: a pending Mamba commit must be fenced before the weight-update
release path deregisters/pauses the KV and CUDA-graph memory savers. Native
teardown can release the physical slot addresses outside the current stream
(A04 pb_recovery_fence), so releasing those tags while a producer event is
still in flight lets the peer observe freed rows.

`release_memory_occupation` needs a live scheduler, so the honest CPU proof
is: locate the `_PB_TRIM5`-guarded fence on the AST, assert it precedes the
offload-tag subtraction and the first `pause(...)`, then exec the extracted
guarded statement against recording stubs (fence fires for KV/CUDA-graph
tags only when `_PB_TRIM5` is true, stays completely inert otherwise).
"""

import ast
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[5]  # .../test/registered/unit/managers/scheduler_components/
SRC = REPO / "python/sglang/srt/managers/scheduler_components/weight_updater.py"
TEXT = SRC.read_text(encoding="utf-8")

# The fence only tests membership, so distinct sentinels stand in for the
# real GPU_MEMORY_* constants (their import is asserted separately).
_KV, _GRAPH, _WEIGHTS = "kv", "graph", "weights"


def _release_fn():
    tree = ast.parse(TEXT)
    cls = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "SchedulerWeightUpdaterManager"
    )
    return next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "release_memory_occupation"
    )


def _fence_stmt(fn):
    for stmt in fn.body:
        if (
            isinstance(stmt, ast.If)
            and "_PB_TRIM5" in ast.get_source_segment(TEXT, stmt.test)
            and "wait_for_pending_commit" in ast.get_source_segment(TEXT, stmt)
        ):
            return stmt
    raise AssertionError("no _PB_TRIM5-guarded wait_for_pending_commit fence in release_memory_occupation")


def _exec_fence(events, *, trim5, tags, mamba_pool="SENTINEL_POOL"):
    fn = _release_fn()
    code = textwrap.dedent(ast.get_source_segment(TEXT, _fence_stmt(fn)))
    pool_host = SimpleNamespace(
        mamba_pool=None if mamba_pool is None else object.__new__(type("P", (), {}))
    )
    ns = {
        "_PB_TRIM5": trim5,
        "GPU_MEMORY_TYPE_KV_CACHE": _KV,
        "GPU_MEMORY_TYPE_CUDA_GRAPH": _GRAPH,
        "tags": tags,
        "self": SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=SimpleNamespace(req_to_token_pool=pool_host))
        ),
        "wait_for_pending_commit": lambda pool, *, host: events.append(("wait", pool, host)),
    }
    exec(compile(code, "<wu-fence>", "exec"), ns)
    return ns


class TestWeightUpdaterMambaFence(unittest.TestCase):
    def test_fence_precedes_the_offload_subtraction_and_first_pause(self):
        fn = _release_fn()
        fence_at = fn.body.index(_fence_stmt(fn))
        release_at = next(
            i
            for i, stmt in enumerate(fn.body)
            if "offload_tags" in ast.get_source_segment(TEXT, stmt)
            and isinstance(stmt, ast.Assign)
        )
        pause_at = next(
            i
            for i, stmt in enumerate(fn.body)
            if "memory_saver_adapter.pause" in ast.get_source_segment(TEXT, stmt)
        )
        self.assertLess(fence_at, release_at)
        self.assertLess(fence_at, pause_at)
        # A06 takes no new environ key: the gate stays the raw HBMTP_PB_TRIM5
        # read inside pb_recovery_fence (producer verified at head).
        from sglang.srt.mem_cache import pb_recovery_fence

        self.assertTrue(callable(pb_recovery_fence.wait_for_pending_commit))
        self.assertIn(
            "from sglang.srt.mem_cache.pb_recovery_fence import _PB_TRIM5, wait_for_pending_commit",
            TEXT,
        )

    def test_fence_fires_for_kv_and_graph_tags_when_trim5_on(self):
        for tags in ([_KV], [_GRAPH], [_WEIGHTS, _KV, _GRAPH]):
            events = []
            ns = _exec_fence(events, trim5=True, tags=tags)
            self.assertEqual(len(events), 1, tags)
            name, pool, host = events[0]
            self.assertEqual(name, "wait")
            self.assertTrue(host, "weight release is a host-side native teardown")
            self.assertIsNot(pool, None)
            # The pool row is read through the tp_worker.model_runner chain.
            self.assertIs(
                pool,
                ns["self"].tp_worker.model_runner.req_to_token_pool.mamba_pool,
            )

    def test_fence_is_inert_without_trim5_or_irrelevant_tags(self):
        events = []
        _exec_fence(events, trim5=False, tags=[_KV, _GRAPH])
        self.assertEqual(events, [], "HBMTP_PB_TRIM5=0 (the default) must touch no event")
        events = []
        _exec_fence(events, trim5=True, tags=[_WEIGHTS])
        self.assertEqual(events, [], "weights-only release must not fence Mamba")

    def test_missing_mamba_pool_degrades_to_none_like_base(self):
        # Models without a hybrid pool keep the stock path: the fence passes
        # None, and wait_for_pending_commit(None) is the producer's no-op.
        from sglang.srt.mem_cache.pb_recovery_fence import wait_for_pending_commit

        events = []
        _exec_fence(events, trim5=True, tags=[_KV], mamba_pool=None)
        self.assertEqual(events, [("wait", None, True)])
        wait_for_pending_commit(None, host=True)  # must not raise


if __name__ == "__main__":
    unittest.main()
