"""Scheduler non-blocking guarantees for HiCache host/NIXL transfers (W3).

Two layers, both CPU-only on purpose. The static layer is the reachability
gate (``hicache_sync_audit``): it pins which synchronous waits may sit on the
scheduler thread, so a future change that blocks there fails a test instead of
showing up as an ITL spike. The behavioural layer covers the two modules that
replace the one live stall with an observed, deferred verdict
(``mem_cache.ownership_ledger`` and ``mem_cache.scheduler_wait``).

The GPU half of the guarantee -- event ordering on ``stream_load_back`` and the
real cost of a host bounce -- is measured, not asserted here: the deferred
mode has to win an ITL A/B on hardware before it is worth a default flip, and
that window is a separate task.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
PY_ROOT = REPO_ROOT / "python"
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hicache_sync_audit  # noqa: E402


def _load_standalone(alias: str, relpath: str):
    """Load a stdlib-only product module without importing the ``sglang`` package.

    ``sglang/__init__.py`` pulls the language frontend, torch and tqdm in, which
    a CPU gate must not need. All three modules here are deliberately free of
    them, so loading by file path also proves the claim the gate rests on.
    """
    spec = importlib.util.spec_from_file_location(alias, PY_ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


scheduler_wait = _load_standalone(
    "hcnb_scheduler_wait", "sglang/srt/mem_cache/scheduler_wait.py"
)
ownership_ledger = _load_standalone(
    "hcnb_ownership_ledger", "sglang/srt/mem_cache/buffer_mode/ownership_ledger.py"
)
hcnb_environ = _load_standalone("hcnb_environ", "sglang/srt/environ.py")


def _text(relpath: str) -> str:
    return (REPO_ROOT / "python" / relpath).read_text(encoding="utf-8")


def _function_source(src: str, name: str) -> str:
    """Source of the first function/method named ``name``, or fail the test."""
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            segment = ast.get_source_segment(src, node)
            if segment:
                return segment
    raise AssertionError(f"function {name} not found")


def _blocking_calls(src: str, name: str) -> list:
    """Call expressions in ``name`` that the audit classifies as blocking."""
    forbidden = set(hicache_sync_audit.FORBIDDEN_ON_SCHEDULER_PATH)
    found = []
    for node in ast.walk(ast.parse(src)):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            for call in ast.walk(node):
                if isinstance(call, ast.Call):
                    _, tail = hicache_sync_audit._call_name(call)
                    if tail in forbidden:
                        found.append(tail)
    return found


class _FakeEvent:
    """Host transfer event: only ready when the test says so.

    ``synchronize`` raises on purpose. Any code path that reaches it in these
    tests has broken the non-blocking guarantee, and the test fails there.
    """

    def __init__(self, ready=False):
        self._ready = ready
        self.synchronize_calls = 0
        self.query_calls = 0

    def query(self):
        self.query_calls += 1
        return self._ready

    def synchronize(self):
        self.synchronize_calls += 1
        raise AssertionError("synchronize() reached on the scheduler path")

    def mark_ready(self):
        self._ready = True


class _FakeMismatch:
    def __init__(self, value=False):
        self.value = value
        self.item_calls = 0

    def item(self):
        self.item_calls += 1
        return self.value


class TestAuditGate(unittest.TestCase):
    """The reachability audit is the regression contract: run it, pin it."""

    @classmethod
    def setUpClass(cls):
        cls.report = hicache_sync_audit.audit(str(REPO_ROOT))

    def test_no_new_blocking_site_and_no_drift(self):
        # A blocking call appearing on the scheduler path, a baseline entry that
        # disappeared, and a baseline entry whose verdict changed all fail here.
        self.assertEqual(self.report["violations"], {})
        self.assertEqual(self.report["unbaselined"], {})
        self.assertEqual(self.report["missing"], [])

    def test_scheduler_findings_are_exactly_the_baseline(self):
        self.assertEqual(set(self.report["scheduler"]), set(hicache_sync_audit.SCHEDULER_BASELINE))

    def test_only_the_ownership_fence_is_live(self):
        # One live stall in the running configuration; everything else is
        # latent (needs pp/tp>1 or write_back), polled, or a fault fence.
        live = [
            slot
            for slot in self.report["scheduler"]
            if hicache_sync_audit.SCHEDULER_BASELINE[slot][0] == "live"
        ]
        self.assertEqual(len(live), 1)
        self.assertIn("buffer_mode/pipeline.py", live[0])
        self.assertIn("check.copied.synchronize()", live[0])

    def test_nixl_and_storage_waits_stay_off_the_scheduler_path(self):
        worker = set(self.report["worker_only"])
        self.assertTrue(any("cache_controller.py" in slot for slot in worker))
        # The NIXL transfer poll is the longest known wait in the HiCache path
        # (it sleeps until DONE). Its place is a storage worker, never the
        # scheduler thread; the baseline must never grow a site from this file.
        self.assertFalse(
            any(
                "storage/nixl" in slot
                for slot in list(self.report["scheduler"])
                + list(self.report["violations"])
            )
        )
        self.assertIn(
            "python/sglang/srt/managers/cache_controller.py:1662 queue_get_blocking self.prefetch_queue.get()",
            worker,
        )

    def test_rejects_a_root_without_the_scheduler(self):
        with self.assertRaises(hicache_sync_audit.AuditError):
            hicache_sync_audit.audit(str(REPO_ROOT / "docs"))


class TestOwnershipLedger(unittest.TestCase):
    def setUp(self):
        self.ledger = ownership_ledger.OwnershipLedger(max_pending=2, overdue_seconds=1.0)

    def test_pending_verdict_is_deferred_not_waited(self):
        event = _FakeEvent(ready=False)
        mismatch = _FakeMismatch()
        self.ledger.add(7, event, mismatch, "row mismatch", host_opid=11)
        self.assertTrue(self.ledger.is_pending(7))

        closed, report = self.ledger.drain_ready()
        self.assertEqual(closed, [])
        self.assertEqual((report.closed, report.still_pending), (0, 1))
        self.assertEqual(event.synchronize_calls, 0)
        self.assertGreaterEqual(event.query_calls, 1)
        self.assertEqual(mismatch.item_calls, 0)

        event.mark_ready()
        closed, report = self.ledger.drain_ready()
        self.assertEqual([e.load_back_id for e in closed], [7])
        self.assertEqual((report.closed, report.still_pending), (1, 0))
        self.assertFalse(self.ledger.is_pending(7))
        self.assertFalse(closed[0].closed is False)

    def test_head_of_line_order_is_preserved(self):
        first, second = _FakeEvent(ready=False), _FakeEvent(ready=False)
        self.ledger.add(1, first, _FakeMismatch(), "a")
        self.ledger.add(2, second, _FakeMismatch(), "b")
        # Only the younger one landed: submission order must hold, so nothing
        # retires yet (retiring 2 first would free its bounce out of order).
        second.mark_ready()
        closed, _ = self.ledger.drain_ready()
        self.assertEqual(closed, [])
        first.mark_ready()
        closed, _ = self.ledger.drain_ready()
        self.assertEqual([e.load_back_id for e in closed], [1, 2])

    def test_duplicate_add_is_idempotent(self):
        event = _FakeEvent(ready=True)
        first = self.ledger.add(3, event, _FakeMismatch(), "a")
        again = self.ledger.add(3, event, _FakeMismatch(), "b")
        self.assertIs(first, again)
        self.assertEqual(self.ledger.pending_count, 1)
        self.assertEqual(self.ledger.added_total, 1)

    def test_verdict_read_is_guarded(self):
        entry = self.ledger.add(4, _FakeEvent(ready=False), _FakeMismatch(True), "a")
        # An unguarded read is exactly the host round-trip this module exists to
        # remove, so the ledger refuses it rather than trusting the caller.
        with self.assertRaises(RuntimeError):
            entry.verdict()
        entry.event.mark_ready()
        self.assertTrue(entry.verdict())

    def test_overdue_head_is_reported(self):
        self.ledger.add(5, _FakeEvent(ready=False), _FakeMismatch(), "a")
        import time as _time

        closed, report = self.ledger.drain_ready(now=_time.monotonic() + 10.0)
        self.assertEqual(closed, [])
        self.assertEqual(report.overdue, 1)
        self.assertEqual(self.ledger.overdue_total, 1)
        self.assertGreater(report.oldest_age_s, 5.0)

    def test_bound_forces_the_oldest_without_blocking(self):
        events = []
        for index in range(5):
            event = _FakeEvent(ready=False)
            events.append(event)
            self.ledger.add(index, event, _FakeMismatch(), f"v{index}")
        self.assertEqual(self.ledger.enforce_bound(), 3)
        self.assertEqual(self.ledger.pending_count, 2)
        self.assertEqual(self.ledger.forced_total, 3)
        self.assertEqual([e.load_back_id for e in self.ledger._pending], [3, 4])
        for event in events:
            self.assertEqual(event.synchronize_calls, 0)

    def test_reset_drops_outstanding_verdicts(self):
        self.ledger.add(6, _FakeEvent(ready=False), _FakeMismatch(), "a")
        self.ledger.reset()
        self.assertEqual(self.ledger.pending_count, 0)
        self.assertFalse(self.ledger.is_pending(6))

    def test_counters_track_the_life_of_a_verdict(self):
        self.ledger.add(8, _FakeEvent(ready=True), _FakeMismatch(), "a")
        self.ledger.drain_ready()
        self.assertEqual(
            self.ledger.counters(),
            {
                "added": 1,
                "closed": 1,
                "forced": 0,
                "violations": 0,
                "overdue": 0,
                "pending": 0,
            },
        )


class TestSchedulerWait(unittest.TestCase):
    def setUp(self):
        scheduler_wait.reset_for_tests()

    def tearDown(self):
        scheduler_wait.reset_for_tests()

    def test_recorded_wait_reaches_the_reporter(self):
        seen = []
        scheduler_wait.register_reporter(lambda kind, seconds: seen.append((kind, seconds)))
        with scheduler_wait.observed_wait("ownership_drain"):
            pass
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], "ownership_drain")
        self.assertGreaterEqual(seen[0][1], 0.0)
        recent = scheduler_wait.recent_waits()
        self.assertEqual(recent[-1]["kind"], "ownership_drain")

    def test_reporter_exception_never_breaks_the_serving_path(self):
        def boom(kind, seconds):
            raise RuntimeError("metrics backend down")

        scheduler_wait.register_reporter(boom)
        with scheduler_wait.observed_wait("write_back_drain"):
            pass  # must not raise
        self.assertEqual(len(scheduler_wait.recent_waits()), 1)

    def test_long_wait_warns_once_per_cooldown(self):
        logger = logging.getLogger(scheduler_wait.__name__)
        scheduler_wait._warned_at.clear()
        with self.assertLogs(logger, level="WARNING") as captured:
            scheduler_wait._warn_throttled("ownership_verify", 0.4, 0.05)
            scheduler_wait._warn_throttled("ownership_verify", 0.4, 0.05)
        self.assertEqual(len(captured.output), 1)
        self.assertIn("ownership_verify", captured.output[0])

    def test_recent_ring_is_bounded_and_newest_last(self):
        for index in range(400):
            scheduler_wait.record_wait("load_ack", index / 1000.0)
        recent = scheduler_wait.recent_waits()
        self.assertEqual(len(recent), scheduler_wait._RECENT_LIMIT)
        self.assertEqual(recent[-1]["seconds"], 399 / 1000.0)

    def test_unknown_kind_is_still_recorded(self):
        # Dropping an unknown kind would hide a new instrumented site; recording
        # it means the histogram gets the series and the audit gets the notice.
        self.assertNotIn("a_new_site", scheduler_wait.KNOWN_KINDS)
        seen = []
        scheduler_wait.register_reporter(lambda kind, seconds: seen.append(kind))
        scheduler_wait.record_wait("a_new_site", 0.001)
        self.assertEqual(seen, ["a_new_site"])


class TestInstrumentedSites(unittest.TestCase):
    """Static guards for what a CPU test cannot execute."""

    def test_new_modules_stay_torch_free(self):
        for relpath in (
            "sglang/srt/mem_cache/scheduler_wait.py",
            "sglang/srt/mem_cache/buffer_mode/ownership_ledger.py",
        ):
            for node in ast.walk(ast.parse(_text(relpath))):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    name = getattr(node, "module", None) or ""
                    if isinstance(node, ast.Import):
                        name = node.names[0].name
                    self.assertFalse(name.startswith("torch"), f"{relpath}: {name}")

    def test_ownership_fence_polls_before_it_blocks(self):
        src = _text("sglang/srt/mem_cache/buffer_mode/pipeline.py")
        verify = _function_source(src, "_verify_ownership")
        self.assertIn("SGLANG_OPT_HICACHE_DEFER_OWNERSHIP_VERIFY", verify)
        self.assertIn(".query()", verify)
        self.assertIn("_ownership_ledger.add(", verify)
        # The deferred branch must not reach the blocking call at all.
        deferred = verify.split("if not check.copied.query():", 1)[1]
        self.assertNotIn("synchronize(", deferred.split("def ", 1)[0])

    def test_pump_is_non_blocking_by_construction(self):
        src = _text("sglang/srt/mem_cache/buffer_mode/pipeline.py")
        pump = _function_source(src, "drain_ownership_verdicts")
        self.assertEqual(_blocking_calls(src, "drain_ownership_verdicts"), [])
        self.assertIn("drain_ready", pump)
        self.assertIn("enforce_bound", pump)
        # And it is pumped every scheduler step, not from a callback that can
        # be starved: the call sits in check_hicache_events.
        urc = _text("sglang/srt/mem_cache/unified_radix_cache.py")
        self.assertIn(
            "drain_ownership_verdicts", _function_source(urc, "check_hicache_events")
        )

    def test_parked_load_backs_hold_the_pipeline_busy(self):
        # Freeing the host bounce is tied to the verdict, so an idle check must
        # see a parked frame; otherwise a session could lease-clean around it.
        src = _text("sglang/srt/mem_cache/buffer_mode/pipeline.py")
        idle = _function_source(src, "is_idle")
        self.assertIn("_parked_load_backs", idle)
        self.assertIn("_ownership_ledger", idle)
        reset = _function_source(src, "reset")
        self.assertIn("_ownership_ledger", reset)
        self.assertIn("_parked_load_backs", reset)

    def test_ledger_drain_never_synchronizes(self):
        src = _text("sglang/srt/mem_cache/buffer_mode/ownership_ledger.py")
        self.assertEqual(_blocking_calls(src, "drain_ready"), [])
        self.assertEqual(_blocking_calls(src, "force_oldest"), [])

    def test_wait_histogram_is_registered_with_a_kind_label(self):
        src = _text("sglang/srt/observability/metrics_collector.py")
        self.assertIn('"sglang:scheduler_hicache_wait_seconds"', src)
        self.assertIn('labelnames=list(labels.keys()) + ["kind"]', src)
        self.assertIn("def observe_scheduler_hicache_wait(self, kind: str, seconds: float)", src)
        # Buckets must cover both a cheap poll and a multi-second stall, or the
        # histogram cannot separate them.
        self.assertIn("0.0001", src.split("bucket_scheduler_wait")[1][:400])
        self.assertIn("30.0", src.split("bucket_scheduler_wait")[1][:400])

    def test_reporter_is_wired_into_the_cache(self):
        src = _text("sglang/srt/mem_cache/base_prefix_cache.py")
        init = _function_source(src, "init_metrics_collector")
        self.assertIn("register_reporter(self.metrics_collector.observe_scheduler_hicache_wait)", init)

    def test_instrumented_drains_report_their_kind(self):
        urc = _text("sglang/srt/mem_cache/unified_radix_cache.py")
        self.assertIn('observe_wait_since("write_back_drain"', urc)
        self.assertIn('observe_wait_since("pp_detach_drain"', urc)
        self.assertIn('observe_wait_since("load_ack"', urc)

    def test_flags_default_to_the_safe_side(self):
        # Off by default: the deferred fence must win a GPU A/B before it is
        # worth a flip, so the safe form stays the shipped behaviour.
        envs = hcnb_environ.Envs()
        self.assertIs(envs.SGLANG_OPT_HICACHE_DEFER_OWNERSHIP_VERIFY.default, False)
        self.assertFalse(bool(hcnb_environ.envs.SGLANG_OPT_HICACHE_DEFER_OWNERSHIP_VERIFY.get()))
        self.assertGreater(
            int(envs.SGLANG_OPT_HICACHE_OWNERSHIP_LEDGER_MAX.default), 0
        )
        self.assertLessEqual(int(envs.SGLANG_OPT_HICACHE_OWNERSHIP_LEDGER_MAX.default), 4096)


if __name__ == "__main__":
    unittest.main(verbosity=2)
