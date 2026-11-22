"""Scheduler-thread wait accounting for HiCache.

Why this exists
    The fleet already measures how long a KV *copy* takes
    (``sglang:hicache_backup_duration_seconds``) and how long a *load-back*
    takes (``sglang:load_back_duration_seconds``). Neither answers the operator
    question the W3 plan asks: **how long did the scheduler thread sit still
    waiting for a transfer?** Without that number "HiCache never blocks
    inference" is a claim, not a measurement.

    This module is the single place that number is produced. It is torch-free
    on purpose: the scheduler calls it from paths that a CPU test must be able
    to drive.

Usage
    from sglang.srt.mem_cache.scheduler_wait import observed_wait

    with observed_wait("write_back_drain"):
        ...                 # code that may park the scheduler thread

The metrics collector registers itself through ``register_reporter`` at
startup; with no reporter registered every call is a cheap no-op, so unit
tests and non-server entry points pay nothing.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import Callable, Dict, List, Optional

# A reporter takes (kind, seconds) and is expected not to raise.
Reporter = Callable[[str, float], None]

_lock = threading.Lock()
_reporter: Optional[Reporter] = None

# Kinds the W3 audit recognises. Unknown kinds are still recorded, so adding a
# new instrumented site cannot silently drop data.
KNOWN_KINDS = (
    "write_back_drain",       # writing_check(write_back=True)
    "ownership_verify",       # buffer-mode ownership fence
    "ownership_drain",        # non-blocking pump of parked verdicts
    "load_ack",               # loading_check's per-ack event wait
    "pp_detach_drain",        # _bound_async_work's out-of-window Work.wait()
    "prebuilt_result",        # process_batch_result's copy_done fence
    "storage_xfer_poll",      # NIXL/file transfer completion poll
    "worker_join",            # storage worker teardown join
)

#: Half a decode step at 20 ms ITL. A single scheduler wait longer than this is
#: what the operator wants to see without a profiler, so it is logged once per
#: kind per cooldown, not per occurrence.
WARN_SECONDS = 0.05
_WARN_COOLDOWN_SECONDS = 30.0

_logger = logging.getLogger(__name__)
_warned_at: Dict[str, float] = {}


def _warn_throttled(kind: str, elapsed: float, limit: float) -> None:
    """Log a long scheduler wait, at most once per kind per cooldown."""
    now = time.monotonic()
    last = _warned_at.get(kind, 0.0)
    if now - last < _WARN_COOLDOWN_SECONDS:
        return
    _warned_at[kind] = now
    _logger.warning(
        "scheduler waited %.3f s on hicache site=%s (warn limit %.3f s); "
        "see sglang:scheduler_hicache_wait_seconds",
        elapsed,
        kind,
        limit,
    )

# Ring buffer of the most recent waits, so a hung scheduler can be diagnosed
# from the outside without a profiler. Bounded: the scheduler may call this in
# a hot loop.
_RECENT_LIMIT = 256
_recent: List[Dict[str, object]] = []


def register_reporter(reporter: Optional[Reporter]) -> None:
    """Install (or clear) the sink for observed waits."""
    global _reporter
    with _lock:
        _reporter = reporter


def current_reporter() -> Optional[Reporter]:
    return _reporter


def record_wait(kind: str, seconds: float) -> None:
    """Report one observed scheduler wait to the installed sink."""
    if seconds < 0:
        seconds = 0.0
    with _lock:
        entry = {"kind": kind, "seconds": seconds, "at": time.monotonic()}
        _recent.append(entry)
        if len(_recent) > _RECENT_LIMIT:
            del _recent[: len(_recent) - _RECENT_LIMIT]
        reporter = _reporter
    if reporter is not None:
        try:
            reporter(kind, seconds)
        except Exception:
            # Instrumentation must never break the serving path.
            pass


@contextlib.contextmanager
def observed_wait(kind: str, warn_seconds: Optional[float] = None):
    """Time the block; record it only when it actually blocked.

    A zero measurement means the object was already ready, which is the normal
    case for the query-guarded poll paths; recording those would bury the
    stalls that matter under a flood of zeros.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        observe_wait_since(kind, start, warn_seconds=warn_seconds)


def observe_wait_since(
    kind: str, started: float, *, warn_seconds: Optional[float] = None
) -> float:
    """Record the wait that began at ``started`` (a ``perf_counter`` value).

    Split out from :func:`observed_wait` because a site that has to branch
    before it can time the block -- the ownership fence decides whether it
    blocked at all -- takes the timestamp itself.
    """
    elapsed = time.perf_counter() - started
    if elapsed < 0:
        elapsed = 0.0
    if elapsed > 0:
        record_wait(kind, elapsed)
        limit = WARN_SECONDS if warn_seconds is None else float(warn_seconds)
        if elapsed >= limit:
            _warn_throttled(kind, elapsed, limit)
    return elapsed


def recent_waits() -> List[Dict[str, object]]:
    """Copy of the tail of observed waits (newest last)."""
    with _lock:
        return list(_recent)


def reset_for_tests() -> None:
    """Clear recorded state; tests must not see each other's data."""
    global _recent
    with _lock:
        _recent = []
        _reporter = None
