"""Deferred bookkeeping for the buffer-mode ownership fence.

The ownership fence is the comparison that proves the device rows a load-back
was published under still belong to that load-back. The comparison itself runs
on the GPU (``(canonical != device_indices).any()``), but deciding it used to
cost the scheduler thread two host round-trips per completed load-back:

* ``copied.synchronize()`` waits for the H2D copy of the verdict byte. That
  copy rides the *current* stream, so the wait also drains everything already
  queued on it -- this is the stall PLAN-2026-11-21.md (W3) had to locate.
* ``mismatch.item()`` is a second round-trip.

This module moves only the *decision* off the scheduler thread. The comparison
is still submitted immediately and still keeps its inputs alive (the verdict
tensor and the host page), so the fence stays sound: a load-back is never
retired and its host bounce is never freed before the verdict is known. With
``SGLANG_OPT_HICACHE_DEFER_OWNERSHIP_VERIFY=1`` the scheduler only asks
``query()`` and, if the verdict is not ready, returns to the event loop; the
pump in :meth:`UnifiedRadixCache.check_hicache_events` finishes the load-back
on a later step.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

#: How long a verdict may stay outstanding before it is counted as overdue.
#: Chosen so a verdict that survives several hundred scheduler steps is
#: surfaced: the copy itself is microseconds, so surviving that long means the
#: stream is congested or the event was recorded on the wrong stream.
OVERDUE_SECONDS = 5.0


@dataclass
class PendingVerdict:
    """One load-back whose ownership verdict is still in flight."""

    load_back_id: int
    event: Any
    mismatch: Any
    violation: str
    #: Diagnostic only: the controller prefetch opid and the device-side
    #: opid of the H2D, so a stalled verdict can be traced to one transfer.
    host_opid: Optional[int] = None
    device_opid: Optional[int] = None
    submitted_at: float = field(default_factory=time.monotonic)
    #: Set once the load-back has been completed, so a pump and an ack can
    #: never both retire the same host bounce.
    closed: bool = False

    def verdict_ready(self) -> bool:
        """Whether the verdict byte can be read without blocking the caller.

        ``query()`` only inspects the event record, so a False return costs a
        single cheap driver call. After a True return the copy has landed and
        the host page is resident: reading the tensor cannot block.
        """
        return bool(self.event.query())

    def verdict(self) -> bool:
        """Read the verdict byte, refusing to read one that has not landed.

        The guard lives here rather than in the caller so the rule cannot be
        bypassed: an unguarded read would be the host round-trip this whole
        module exists to remove.
        """
        if not self.verdict_ready():
            raise RuntimeError(
                f"HiCache ownership verdict {self.load_back_id} read before "
                "its copy landed; the pump must check verdict_ready() first"
            )
        return bool(self.mismatch.item())

    def age(self, now: Optional[float] = None) -> float:
        return (now if now is not None else time.monotonic()) - self.submitted_at


@dataclass
class DrainReport:
    """Outcome of one non-blocking drain, for metrics and for the tests."""

    closed: int = 0
    still_pending: int = 0
    forced: int = 0
    overdue: int = 0
    oldest_age_s: float = 0.0
    max_pending: int = 0

    def as_dict(self) -> Dict[str, float]:
        return {
            "closed": self.closed,
            "still_pending": self.still_pending,
            "forced": self.forced,
            "overdue": self.overdue,
            "oldest_age_s": self.oldest_age_s,
            "max_pending": self.max_pending,
        }


class OwnershipLedger:
    """Ledger of outstanding ownership verdicts, drained without blocking.

    The ledger holds a reference to the verdict tensor and the GPU event, so a
    pending decision keeps its inputs alive; ``enforce_bound`` is the safety
    valve that refuses to let a stalled stream grow the ledger without limit.
    """

    def __init__(
        self,
        max_pending: int = 512,
        *,
        overdue_seconds: float = OVERDUE_SECONDS,
    ) -> None:
        self._pending: Deque[PendingVerdict] = deque()
        self._by_id: Dict[int, PendingVerdict] = {}
        self.max_pending = int(max_pending)
        self.overdue_seconds = float(overdue_seconds)
        # Counters for the scheduler_wait histogram and the CPU tests.
        self.added_total = 0
        self.closed_total = 0
        self.forced_total = 0
        self.violations_total = 0
        self.overdue_total = 0
        self.max_pending_seen = 0

    # ---- inspection -----------------------------------------------------
    def __len__(self) -> int:
        return len(self._pending)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def is_pending(self, load_back_id: int) -> bool:
        entry = self._by_id.get(load_back_id)
        return entry is not None and not entry.closed

    def entry(self, load_back_id: int) -> Optional[PendingVerdict]:
        return self._by_id.get(load_back_id)

    def oldest_age(self, now: Optional[float] = None) -> float:
        if not self._pending:
            return 0.0
        return self._pending[0].age(now)

    # ---- submission -----------------------------------------------------
    def add(
        self,
        load_back_id: int,
        event: Any,
        mismatch: Any,
        violation: str,
        *,
        host_opid: Optional[int] = None,
        device_opid: Optional[int] = None,
    ) -> PendingVerdict:
        """Record a verdict that was already submitted to the GPU."""
        existing = self._by_id.get(load_back_id)
        if existing is not None and not existing.closed:
            # Re-submitting the same load-back would double-retire its bounce.
            return existing
        entry = PendingVerdict(
            load_back_id=load_back_id,
            event=event,
            mismatch=mismatch,
            violation=violation,
            host_opid=host_opid,
            device_opid=device_opid,
        )
        self._pending.append(entry)
        self._by_id[load_back_id] = entry
        self.added_total += 1
        self.max_pending_seen = max(self.max_pending_seen, len(self._pending))
        return entry

    # ---- draining -------------------------------------------------------
    def drain_ready(
        self, *, now: Optional[float] = None
    ) -> Tuple[List[PendingVerdict], DrainReport]:
        """Close every verdict whose copy has landed; never call ``synchronize``.

        Entries come back in submission order so retirement follows the
        load-back FIFO. The caller reads ``entry.verdict()`` and decides what a
        True means: the ledger only tracks what is outstanding.
        """
        now = time.monotonic() if now is None else now
        report = DrainReport(max_pending=len(self._pending))
        closed: List[PendingVerdict] = []
        while self._pending:
            entry = self._pending[0]
            if entry.closed:
                self._pending.popleft()
                continue
            if not entry.verdict_ready():
                # Head-of-line: verdicts share the copy stream and must be
                # retired in submission order, so a later one is not consulted.
                break
            self._pending.popleft()
            entry.closed = True
            self._by_id.pop(entry.load_back_id, None)
            closed.append(entry)
            self.closed_total += 1
        report.closed = len(closed)
        report.still_pending = len(self._pending)
        if self._pending:
            head = self._pending[0]
            report.oldest_age_s = head.age(now)
            if report.oldest_age_s > self.overdue_seconds:
                report.overdue += 1
                self.overdue_total += 1
        report.max_pending = max(report.max_pending, self.max_pending_seen)
        return closed, report

    def force_oldest(self) -> Optional[PendingVerdict]:
        """Retire the oldest entry without consulting its verdict.

        Safety valve for the bound. The host page and the verdict tensor stay
        alive with the entry, so nothing is read early and nothing is freed
        early; the cost is that the fence for that one load-back is skipped,
        which is logged as a counted event rather than silently dropped.
        """
        if not self._pending:
            return None
        entry = self._pending.popleft()
        entry.closed = True
        self.forced_total += 1
        return entry

    def enforce_bound(self) -> int:
        """Cap the ledger: a verdict that will not land must not grow memory."""
        forced = 0
        while len(self._pending) > self.max_pending:
            if self.force_oldest() is not None:
                forced += 1
        return forced

    def reset(self) -> None:
        """Drop all outstanding verdicts (stream teardown / flush_cache)."""
        self._pending.clear()
        self._by_id.clear()

    # ---- internals ------------------------------------------------------
    def counters(self) -> Dict[str, int]:
        return {
            "added": self.added_total,
            "closed": self.closed_total,
            "forced": self.forced_total,
            "violations": self.violations_total,
            "overdue": self.overdue_total,
            "pending": len(self._pending),
        }
