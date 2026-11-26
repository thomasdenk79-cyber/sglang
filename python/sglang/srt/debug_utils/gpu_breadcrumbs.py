"""Stream-ordered breadcrumbs that name the last GPU phase that completed.

A sticky CUDA error (e.g. 719) surfaces at the next sync, far from the kernel
that faulted. Each marker enqueues a 4-byte device-to-host copy of a sequence
number into pinned host memory on the current stream. The copy only runs after
all earlier work on that stream finished, and pinned host memory stays readable
after the context is lost. On a crash, the last sequence number that landed
names the last completed phase; the first enqueued-but-missing one names the
phase that contains the faulting or stalled kernel.

No arithmetic, flag, memory or graph change: markers are skipped during graph
capture and compilation; a replayed graph is bracketed as a whole.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Deque, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_SEQ_SPACE = 1 << 16
_RING = 4096


class GpuBreadcrumbs:
    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        pin = self.device.type == "cuda"
        self._src = torch.arange(_SEQ_SPACE, dtype=torch.int32, device=self.device)
        self._host = torch.full((1,), -1, dtype=torch.int32, pin_memory=pin)
        self._seq = 0
        self._ring: Deque[Tuple[int, str, float]] = collections.deque(maxlen=_RING)
        self._lock = threading.Lock()

    def _skip(self) -> bool:
        compiler = getattr(torch, "compiler", None)
        if compiler is not None and compiler.is_compiling():
            return True
        return self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()

    def mark(self, label: str) -> None:
        if self._skip():
            return
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._ring.append((seq, label, time.time()))
        self._host.copy_(self._src[seq % _SEQ_SPACE], non_blocking=True)

    def report(self) -> List[str]:
        """Plain CPU read of pinned memory; issues no CUDA call."""
        landed = int(self._host[0])
        with self._lock:
            ring = list(self._ring)
        if not ring:
            return ["gpu-breadcrumbs: no marker enqueued"]
        last_seq, last_label, last_t = ring[-1]
        done: Optional[Tuple[int, str, float]] = None
        pending: Optional[Tuple[int, str, float]] = None
        for entry in ring:
            if entry[0] % _SEQ_SPACE == landed:
                done = entry
            elif done is not None and pending is None:
                pending = entry
        now = time.time()
        lines = [
            f"gpu-breadcrumbs: enqueued={last_seq} last={last_label!r} "
            f"enqueued_age_s={now - last_t:.3f}"
        ]
        if done is None:
            lines.append(f"gpu-breadcrumbs: landed seq {landed} not in ring")
        else:
            lines.append(
                f"gpu-breadcrumbs: COMPLETED seq={done[0]} {done[1]!r} "
                f"enqueued_age_s={now - done[2]:.3f}"
            )
            if pending is None:
                lines.append("gpu-breadcrumbs: all marked work completed")
            else:
                lines.append(
                    f"gpu-breadcrumbs: FIRST-INCOMPLETE seq={pending[0]} "
                    f"{pending[1]!r} enqueued_age_s={now - pending[2]:.3f}"
                )
        return lines


_instance: Optional[GpuBreadcrumbs] = None


def init(device) -> Optional[GpuBreadcrumbs]:
    global _instance
    if _instance is None:
        try:
            _instance = GpuBreadcrumbs(device)
        except Exception as e:  # diagnostics must never block startup
            logger.warning("gpu-breadcrumbs disabled: %s", e)
    return _instance


def mark(label: str) -> None:
    if _instance is not None:
        _instance.mark(label)


def log_report() -> None:
    if _instance is None:
        return
    try:
        for line in _instance.report():
            logger.error(line)
    except Exception as e:
        logger.error("gpu-breadcrumbs report failed: %s", e)


def attach_layer_hooks(model: torch.nn.Module, role: str) -> int:
    """Bracket each child of each decoder layer (eager forwards only)."""
    layers = next(
        (
            m
            for name, m in model.named_modules()
            if name.split(".")[-1] == "layers" and isinstance(m, torch.nn.ModuleList)
        ),
        None,
    )
    if layers is None:
        return 0
    n = 0
    for i, layer in enumerate(layers):
        for name, child in layer.named_children():
            tag = f"{role}:L{i}.{name}:{type(child).__name__}"
            child.register_forward_pre_hook(
                lambda _m, _a, _t=tag: mark("begin " + _t)
            )
            child.register_forward_hook(lambda _m, _a, _o, _t=tag: mark("end " + _t))
            n += 1
    return n
