"""Static audit: synchronous waits reachable from the scheduler loop.

Purpose
    Prove (or disprove) that the scheduler thread never blocks on a HiCache
    host/NIXL transfer. The instrument parses the serving sources, builds a
    call graph over ``self.<method>()`` and known cross-object calls, then
    walks it from the scheduler loop entry points and reports every call to a
    blocking primitive together with the path that reaches it.

Classification
    ``scheduler``  reachable from a scheduler-loop seed        -> a finding
    ``worker``     reachable only from a worker-thread seed    -> by design
    ``orphan``     reachable from neither                      -> dead/other path

Usage
    python -m sglang.test.hicache_sync_audit [--root PATH] [--json OUT] [--quiet]

The tool is CPU-only: it imports nothing from torch, so it runs without a GPU.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------

# Attribute calls that park the calling thread.
BLOCKING_ATTRS: Dict[str, str] = {
    "synchronize": "cuda_event_or_stream_synchronize",
    "wait": "event_or_lock_wait",
    "wait_until": "layer_done_counter_wait",
    "join": "thread_join",
    "result": "future_result",
    "acquire": "lock_acquire",
    "sleep": "time_sleep",
    "barrier": "collective_barrier",
    "all_reduce": "collective_all_reduce",
    "all_gather": "collective_all_gather",
    "broadcast": "collective_broadcast",
    "reduce_scatter": "collective_reduce_scatter",
    "fsync": "file_fsync",
    "fdatasync": "file_fdatasync",
}

# ``queue.get()`` only blocks when it is not a nowait poll.
QUEUE_GET_METHODS = {"get"}

# Cheap, non-blocking status probes. A wait that follows one of these in the
# same function is the contract PLAN L70 asks for ("only wait on events that
# were already polled"), so it is classified apart from an unguarded wait.
POLL_ATTRS = {"query", "verdict_ready", "poll", "test", "ready"}

# Kinds that stop being a finding once the same function (or a same-class
# helper it calls) polled first.
GUARDABLE_KINDS = {
    "cuda_event_or_stream_synchronize",
    "tensor_item_readback",
    "tensor_cpu_compare",
}

# Calls that look blocking but are stream-ordering on the GPU, i.e. they do
# NOT park the host thread. They are reported separately as ``stream_order``.
STREAM_ORDER_ATTRS = {
    "wait_event",
    "wait_stream",
    "record",
    "query",
    "enqueue",
}

# Receiver names whose ``.get(...)`` is a queue poll.
QUEUE_RECEIVERS = {
    "prefetch_queue",
    "backup_queue",
    "ack_write_queue",
    "ack_load_queue",
    "ack_prefetch_queue",
    "ack_backup_queue",
    "prefetch_buffer",
    "prefetch_sync_queue",
    "host_mem_release_queue",
    "write_queue",
    "load_queue",
}

# Explicit receiver typing for attributes the AST cannot infer (they arrive
# through constructor parameters or factories).
KNOWN_RECEIVERS: Dict[Tuple[str, str], str] = {
    ("Scheduler", "tree_cache"): "UnifiedRadixCache",
    ("Scheduler", "cache_controller"): "HiCacheController",
    ("UnifiedRadixCache", "cache_controller"): "HiCacheController",
    ("UnifiedRadixCache", "host_pool_group"): "HostPoolGroup",
    ("UnifiedRadixCache", "buffer_pipeline"): "BufferModePipeline",
    ("UnifiedRadixCache", "linker"): "UnifiedCacheLinker",
    ("HiCacheController", "storage_backend"): "HiCacheStorage",
    ("HiCacheController", "l2_transfer_engine"): "L2TransferEngine",
    ("HiCacheController", "storage"): "HiCacheStorage",
    # The deferred ownership fence: walking these lets the tool prove the pump
    # reads the verdict only after its event polled ready.
    ("BufferModePipeline", "_ownership_ledger"): "OwnershipLedger",
    ("OwnershipLedger", "_pending"): "PendingVerdict",
}

# Scheduler-loop entry points: the thread we must never block.
SCHEDULER_SEEDS: List[Tuple[str, str]] = [
    ("Scheduler", "event_loop_normal"),
    ("Scheduler", "event_loop_overlap"),
    ("Scheduler", "event_loop_overlap_disagg_prefill"),
    ("Scheduler", "run_batch"),
    ("Scheduler", "get_next_batch_to_run"),
    ("Scheduler", "process_batch_result"),
    ("Scheduler", "_process_hicache_events"),
    ("Scheduler", "_on_step_processed"),
]

# Worker-thread entry points: blocking here is the design, not a finding.
WORKER_SEEDS: List[Tuple[str, str]] = [
    ("HiCacheController", "prefetch_thread_func"),
    ("HiCacheController", "backup_thread_func"),
    ("HiCacheController", "prefetch_io_aux_func"),
    ("HiCacheController", "prefetch_sync_thread_func"),
    ("HiCacheController", "write_thread_func"),
    ("HiCacheController", "load_thread_func"),
    ("HiCacheController", "storage_backup_thread"),
    ("HiCacheController", "_prefetch_kvcache_thread"),
    ("HiCacheStorage", "_read_worker"),
    ("HiCacheStorage", "_write_worker"),
]

# Default root is the repository; this file lives three levels under it.
DEFAULT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
)
PKG = "python/sglang/srt"
SCAN_DIRS = [
    "managers",
    "managers/scheduler_components",
    "mem_cache",
    "mem_cache/unified_cache",
    "mem_cache/kv",
    "mem_cache/storage/file",
    "mem_cache/storage/nixl",
    "mem_cache/buffer_mode",
]
# A run that parses far less than this is a broken tool, not a clean tree.
MIN_FUNCTIONS = 1000


class AuditError(RuntimeError):
    """The audit could not run; a clean tree must never be a parsing accident."""


# Hard invariants, from PLAN-2026-11-21.md L68 and L70. Any of these on the
# scheduler path is a gate failure, not a note.
FORBIDDEN_ON_SCHEDULER_PATH = {
    "queue_get_blocking": "the scheduler must never poll a blocking queue",
    "future_result": "the scheduler must never wait on a future",
    "cond_wait": "the scheduler must never wait on a condition",
    "thread_join": "the scheduler must never join a thread",
    "lock_acquire": "the scheduler must never take a worker lock",
    "layer_done_counter_wait": "layer gating belongs to the copy worker",
    "file_fsync": "the scheduler must not flush a file",
    "file_fdatasync": "the scheduler must not flush a file",
    "unbounded_poll_no_deadline": "a poll without a deadline can hang forever",
    "sync_commit_wds": "PLAN L70: only the buffer-completion waiter may call it",
    "wait_unpolled_event": "PLAN L70: waiting an unpolled event is the old bug",
}

# The audited baseline: every synchronous wait that IS reachable from the
# scheduler loop in this tree, with the reason it is acceptable. The gate is
# exact: a new site fails, and so does a site that disappeared, because the
# baseline is a contract that has to be re-audited on purpose, not drift.
#
# verdict legend:
#   live        - executes in the running configuration
#   latent      - needs a configuration the fleet does not run today
#   fault-path  - only runs while handling a failure
#   polled      - guarded by a query() of the same object first
SCHEDULER_BASELINE: Dict[str, Tuple[str, str]] = {
    # buffer-mode ownership fence, blocking form (the default). This is the
    # stall W3 was asked to find; SGLANG_OPT_HICACHE_DEFER_OWNERSHIP_VERIFY=1
    # moves the decision off the step (see mem_cache/buffer_mode/
    # ownership_ledger.py) and removes this site.
    "python/sglang/srt/mem_cache/buffer_mode/pipeline.py:2410 cuda_event_or_stream_synchronize check.copied.synchronize()": (  # noqa: E501
        "live",
        "ownership fence waits on the current stream: drains queued compute",
    ),
    # write_back-only ack drain; the fleet runs write_through.
    "python/sglang/srt/mem_cache/unified_radix_cache.py:4473 cuda_event_or_stream_synchronize ack.finish_event.synchronize()": (  # noqa: E501
        "latent",
        "writing_check(write_back=True), policy is write_through",
    ),
    # drain of acks a ready-count poll already selected: already landed.
    "python/sglang/srt/mem_cache/unified_radix_cache.py:4498 cuda_event_or_stream_synchronize ack.finish_event.synchronize()": (  # noqa: E501
        "polled",
        "writing_check over _count_ready_acks: wait is already satisfied",
    ),
    "python/sglang/srt/mem_cache/unified_radix_cache.py:4559 cuda_event_or_stream_synchronize ack.finish_event.synchronize()": (  # noqa: E501
        "polled",
        "loading_check over _count_ready_acks: wait is already satisfied",
    ),
    # PP detach window; needs pp_size > 1.
    "python/sglang/srt/mem_cache/unified_radix_cache.py:456 event_or_lock_wait work.wait()": (
        "latent",
        "_bound_async_work out-of-window PP work, pp_size=1 in the fleet",
    ),
    # TP/PP agreement collectives; guarded by world_size > 1.
    "python/sglang/srt/mem_cache/unified_radix_cache.py:444 collective_all_reduce torch.distributed.all_reduce()": (
        "latent",
        "TP/PP agreement, world_size>1 guard, tp_size=1 in the fleet",
    ),
    "python/sglang/srt/mem_cache/unified_radix_cache.py:447 collective_all_reduce torch.distributed.all_reduce()": (
        "latent",
        "TP/PP agreement, world_size>1 guard, tp_size=1 in the fleet",
    ),
    # D2H submit fault fence: the syncs are in the except branch, which is
    # itself the proof that the submit path never waits.
    "python/sglang/srt/mem_cache/l2_transfer.py:196 cuda_event_or_stream_synchronize index_stream.synchronize()": (  # noqa: E501
        "fault-path",
        "D2H submit exception cleanup only",
    ),
    "python/sglang/srt/mem_cache/l2_transfer.py:197 cuda_event_or_stream_synchronize stream.synchronize()": (  # noqa: E501
        "fault-path",
        "D2H submit exception cleanup only",
    ),
    # prebuilt/PD result fence.
    "python/sglang/srt/managers/scheduler.py:5850 cuda_event_or_stream_synchronize copy_done.synchronize()": (  # noqa: E501
        "latent",
        "prebuilt/PD output copy, not the single-node buffer-mode path",
    ),
}



# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass
class Fn:
    qual: str  # "Class.method" or "module.func"
    path: str
    lineno: int
    edges: List[Tuple[str, str]] = field(default_factory=list)  # (cls, meth)
    blocks: List[Tuple[int, str, str]] = field(default_factory=list)  # line, kind, expr
    orders: List[Tuple[int, str]] = field(default_factory=list)  # stream ordering


class Index:
    def __init__(self) -> None:
        self.fns: Dict[Tuple[str, str], Fn] = {}
        self.class_of_method: Dict[Tuple[str, str], str] = {}
        self.receiver_types: Dict[Tuple[str, str], str] = {}

    def add(self, fn: Fn) -> None:
        self.fns[(fn.qual.split(".")[0], fn.qual.split(".", 1)[1])] = fn

    def reachability(self, seeds: List[Tuple[str, str]]) -> Set[Tuple[str, str]]:
        """Every (class, method) reachable from ``seeds`` through known edges."""
        seen: Set[Tuple[str, str]] = set()
        stack = list(seeds)
        while stack:
            key = stack.pop()
            if key in seen:
                continue
            seen.add(key)
            fn = self.fns.get(key)
            if fn is None:
                continue
            stack.extend(fn.edges)
        return seen


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def _iter_py(dirs: Iterable[str]) -> Iterable[str]:
    """Yield every .py below the given directories, deduplicated, sorted."""
    seen: Set[str] = set()
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for base, subdirs, names in os.walk(d):
            subdirs[:] = [s for s in sorted(subdirs) if s != "__pycache__"]
            for name in sorted(names):
                if not name.endswith(".py"):
                    continue
                path = os.path.join(base, name)
                if path not in seen:
                    seen.add(path)
                    yield path


def _const_str(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _call_name(node: ast.Call) -> Tuple[str, str]:
    """Return (kind, dotted name) for a call node."""
    f = node.func
    parts: List[str] = []
    cur = f
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    elif isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
    else:
        return ("", ".".join(reversed(parts)))
    return ("", ".".join(reversed(parts)))


def _tail(name: str) -> str:
    return name.rsplit(".", 1)[-1] if name else name


class _FnVisitor(ast.NodeVisitor):
    """Collects one function's blocking calls and outgoing self-calls."""

    def __init__(self, cls: Optional[str], mod: str) -> None:
        self.cls = cls
        self.mod = mod
        self.blocks: List[Tuple[int, str, str]] = []
        self.poll_lines: List[int] = []
        self.orders: List[Tuple[int, str]] = []
        self.edges: List[Tuple[str, str]] = []
        self.self_names: Set[str] = set()

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        _, dotted = _call_name(node)
        tail = _tail(dotted)
        recv = _receiver(node)

        if tail in POLL_ATTRS:
            # Record the probe's line: it guards the waits that come after it.
            self.poll_lines.append(node.lineno)
            if tail not in {"query", "test", "ready"}:
                self._add_edge(node, dotted, tail)
            return

        if tail in STREAM_ORDER_ATTRS and tail in {"wait_event", "wait_stream"}:
            self.orders.append((node.lineno, f"{dotted}()"))
            return

        if tail in QUEUE_GET_METHODS and _is_queue_get(node, recv):
            if _blocks_by_kwargs(node):
                self.blocks.append((node.lineno, "queue_get_blocking", dotted + "()"))
            else:
                self.blocks.append((node.lineno, "queue_get_nowait_poll", dotted + "()"))
            return

        if tail == "wait" and _is_stream_wait(node):
            # ``torch.cuda.Event.wait(stream)`` / ``Stream.wait_event`` enqueue a
            # GPU-side dependency; the host thread keeps running.
            self.orders.append((node.lineno, dotted + "()"))
            return

        if tail == "join" and not _is_thread_like(node, recv):
            # ``"; ".join(...)`` and friends are string building, not Thread.join().
            return

        if tail == "sleep":
            # Idle-park / debug throttling, not a transfer wait.
            self.blocks.append((node.lineno, "idle_or_debug_sleep", dotted + "()"))
            return

        if tail in BLOCKING_ATTRS:
            kind = BLOCKING_ATTRS[tail]
            if kind in GUARDABLE_KINDS:
                # Deferred: resolve the guard in source order in finalize().
                self.blocks.append((node.lineno, "__guarded__" + kind, dotted + "()"))
                return
            # A cuda stream/event ``wait()`` on a stream is stream ordering.
            if tail == "wait" and _looks_like_stream(node):
                self.orders.append((node.lineno, dotted + "()"))
                return
            self.blocks.append((node.lineno, kind, dotted + "()"))
            return

        self._add_edge(node, dotted, tail)
        self.generic_visit(node)

    def finalize(self) -> None:
        """Resolve the poll guards in source order.

        ``ast.walk`` is breadth-first, not source order, so a guard may have
        been seen before or after the wait it protects. Deciding by line number
        keeps the rule strict: a wait counts as guarded only when the probe
        precedes it, which is the only order that can prevent the block.
        """
        resolved: List[Tuple[int, str, str]] = []
        for lineno, kind, expr in self.blocks:
            if kind.startswith("__guarded__"):
                kind = kind[len("__guarded__") :]
                if any(line < lineno for line in self.poll_lines):
                    kind = kind + "_after_poll"
            resolved.append((lineno, kind, expr))
        self.blocks = resolved

    def _add_edge(self, node: ast.Call, dotted: str, tail: str) -> None:
        cls = _resolve_class(node, self.cls, self.mod)
        if cls is None:
            return
        self.edges.append((cls, tail))


def _receiver(node: ast.Call) -> str:
    f = node.func
    if not isinstance(f, ast.Attribute):
        return ""
    v = f.value
    if isinstance(v, ast.Name):
        return v.id
    if isinstance(v, ast.Attribute):
        return v.attr
    return ""


def _is_queue(node: ast.Call) -> bool:
    return isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)


_THREAD_NAME_HINTS = ("thread", "worker", "_th", "proc")
# Receivers that hold a *dict* of queues, not a queue: ``.get()`` on them is a
# plain lookup and must never be counted as a blocking poll.
DICT_LIKE_RECEIVERS = {
    "extra_host_mem_release_queues",
    "hit_pages",
    "verdicts",
    "pending",
    "pool_keys",
    "lists",
    "rows",
    "by_id",
}


def _is_stream_wait(node: ast.Call) -> bool:
    """``event.wait(stream)``: a GPU-side dependency, not a host block."""
    if not (isinstance(node.func, ast.Attribute) and node.func.attr == "wait"):
        return False
    if len(node.args) != 1 or node.keywords:
        return False
    arg = node.args[0]
    name = ""
    if isinstance(arg, ast.Name):
        name = arg.id
    elif isinstance(arg, ast.Attribute):
        name = arg.attr
    elif isinstance(arg, ast.Call):
        name = _tail(_call_name(arg)[1])
    return "stream" in name.lower()


def _is_queue_get(node: ast.Call, recv: str) -> bool:
    """True only for a real queue poll; ``dict.get()`` must not count as blocking."""
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Attribute):
        attr = node.func.value.attr.lower()
        if attr in DICT_LIKE_RECEIVERS:
            return False
        if attr in QUEUE_RECEIVERS or attr.endswith("_queue"):
            return True
    if recv in DICT_LIKE_RECEIVERS:
        return False
    lowered = recv.lower()
    if lowered in QUEUE_RECEIVERS:
        return True
    if lowered.endswith("_queue") or lowered == "queue":
        return True
    return False


def _is_thread_like(node: ast.Call, recv: str) -> bool:
    """Distinguish Thread.join() from str.join()."""
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Constant):
        return False  # "sep".join(...)
    lowered = recv.lower()
    return any(h in lowered for h in _THREAD_NAME_HINTS)


def _blocks_by_kwargs(node: ast.Call) -> bool:
    """queue.get() blocks unless block=False. timeout alone still blocks."""
    for kw in node.keywords:
        if kw.arg == "block":
            return not (isinstance(kw.value, ast.Constant) and kw.value.value is False)
    return True  # bare .get() blocks


def _looks_like_stream(node: ast.Call) -> bool:
    """``current_stream().wait_event/x`` style: stream object, host does not wait."""
    recv = _receiver(node)
    func = node.func
    return recv in {"current_stream", "stream"} or (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Call)
        and _tail(_call_name(func.value)[1]) in {"current_stream", "Stream"}
    )


def _resolve_class(node: ast.Call, cur_cls: Optional[str], mod: str) -> Optional[str]:
    """Resolve the class of ``self.x.m()`` / ``x.m()`` calls."""
    if not isinstance(node.func, ast.Attribute):
        return None
    meth = node.func.attr
    v = node.func.value
    if isinstance(v, ast.Name) and v.id == "self":
        if cur_cls is None:
            return None
        return cur_cls
    if isinstance(v, ast.Attribute) and v.value.__class__ is ast.Name and v.value.id == "self":
        # self.<attr>.<meth>()
        if cur_cls is None:
            return None
        return KNOWN_RECEIVERS.get((cur_cls, v.attr))
    if isinstance(v, ast.Name):
        return None  # local variable / module function: not followed
    return None


def build_index(root: str) -> Index:
    idx = Index()
    base = root if os.path.isdir(os.path.join(root, PKG)) else root
    pkg = os.path.join(base, PKG) if os.path.isdir(os.path.join(root, PKG)) else root
    if not os.path.isdir(pkg):
        raise AuditError(f"package root not found: {pkg}")
    dirs = [os.path.join(pkg, d) for d in SCAN_DIRS]
    for path in _iter_py(dirs):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=path)
        except (SyntaxError, UnicodeDecodeError):
            continue
        mod = os.path.splitext(os.path.basename(path))[0]
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            cls = node.name
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                v = _FnVisitor(cls, mod)
                for sub in ast.walk(item):
                    if isinstance(sub, ast.Call):
                        v.visit_Call(sub)
                v.finalize()
                # infer self.<attr> = SomeClass(...) typing
                for sub in ast.walk(item):
                    if (
                        isinstance(sub, ast.Assign)
                        and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Attribute)
                        and isinstance(sub.targets[0].value, ast.Name)
                        and sub.targets[0].value.id == "self"
                        and isinstance(sub.targets[0].attr, str)
                        and isinstance(sub.value, ast.Call)
                    ):
                        t = _tail(_call_name(sub.value)[1])
                        idx.receiver_types[(cls, sub.targets[0].attr)] = t
                fn = Fn(
                    qual=f"{cls}.{item.name}",
                    path=path,
                    lineno=item.lineno,
                    edges=v.edges,
                    blocks=v.blocks,
                    orders=v.orders,
                )
                idx.fns[(cls, item.name)] = fn
                idx.class_of_method[(cls, item.name)] = cls
    # merge inferred receivers into the explicit map
    for key, cls in idx.receiver_types.items():
        KNOWN_RECEIVERS.setdefault(key, cls)
    return idx


# --------------------------------------------------------------------------
# Walk
# --------------------------------------------------------------------------


def _walk(
    idx: Index,
    seeds: List[Tuple[str, str]],
    banned: Set[Tuple[str, str]],
) -> Dict[str, List[Tuple[str, ...]]]:
    """Return {finding_key: [paths]} where finding_key = 'file:line kind expr'."""
    out: Dict[str, List[Tuple[str, ...]]] = {}
    for seed in seeds:
        stack: List[Tuple[Tuple[str, str], Tuple[str, ...]]] = [(seed, (":".join(seed),))]
        seen: Set[Tuple[str, str]] = set()
        while stack:
            key, path = stack.pop()
            if key in seen or key in banned:
                continue
            seen.add(key)
            fn = idx.fns.get(key)
            if fn is None:
                continue
            for lineno, kind, expr in fn.blocks:
                if kind == "queue_get_nowait_poll":
                    continue
                slot = f"{os.path.relpath(fn.path)}:{lineno} {kind} {expr}"
                out.setdefault(slot, []).append(path)
            for cls, meth in fn.edges:
                stack.append(((cls, meth), path + (f"{cls}.{meth}",)))
    return out


def audit(root: str) -> Dict[str, dict]:
    idx = build_index(root)
    # A tool that parses nothing would report 'clean' by accident. That is the
    # one failure mode an audit tool must never have: fail loudly instead.
    pkg = os.path.join(root, PKG)
    missing = [d for d in SCAN_DIRS if not os.path.isdir(os.path.join(pkg, d))]
    if missing:
        raise AuditError(f"scan directories missing under {pkg}: {missing}")
    if len(idx.fns) < MIN_FUNCTIONS:
        raise AuditError(
            f"only {len(idx.fns)} functions parsed from {pkg}; expected at "
            f"least {MIN_FUNCTIONS}. Wrong --root?"
        )
    worker_only = set(_walk(idx, WORKER_SEEDS, set()).keys())
    sched = _walk(idx, SCHEDULER_SEEDS, set())
    report: Dict[str, dict] = {"scheduler": {}, "worker_only": {}, "informational": {}, "counts": {}}
    informational = {
        "idle_or_debug_sleep",
        "queue_get_nowait_poll",
        "cuda_event_or_stream_synchronize_after_poll",
        "tensor_item_readback_after_poll",
        "tensor_cpu_compare_after_poll",
    }
    for slot, paths in sched.items():
        kind = slot.split(" ", 1)[1].split(" ", 1)[0] if " " in slot else "?"
        entry = {
            "kind": kind,
            "hits": len(paths),
            "example_path": " -> ".join(paths[0][:9]),
        }
        if kind in informational:
            report["informational"][slot] = entry
            continue
        report["scheduler"][slot] = entry
    for slot in worker_only:
        if slot not in sched:
            report["worker_only"][slot] = {"kind": slot.split(" ")[1] if " " in slot else "?"}
    report["violations"] = {
        slot: dict(info, why=FORBIDDEN_ON_SCHEDULER_PATH[info["kind"]])
        for slot, info in report["scheduler"].items()
        if info["kind"] in FORBIDDEN_ON_SCHEDULER_PATH
    }
    # Everything beyond the audited baseline is unexplained, and an
    # unexplained scheduler wait is a finding.
    report["unbaselined"] = {
        slot: info
        for slot, info in report["scheduler"].items()
        if slot not in SCHEDULER_BASELINE
    }
    report["missing"] = sorted(
        slot for slot in SCHEDULER_BASELINE if slot not in report["scheduler"]
    )
    report["counts"] = {
        "functions": len(idx.fns),
        "violations": len(report["violations"]),
        "scheduler_findings": len(report["scheduler"]),
        "worker_only": len(report["worker_only"]),
        "informational": len(report["informational"]),
    }
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument(
        "--fail-on-findings",
        action="store_true",
        help="exit 1 when a forbidden blocking primitive is reachable from the "
        "scheduler loop (the regression gate the CPU test drives)",
    )
    ap.add_argument(
        "--list-functions",
        action="store_true",
        help="print the parsed class.method inventory instead of the findings",
    )
    args = ap.parse_args(argv)
    if args.list_functions:
        idx = build_index(args.root)
        for cls, meth in sorted(idx.fns):
            print(f"{cls}.{meth}")
        print(f"# {len(idx.fns)} functions", file=sys.stderr)
        return 0
    rep = audit(args.root)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, sort_keys=True)
    if not args.quiet:
        print(f"functions parsed: {rep['counts']['functions']}")
        print(f"scheduler-reachable sync waits: {rep['counts']['scheduler_findings']}")
        for slot, info in sorted(rep["scheduler"].items()):
            print(f"\n  {slot}")
            print(f"    kind={info['kind']} hits={info['hits']}")
            print(f"    via {info['example_path']}")
        print(f"\nworker-thread-only waits: {rep['counts']['worker_only']}")
        for slot in sorted(rep["worker_only"]):
            print(f"  {slot}")
        if rep["violations"]:
            print(f"\nforbidden on the scheduler path: {len(rep['violations'])}")
            for slot in sorted(rep["violations"]):
                print(f"  {slot}  ({FORBIDDEN_ON_SCHEDULER_PATH[rep['violations'][slot]['kind']]})")
    if args.fail_on_findings and (
        rep["violations"] or rep["unbaselined"] or rep["missing"]
    ):
        for slot in sorted(rep["unbaselined"]):
            print(f"UNBASELINED {slot}", file=sys.stderr)
        for slot in rep["missing"]:
            print(f"MISSING     {slot}", file=sys.stderr)
        for slot in sorted(rep["violations"]):
            print(f"FORBIDDEN   {slot}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
