# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""A06 R3 pin: the PD transfer paths fence pending Mamba commits before the
transfer index leaves the device. On decode the metadata index D2H completes
before the peer receives the address; on prefill the index D2H is blocking.
A producer event still in flight means the peer can read rows of a Mamba
slot whose commit has not landed (A04 pb_recovery_fence contract).

Both fences live in nested `_mamba_payload` closures of methods that need a
live KV manager, so the honest CPU proof execs the extracted closure sources
against recording stubs and asserts: with the raw `HBMTP_PB_TRIM5` gate on
(the module attr is patched), the fence runs after `state_ids` and strictly
before the index `.ids(...)`/`.cpu()` materialisation; with the gate off
(default) no event is touched and the payload is unchanged.
"""

import ast
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]
DECODE_SRC = REPO / "python/sglang/srt/disaggregation/decode.py"
PREFILL_SRC = REPO / "python/sglang/srt/disaggregation/prefill.py"


class _Recorder:
    def __init__(self, events):
        self.events = events

    def _row(self, key):
        rec = self

        class _Ids:
            def ids(self, arg):
                rec.events.append(("ids", arg))
                return self

            def cpu(self):
                rec.events.append(("cpu",))
                return self

            def numpy(self):
                rec.events.append(("numpy",))
                return "ROW"

        return _Ids()


def _closure_source(path: Path, class_name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == class_name)
    fn = next(
        n
        for n in ast.walk(cls)
        if isinstance(n, ast.FunctionDef) and n.name == "_mamba_payload"
    )
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    return textwrap.dedent("".join(lines[fn.lineno - 1 : fn.end_lineno]))


def _run_decode_closure(*, trim5, events):
    source = _closure_source(DECODE_SRC, "DecodePreallocQueue")
    outer = "def _outer(self, decode_req, non_blocking_metadata):\n" + textwrap.indent(
        source, "    "
    ) + "\n    return _mamba_payload()\n"
    pool = object.__new__(type("MambaPool", (), {}))
    req_to_token_pool = SimpleNamespace(
        state_sub_pool="SUB_POOL",
        req_index_to_mamba_index_mapping={7: "ROW_IDX_7"},
        mamba_pool=pool,
    )
    self_stub = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(
            state_ids=lambda sub: events.append(("state_ids", sub)) or _Recorder(events)._row(None)
        ),
        req_to_token_pool=req_to_token_pool,
    )
    decode_req = SimpleNamespace(req=SimpleNamespace(kv=SimpleNamespace(req_pool_idx=7)))
    ns = {
        "_PB_TRIM5": trim5,
        "wait_for_pending_commit": lambda pool_, *, host=False: events.append(("wait", pool_, host)),
    }
    exec(compile(outer, "<decode-mamba-payload>", "exec"), ns)
    payload = ns["_outer"](self_stub, decode_req, False)
    return payload, pool


def _run_prefill_closure(*, trim5, events):
    source = _closure_source(PREFILL_SRC, "SchedulerDisaggregationPrefillMixin")
    outer = "def _outer(self, req):\n" + textwrap.indent(source, "    ") + "\n    return _mamba_payload()\n"
    pool = object.__new__(type("MambaPool", (), {}))
    req_to_token_pool = SimpleNamespace(
        state_sub_pool="SUB_POOL",
        req_index_to_mamba_index_mapping={9: "ROW_IDX_9"},
        mamba_pool=pool,
    )
    self_stub = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(
            state_ids=lambda sub: events.append(("state_ids", sub)) or _Recorder(events)._row(None)
        ),
        req_to_token_pool=req_to_token_pool,
    )
    req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=9))
    ns = {
        "_PB_TRIM5": trim5,
        "wait_for_pending_commit": lambda pool_, *, host=False: events.append(("wait", pool_, host)),
    }
    exec(compile(outer, "<prefill-mamba-payload>", "exec"), ns)
    payload = ns["_outer"](self_stub, req)
    return payload, pool


class TestMambaTransferFence(unittest.TestCase):
    def test_decode_fences_before_the_index_d2h(self):
        events = []
        payload, pool = _run_decode_closure(trim5=True, events=events)
        self.assertEqual(payload, ["ROW"])
        kinds = [e[0] for e in events]
        self.assertEqual(kinds, ["state_ids", "wait", "ids", "cpu", "numpy"])
        wait = next(e for e in events if e[0] == "wait")
        self.assertIs(wait[1], pool, "the fence must take the request pool's mamba_pool")
        self.assertFalse(wait[2], "transfer stays stream-side (host=False)")

    def test_decode_is_inert_without_trim5(self):
        events = []
        payload, _ = _run_decode_closure(trim5=False, events=events)
        self.assertEqual(payload, ["ROW"])
        self.assertEqual([e[0] for e in events], ["state_ids", "ids", "cpu", "numpy"])

    def test_prefill_fences_before_the_blocking_d2h(self):
        events = []
        payload, pool = _run_prefill_closure(trim5=True, events=events)
        self.assertEqual(payload, ["ROW"])
        kinds = [e[0] for e in events]
        self.assertEqual(kinds, ["state_ids", "wait", "ids", "cpu", "numpy"])
        wait = next(e for e in events if e[0] == "wait")
        self.assertIs(wait[1], pool)
        self.assertFalse(wait[2])

    def test_prefill_is_inert_without_trim5(self):
        events = []
        payload, _ = _run_prefill_closure(trim5=False, events=events)
        self.assertEqual(payload, ["ROW"])
        self.assertEqual([e[0] for e in events], ["state_ids", "ids", "cpu", "numpy"])

    def test_producers_are_the_base_a04_fence(self):
        for text in (DECODE_SRC.read_text(), PREFILL_SRC.read_text()):
            self.assertIn(
                "from sglang.srt.mem_cache.pb_recovery_fence import _PB_TRIM5, wait_for_pending_commit",
                text,
            )
        from sglang.srt.mem_cache import pb_recovery_fence

        self.assertTrue(callable(pb_recovery_fence.wait_for_pending_commit))
        # Default-off gate, raw env namespace (never enters environ.py).
        self.assertFalse(pb_recovery_fence._PB_TRIM5)


if __name__ == "__main__":
    unittest.main()
