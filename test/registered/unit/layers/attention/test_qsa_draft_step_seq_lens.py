"""#43: are the QSA draft-step sequence lengths derived once, or per draft step?

Ported idea: https://github.com/jpezzulli/sglang-rtxpro6000/pull/43 (CLOSED, never
merged -> handled as an idea, not as a patch; campaign item P0-002C). The order
asks whether the sequence lengths of several QSA draft steps are prepared once and
reused "statt sie pro Schritt unnötig neu zu berechnen", and to check C1/C2 in
particular.

What this tree (branch rc/qwen38-rc2) actually does:

* CUDA-graph draft path -- already reuses. ``QwenSparseMultiStepDraftBackend.
  init_forward_metadata_out_graph`` prepares the kernel arguments ONCE per batch
  size via ``prepare_draft_graph_metadata`` and caches them in
  ``_draft_graph_metadata_args[bs]`` (this tree: qwen_sparse_attn_backend.py:2537-2590),
  so it already has the property the idea asks for.
* Eager draft path -- recomputed per step before this change. ``init_forward_metadata``
  built one step ForwardBatch per step (``_make_step_forward_batch``) and each ran
  ``_metadata_from_forward_batch``, paying the host-bound max of the length tensor
  plus the ``req_to_token[rows, :max_length]`` gather once per step. Both depend only
  on the verify batch plus a constant step offset, so the fix prepares them once per
  verify (``_DraftStepPlan``). Line numbers of the per-step code, at the unpatched
  base commit a090492091: host max at 750 (host tensor) and 752 (device tensor),
  gather at 754; the branch itself is ``_metadata_from_forward_batch`` from 699.

``int(tensor.max())`` is a device->host synchronisation when the tensor is on the
GPU (the ``seq_lens_cpu is None`` branch, base 752) and a plain host reduction when
it is already on the host (base 750). The counter records the tensor rank, so the
two shapes are not conflated.

The graph path is deliberately NOT unit-tested: its preparation launches GPU
kernels, so a CPU test would have to mock the very function whose reuse is the
claim -- a call-count tautology (Kai, COMM 2026-11-22: "Mock-Objekt == Gegenstand
der Aussage"). Here the real ``_metadata_from_forward_batch`` runs end to end; only
the GPU-backed ``req_to_token`` pool is replaced by an instrumented stand-in with
width-independent ``[rows, :stop]`` semantics, so a wrong window is visible as
wrong *values*, and ``TestInstrument`` checks the instrument is not blind.

Runner: ``python -m pytest`` only (no ``__main__`` block, per the CI contract).
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
    QwenSparseMultiStepDraftBackend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

SPEC_STEPS = 4  # -> SPEC_STEPS - 1 per-step draft backends
N_STEPS = SPEC_STEPS - 1
TOPK = 1
COMPRESS_RATIO = 4
RING = 32
SEQ_LENS = [37, 11, 64]

_HOST_READS: list = []


class _Lengths(torch.Tensor):
    """Tensor subclass that counts host-bound reductions of a length tensor.

    On CPU ``max()`` costs nothing, so the class counts the read instead of
    blocking on a real D2H sync. Subclass identity through ``+ step + 1`` and
    ``.to(torch.int32)`` is torch's documented behaviour for leaf ``Tensor``
    subclasses -- no ``__torch_function__`` override -- which ``TestInstrument``
    checks instead of trusting.
    """

    def __new__(cls, values):
        return torch.as_tensor(values, dtype=torch.int32).as_subclass(cls)

    def max(self, *args, **kwargs):
        _HOST_READS.append(self.dim())
        return torch.Tensor.max(self, *args, **kwargs)


class _Pool:
    """Stand-in for ``req_to_token``: records every ``[rows, :stop]`` window gather.

    ``row`` and ``column`` are encoded into the value, so a slice of a wide gather
    is elementwise identical to a narrow gather. A fix that reused the wrong window
    therefore fails on *values*, not only on a call count.
    """

    def __init__(self) -> None:
        self.gathers: list[tuple[tuple[int, ...], int]] = []

    def __getitem__(self, key):
        rows, window = key
        stop = window.stop
        if stop is None:
            raise AssertionError(f"window gather without a bound: {window}")
        self.gathers.append((tuple(int(x) for x in rows.tolist()), int(stop)))
        cols = torch.arange(stop, dtype=torch.int32)
        return rows.to(torch.int32).unsqueeze(1) * 1000 + cols

    def reference(self, rows, stop):
        """The window the per-step derivation would have gathered, no counting."""
        cols = torch.arange(stop, dtype=torch.int32)
        return rows.to(torch.int32).unsqueeze(1) * 1000 + cols


def _make_backend(pool):
    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend.device = torch.device("cpu")
    backend.max_context_len = 4096
    backend.compress_ratio = COMPRESS_RATIO
    backend.qsa_profile = None
    backend._fused_kv_pool_eligible = False
    backend._kv_shard_pool = None
    backend._cp_kv_pending = None
    backend._mtp_shared_sparse_indices = None
    backend.topk = TOPK
    backend.token_to_kv_pool = SimpleNamespace(
        qsa_compress_ratio=COMPRESS_RATIO,
        qsa_compressed_page_size=COMPRESS_RATIO,
        qsa_ring_size=RING,
        qsa_block_topk=512,
    )
    # Production invariant: every step backend of one draft wrapper shares the
    # runner's req_to_token (init_forward_metadata_out_graph relies on it too).
    backend.req_to_token = pool
    backend.forward_metadata = None
    return backend


def _make_parent(seq_lens_cpu):
    """Verify batch as the draft wrapper receives it, with counting surfaces."""
    bs = len(SEQ_LENS)
    parent = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=bs,
        input_ids=torch.zeros(bs, dtype=torch.int64),
        positions=torch.zeros(bs, dtype=torch.int32),
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
        seq_lens=_Lengths(SEQ_LENS),
        seq_lens_cpu=_Lengths(SEQ_LENS) if seq_lens_cpu else None,
        seq_lens_sum=sum(SEQ_LENS),
        out_cache_loc=torch.zeros(bs * TOPK * SPEC_STEPS, dtype=torch.int64),
        spec_info=SimpleNamespace(draft_token=None),
    )
    # Not dataclass fields; the backend reads them through getattr(..., None).
    parent.token_to_batch_idx = None
    parent.row_req_pool_indices = None
    parent.num_padding = 0
    return parent


def _run_verify(seq_lens_cpu):
    """Drive the real eager draft wrapper over one verify batch."""
    pool = _Pool()
    backends = [_make_backend(pool) for _ in range(N_STEPS)]
    multi = QwenSparseMultiStepDraftBackend.__new__(QwenSparseMultiStepDraftBackend)
    multi.topk = TOPK
    multi.speculative_num_steps = SPEC_STEPS
    multi.attn_backends = backends
    multi._draft_graph_metadata_args = {}
    multi.model_runner = None
    parent = _make_parent(seq_lens_cpu)
    del _HOST_READS[:]
    multi.init_forward_metadata(parent)
    return pool, backends, parent


class TestInstrument(unittest.TestCase):
    """The counters must see the work; a blind counter would fake a green run."""

    def test_length_counter_survives_the_production_chain(self):
        """``+ step + 1`` then ``.to(int32)`` then ``max()`` is still counted."""
        step_two = (_Lengths(SEQ_LENS) + 2).to(torch.int32)
        del _HOST_READS[:]
        self.assertEqual(int(step_two.max()), max(SEQ_LENS) + 2)
        self.assertEqual(
            _HOST_READS,
            [1],
            "counter blind after the production chain: a green run would be noise",
        )

    def test_pool_counter_sees_rows_and_width_and_is_width_consistent(self):
        pool = _Pool()
        rows = torch.arange(3, dtype=torch.int64)
        table = pool[rows, :7]
        self.assertEqual(pool.gathers, [((0, 1, 2), 7)])
        self.assertEqual(table.shape, (3, 7))
        self.assertEqual(table.dtype, torch.int32)
        # A slice of the wide window must equal the narrow window: this is what
        # makes "gather once, slice per step" a legal reuse rather than a change.
        self.assertTrue(torch.equal(table[:, :5], pool.reference(rows, 5)))


class TestEagerDraftStepDerivation(unittest.TestCase):
    """Eager draft path: the verify-derived part must not scale with step count."""

    def test_every_step_gets_its_own_increasing_window(self):
        """Pin the contract a fix must keep: step i window = max_len + i + 1."""
        _, backends, _ = _run_verify(seq_lens_cpu=True)
        widths = [b.forward_metadata.token_slot_table.shape[1] for b in backends]
        self.assertEqual(
            widths,
            [max(SEQ_LENS) + step + 1 for step in range(N_STEPS)],
            f"per-step window drifted: {widths}",
        )

    def test_every_step_window_holds_the_right_slots(self):
        """Pin by value: step i window equals the window the per-step gather gave.

        Width alone could be satisfied by an off-by-one or a shifted row mapping;
        this compares the slot ids themselves.
        """
        pool, backends, parent = _run_verify(seq_lens_cpu=True)
        rows = parent.req_pool_indices
        for step, backend in enumerate(backends):
            expected = pool.reference(rows, max(SEQ_LENS) + step + 1)
            self.assertTrue(
                torch.equal(backend.forward_metadata.token_slot_table, expected),
                f"step {step} window content changed",
            )

    def test_every_step_keeps_its_own_sequence_lengths(self):
        """Pin: step i reports its own lengths, max_len + i + 1 per row."""
        _, backends, _ = _run_verify(seq_lens_cpu=True)
        for step, backend in enumerate(backends):
            lengths = backend.forward_metadata.sequence_lengths
            self.assertEqual(
                [int(x) for x in lengths.tolist()],
                [x + step + 1 for x in SEQ_LENS],
                f"step {step} sequence_lengths disagree with its window",
            )

    def test_every_step_maps_the_verify_rows(self):
        """The rows are the verify rows -- identical for every step."""
        _, backends, _ = _run_verify(seq_lens_cpu=True)
        rows = {
            tuple(int(x) for x in b.forward_metadata.row_req_pool_indices.tolist())
            for b in backends
        }
        self.assertEqual(rows, {tuple(range(len(SEQ_LENS)))})

    def test_req_to_token_window_gather_is_not_per_draft_step(self):
        """#43: the window depends only on the verify batch -> gather it once."""
        pool, _, _ = _run_verify(seq_lens_cpu=True)
        self.assertEqual(
            len(pool.gathers),
            1,
            f"{len(pool.gathers)} req_to_token gathers for {N_STEPS} draft steps: "
            f"{pool.gathers}",
        )

    def test_host_bound_length_max_is_not_per_draft_step_with_host_copy(self):
        """#43: with a host copy of seq_lens, one reduction per verify (line 750)."""
        _run_verify(seq_lens_cpu=True)
        self.assertEqual(
            len(_HOST_READS),
            1,
            f"{len(_HOST_READS)} host-bound max() reads for {N_STEPS} draft steps: "
            f"{_HOST_READS}",
        )

    def test_host_bound_length_max_is_not_per_draft_step_without_host_copy(self):
        """#43: without a host copy the per-step max() was a D2H sync (line 752).

        This is the case the order's "keine zusätzliche GPU->CPU-Synchronisation"
        guard is about: N_STEPS - 1 avoidable syncs per verify before the fix.
        """
        _run_verify(seq_lens_cpu=False)
        self.assertEqual(
            len(_HOST_READS),
            1,
            f"{len(_HOST_READS)} host-bound max() reads for {N_STEPS} draft steps: "
            f"{_HOST_READS}",
        )
        self.assertTrue(all(dim == 1 for dim in _HOST_READS), _HOST_READS)


class TestPlanContainment(unittest.TestCase):
    """The plan may only apply to the shape the wrapper itself creates."""

    def test_padded_capture_rows_keep_the_per_step_derivation(self):
        """num_padding rewrites tail lengths -> no shared host max, no plan."""
        pool = _Pool()
        backends = [_make_backend(pool) for _ in range(N_STEPS)]
        multi = QwenSparseMultiStepDraftBackend.__new__(QwenSparseMultiStepDraftBackend)
        multi.topk = TOPK
        multi.speculative_num_steps = SPEC_STEPS
        multi.attn_backends = backends
        multi._draft_graph_metadata_args = {}
        multi.model_runner = None
        parent = _make_parent(seq_lens_cpu=True)
        parent.num_padding = len(SEQ_LENS)
        self.assertIsNone(multi._draft_step_plan(parent))

    def test_idle_and_stepless_wrappers_build_no_plan(self):
        pool = _Pool()
        multi = QwenSparseMultiStepDraftBackend.__new__(QwenSparseMultiStepDraftBackend)
        multi.topk = TOPK
        multi.speculative_num_steps = SPEC_STEPS
        multi.attn_backends = [_make_backend(pool) for _ in range(N_STEPS)]
        multi._draft_graph_metadata_args = {}
        multi.model_runner = None

        idle = _make_parent(seq_lens_cpu=True)
        idle.forward_mode = ForwardMode.IDLE
        self.assertIsNone(multi._draft_step_plan(idle))

        zero_rows = _make_parent(seq_lens_cpu=True)
        zero_rows.seq_lens = torch.zeros(0, dtype=torch.int32)
        self.assertIsNone(multi._draft_step_plan(zero_rows))

        multi.attn_backends = []
        self.assertIsNone(multi._draft_step_plan(_make_parent(seq_lens_cpu=True)))

    def test_a_backend_on_another_pool_must_not_share_the_plan(self):
        """Guard against a future per-step pool split: no plan, per-step gather."""
        multi = QwenSparseMultiStepDraftBackend.__new__(QwenSparseMultiStepDraftBackend)
        multi.topk = TOPK
        multi.speculative_num_steps = SPEC_STEPS
        multi.attn_backends = [_make_backend(_Pool()) for _ in range(N_STEPS)]
        multi._draft_graph_metadata_args = {}
        multi.model_runner = None
        self.assertIsNone(multi._draft_step_plan(_make_parent(seq_lens_cpu=True)))

    def test_a_plan_for_another_row_count_is_not_consumed(self):
        """A stale/mismatched plan must fall through to the per-step gather."""
        pool = _Pool()
        backend = _make_backend(pool)
        stale = SimpleNamespace(
            pool=pool, batch_size=len(SEQ_LENS) + 1, max_length=64, wide_table=None
        )
        parent = _make_parent(seq_lens_cpu=True)
        parent.qsa_draft_step_plan = stale
        parent.qsa_draft_step_offset = 1
        parent.forward_mode = ForwardMode.DECODE
        metadata = backend._metadata_from_forward_batch(parent)
        self.assertEqual(len(pool.gathers), 1, "must fall back to its own gather")
        self.assertEqual(metadata.token_slot_table.shape[1], 64)
