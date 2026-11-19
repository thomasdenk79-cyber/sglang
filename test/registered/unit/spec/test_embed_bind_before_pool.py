"""The draft binds the target embed/lm_head once, before KV-pool sizing.

Port of jpezzulli/sglang-rtxpro6000#159 (upstream sgl-project/sglang#42472)
onto the rc3 line, adapted to our classes: our Qwen3.8 MTP draft is
``Qwen4ExpForCausalLMMTP`` and the hot-vocab selection is
``EagleDraftWorker._init_hot_head`` (static slice, or ``DynamicDraftVocab``
under ``SGLANG_SPEC_DYNAMIC_VOCAB_SLOTS``), not the fork's ``hot_vocab``.

The MTP draft class allocates its own embedding + lm_head shell; the rebinding
in ``set_embed_and_head`` (``del`` + empty_cache) is what makes that memory
reclaimable, and it has to run before ``init_target_memory_pool()`` measures
the free memory and sizes the KV pool. With ``--speculative-token-map`` the
bind additionally materializes a hot-vocab selection head, so a SECOND bind of
unchanged inputs is not a no-op: the new head is allocated while the first is
still referenced (peak = two selected heads, after the pools were sized). This
test exercises the real ``init_token_map``/``init_lm_head``, the real hot-head
selection and our MTP ``set_embed_and_head`` on small CPU tensors, and pins
the contract:

* construction binds exactly once, before any pool call exists;
* re-invoking the bind pair (the old ``alloc_memory_pool`` tail) does NOT
  allocate a replacement selected head nor re-read the map;
* without a map the draft head shares the target storage;
* a new token map, and a weight reload, reopen the gates.
"""

import contextlib
import inspect
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP
from sglang.srt.runtime_context import get_context, get_spec
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=12, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

VOCAB = 32
HIDDEN = 8
HOT_IDS = [2, 5, 9, 17, 31]
# The shell the draft builds for itself, deliberately a different width than
# the target's tables so "never bound" shows up as the shell, not as a
# same-shaped tensor.
SHELL_ROWS = 4
M_EAGLE = "sglang.srt.speculative.eagle_worker_v2."


@contextlib.contextmanager
def _noop_ctx(*args, **kwargs):
    yield


class _TargetModel(nn.Module):
    """Real tensors, no shard metadata: the hot selection stays on the pure
    torch TP1 local path, so the whole harness runs on CPU."""

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.lm_head = nn.Module()
        self.lm_head.weight = nn.Parameter(
            torch.arange(VOCAB * HIDDEN, dtype=torch.float32).reshape(VOCAB, HIDDEN),
            requires_grad=False,
        )

    def get_embed_and_head(self):
        return self.embed_tokens.weight, self.lm_head.weight


def _make_draft_shell(skip_vocab_weights=False):
    """The draft's own embed + lm_head shell, as our MTP class builds it.

    A full ``Qwen4ExpForCausalLMMTP.__init__`` needs a checkpoint config, so
    take a bare instance of the real class and attach just the attributes the
    setter reads. ``set_embed_and_head`` stays the genuine one -- its zero-arg
    ``super()`` requires an instance of that class, and the del + rebind +
    empty_cache semantics are the subject, not a mock.
    """
    shell = Qwen4ExpForCausalLMMTP.__new__(Qwen4ExpForCausalLMMTP)
    nn.Module.__init__(shell)
    shell.config = SimpleNamespace(tie_word_embeddings=False)
    shell.model = SimpleNamespace(embed_tokens=nn.Embedding(SHELL_ROWS, HIDDEN))
    shell.lm_head = SimpleNamespace(
        weight=nn.Parameter(torch.full((SHELL_ROWS, HIDDEN), 7.0), requires_grad=False)
    )
    shell.hot_token_id = None
    shell.skip_vocab_weights = skip_vocab_weights
    shell.vocab_weights_shared = False
    return shell


class _Harness:
    """Constructs a real EagleDraftWorker around CPU tensor models."""

    def __init__(self, token_map_path=None, draft_skip_vocab_weights=False):
        self.target_model = _TargetModel()
        self.draft_shell = _make_draft_shell(draft_skip_vocab_weights)
        draft_runner = SimpleNamespace(
            model=self.draft_shell,
            model_config=SimpleNamespace(context_len=8192, vocab_size=VOCAB),
            token_to_kv_pool=None,
        )

        class FakeTpModelWorker:
            def __init__(self, **kwargs):
                self.model_runner = draft_runner

        self.target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model=self.target_model,
                model_config=SimpleNamespace(
                    context_len=8192, model_path="dummy", revision=None
                ),
                load_config=None,
                spec_aux_config=SimpleNamespace(draft_model_config=None),
            ),
            random_seed=1,
            model_config=SimpleNamespace(vocab_size=VOCAB),
        )
        self._tmp = tempfile.TemporaryDirectory()
        self.map_path = token_map_path
        if self.map_path is not None:
            torch.save(torch.tensor(HOT_IDS, dtype=torch.int64), self.map_path)

        M = "sglang.srt.speculative.eagle_worker_v2."
        self._patches = [
            patch(M + "TpModelWorker", FakeTpModelWorker),
            patch(M + "draft_tp_context", _noop_ctx),
            patch(M + "draft_pp_context", _noop_ctx),
            patch(M + "speculative_moe_backend_context", _noop_ctx),
            patch(M + "speculative_moe_a2a_backend_context", _noop_ctx),
            patch(M + "draft_model_build_scope", _noop_ctx),
            patch(M + "get_pp_stage_load_group", lambda: None),
            patch(M + "model_draft_parallel_spec", lambda *a, **k: object()),
            patch(M + "resolve_draft_parallel_layout", lambda spec, **k: object()),
            patch(M + "get_plan_stream", lambda device: (None, _noop_ctx())),
            patch(M + "default_tree_mask_mode", lambda: None),
            patch.object(
                EagleDraftWorker, "_init_dsa_index_share_state", lambda self: None
            ),
            patch.object(
                EagleDraftWorker, "_rebuild_topk1_chain_buffers", lambda self: None
            ),
            # set_embed_and_head ends in the platform's cache flush; a CPU
            # runner has nothing to flush and it is not the subject.
            patch(
                "sglang.srt.models.qwen3_5_mtp.current_platform",
                SimpleNamespace(empty_cache=lambda: None, synchronize=lambda: None),
            ),
            patch("torch.cuda.empty_cache", lambda: None),
            patch("torch.cuda.synchronize", lambda: None),
        ]
        kw = dict(
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_use_rejection_sampling=False,
            speculative_adaptive=False,
        )
        if self.map_path is not None:
            kw["speculative_token_map"] = self.map_path
        self.override = get_context().override_server_args(**kw)

    def __enter__(self):
        for p in self._patches:
            p.start()
        self.override.install()
        self.worker = EagleDraftWorker(
            server_args=SimpleNamespace(),
            gpu_id=0,
            nccl_port=0,
            target_worker=self.target_worker,
        )
        return self

    def __exit__(self, *exc):
        self.override.restore()
        for p in self._patches:
            p.stop()
        self._tmp.cleanup()

    def bound_head(self):
        return self.worker.draft_runner.model.lm_head.weight

    def bound_embed(self):
        return self.worker.draft_runner.model.model.embed_tokens.weight

    def rebind_pair(self):
        """Exactly what alloc_memory_pool() used to run at its tail."""
        self.worker.init_token_map()
        self.worker.init_lm_head()

    def run_alloc_memory_pool(self):
        """The scheduler's pool hook, with the pool plumbing stubbed."""
        calls = []

        def fake_draft_alloc(**kwargs):
            calls.append(sorted(kwargs))

        self.worker.draft_worker.alloc_memory_pool = fake_draft_alloc
        with (
            patch(M_EAGLE + "check_draft_branch_tail_copy", return_value=None),
            patch(
                M_EAGLE + "get_schedule", return_value=SimpleNamespace(page_size=64)
            ),
        ):
            self.worker.alloc_memory_pool(
                memory_pool_config=object(),
                req_to_token_pool=object(),
                token_to_kv_pool_allocator=object(),
            )
        return calls


def _hot_head_spy():
    """Records every hot-vocab selection, by the data_ptr it produces.

    This is the allocation that must not repeat: the selection path builds a
    new head tensor while the draft still references the previous one.
    """
    calls = []
    real = EagleDraftWorker._init_hot_head

    def spy(self, head):
        out = real(self, head)
        calls.append(out.data_ptr())
        return out

    return calls, patch.object(EagleDraftWorker, "_init_hot_head", spy)


class TestEmbedBindOnceBeforePool(CustomTestCase):
    def test_construction_binds_with_map_and_rows_are_selected(self):
        with tempfile.TemporaryDirectory() as td:
            calls, spy_patch = _hot_head_spy()
            with spy_patch:
                with _Harness(os.path.join(td, "map.pt")) as h:
                    head = h.bound_head()
                    self.assertEqual(len(calls), 1, "construction binds exactly once")
                    # The input embedding is shared with the target, not copied.
                    self.assertEqual(
                        h.bound_embed().data_ptr(),
                        h.target_model.embed_tokens.weight.data_ptr(),
                    )
                    # The draft's own shell really went through our setter.
                    self.assertTrue(h.draft_shell.vocab_weights_shared)
                    # The head is the hot selection: exactly the mapped rows of
                    # the TARGET head, in map order.
                    self.assertEqual(tuple(head.shape), (len(HOT_IDS), HIDDEN))
                    tgt = h.target_model.lm_head.weight
                    for i, gid in enumerate(HOT_IDS):
                        torch.testing.assert_close(head[i], tgt[gid])

    def test_repeated_bind_allocates_no_replacement_head(self):
        with tempfile.TemporaryDirectory() as td:
            calls, spy_patch = _hot_head_spy()
            with spy_patch:
                with _Harness(os.path.join(td, "map.pt")) as h:
                    ptr_ctor = h.bound_head().data_ptr()
                    self.assertEqual(len(calls), 1, "construction binds exactly once")
                    h.rebind_pair()
                    h.rebind_pair()
                    self.assertEqual(len(calls), 1, "no replacement selected head")
                    self.assertEqual(h.bound_head().data_ptr(), ptr_ctor)

    def test_repeated_bind_does_not_reload_the_token_map(self):
        # A fresh load hands init_lm_head a new tensor, which would defeat the
        # bind guard and re-allocate the selection head.
        with tempfile.TemporaryDirectory() as td:
            with _Harness(os.path.join(td, "map.pt")) as h:
                loaded = h.worker.hot_token_id
                loads = []
                with patch(
                    M_EAGLE + "load_token_map",
                    side_effect=lambda path: (loads.append(path), loaded)[1],
                ):
                    h.rebind_pair()
                    h.rebind_pair()
                self.assertEqual(loads, [], "the map load is cached by identity")
                self.assertIs(h.worker.hot_token_id, loaded)

    def test_a_new_token_map_reloads_and_rebinds(self):
        with tempfile.TemporaryDirectory() as td:
            calls, spy_patch = _hot_head_spy()
            with spy_patch:
                first = os.path.join(td, "a.pt")
                second = os.path.join(td, "b.pt")
                torch.save(torch.tensor([1, 2, 3], dtype=torch.int64), first)
                torch.save(torch.tensor([4, 6, 7, 8], dtype=torch.int64), second)
                with _Harness(first) as h:
                    ptr_first = h.bound_head().data_ptr()
                    self.assertEqual(len(calls), 1)
                    with get_spec().override(speculative_token_map=second):
                        h.rebind_pair()
                    self.assertEqual(len(calls), 2, "a new map re-selects")
                    self.assertNotEqual(h.bound_head().data_ptr(), ptr_first)
                    self.assertEqual(tuple(h.bound_head().shape), (4, HIDDEN))

    def test_no_map_shares_target_storage_and_stays_quiet(self):
        with _Harness() as h:
            tgt = h.target_model.lm_head.weight.data_ptr()
            self.assertEqual(h.bound_head().data_ptr(), tgt)
            self.assertIsNone(h.worker.hot_token_id)
            h.rebind_pair()
            h.rebind_pair()
            self.assertEqual(h.bound_head().data_ptr(), tgt)

    def test_weight_reload_reopens_the_bind_gate(self):
        with tempfile.TemporaryDirectory() as td:
            calls, spy_patch = _hot_head_spy()
            with spy_patch:
                with _Harness(os.path.join(td, "map.pt")) as h:
                    ptr_ctor = h.bound_head().data_ptr()
                    # In-place target head update (weight-load semantics).
                    with torch.no_grad():
                        h.target_model.lm_head.weight.add_(1.0)
                    h.rebind_pair()
                    self.assertEqual(len(calls), 2, "an in-place reload rebinds")
                    new = h.bound_head()
                    self.assertNotEqual(new.data_ptr(), ptr_ctor)
                    tgt = h.target_model.lm_head.weight
                    for i, gid in enumerate(HOT_IDS):
                        torch.testing.assert_close(new[i], tgt[gid])

    def test_replaced_target_head_reopens_the_bind_gate(self):
        with tempfile.TemporaryDirectory() as td:
            calls, spy_patch = _hot_head_spy()
            with spy_patch:
                with _Harness(os.path.join(td, "map.pt")) as h:
                    ptr_ctor = h.bound_head().data_ptr()
                    # Replacement semantics: same shape, new storage.
                    h.target_model.lm_head.weight = nn.Parameter(
                        torch.zeros(VOCAB, HIDDEN, dtype=torch.float32),
                        requires_grad=False,
                    )
                    h.rebind_pair()
                    self.assertEqual(len(calls), 2, "a replaced head rebinds")
                    self.assertNotEqual(h.bound_head().data_ptr(), ptr_ctor)

    def test_alloc_memory_pool_does_not_rebind(self):
        src = inspect.getsource(EagleDraftWorker.alloc_memory_pool)
        self.assertNotIn("init_token_map", src)
        self.assertNotIn("init_lm_head", src)

    def test_alloc_memory_pool_does_not_re_select_the_head(self):
        # The behavioural half of the source pin above: running the scheduler's
        # pool hook after construction must not touch the bind at all.
        with tempfile.TemporaryDirectory() as td:
            calls, spy_patch = _hot_head_spy()
            with spy_patch:
                with _Harness(os.path.join(td, "map.pt")) as h:
                    ptr_ctor = h.bound_head().data_ptr()
                    allocs = h.run_alloc_memory_pool()
                    self.assertEqual(len(allocs), 1, "the draft pool hook still runs")
                    self.assertEqual(
                        allocs[0],
                        [
                            "memory_pool_config",
                            "req_to_token_pool",
                            "token_to_kv_pool_allocator",
                        ],
                        "the draft pools are still allocated through the hook",
                    )
                    self.assertEqual(len(calls), 1, "the pool hook does not re-bind")
                    self.assertEqual(h.bound_head().data_ptr(), ptr_ctor)

    def test_init_binds_before_the_pool_hook_runs(self):
        # Ordering pin: a later merge must not silently move the pair back to
        # the tail of alloc_memory_pool(), where the KV pool is already sized.
        init_src = inspect.getsource(EagleDraftWorker.__init__)
        self.assertIn("self.init_token_map()", init_src)
        self.assertIn("self.init_lm_head()", init_src)

    def test_placeholder_draft_still_refuses_a_partial_bind(self):
        # The Qwen4Exp branch our setter adds ahead of the shared rebind: a
        # draft built on placeholder vocab weights cannot survive a bind that
        # only brings half the pair.
        with tempfile.TemporaryDirectory() as td:
            with _Harness(os.path.join(td, "map.pt"), draft_skip_vocab_weights=True) as h:
                self.assertTrue(h.draft_shell.vocab_weights_shared)
                with self.assertRaises(ValueError):
                    h.worker.draft_runner.model.set_embed_and_head(None, None)


if __name__ == "__main__":
    import unittest

    unittest.main()
