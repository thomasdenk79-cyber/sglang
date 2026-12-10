import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu")


def _make_state(steps: int) -> SpecRuntimeState:
    return SpecRuntimeState(
        speculative_num_steps=steps,
        speculative_num_draft_tokens=steps + 1,
        draft_attn_backend=None,
        cuda_graph_runner=None,
        target_attn_backend=None,
        target_graph_runner=None,
        draft_extend_attn_backend=None,
        cuda_graph_runner_for_draft_extend=None,
    )


class _FakeWorker:
    def __init__(self, initial_steps: int = 3):
        self.speculative_num_steps = initial_steps
        self.build_calls = []
        self.applied_steps = []

    def build_adaptive_runtime_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs: list[int] | None = None,
    ) -> SpecRuntimeState:
        self.build_calls.append(
            (speculative_num_steps, speculative_num_draft_tokens, cuda_graph_bs)
        )
        return _make_state(speculative_num_steps)

    def apply_runtime_state(self, state: SpecRuntimeState) -> None:
        self.speculative_num_steps = state.speculative_num_steps
        self.applied_steps.append(state.speculative_num_steps)


def _runtime_worker(old_steps=15):
    old_runner = SimpleNamespace(
        attn_backend="old_draft_runner", draft_attn_backend="old_draft_runner"
    )
    dw = SimpleNamespace(
        speculative_num_steps=old_steps,
        speculative_num_draft_tokens=old_steps + 1,
        draft_attn_backend="old_draft",
        draft_extend_attn_backend="old_extend",
        draft_runner=old_runner,
        cuda_graph_runner="old_graph",
        cuda_graph_runner_for_draft_extend="old_extend_graph",
        qsa_mtp_shared_sparse_indices=None,
        _topk1_parents_prealloc=object(),
        _topk1_score_indices_prealloc=object(),
        _chain_conf_buf=object(),
        _vt_conf_buf=object(),
        _rebuild_topk1_chain_buffers=lambda: None,
    )
    target_runner = SimpleNamespace(
        attn_backend="old_target", decode_cuda_graph_runner="old_target_graph"
    )
    return SimpleNamespace(
        speculative_num_steps=old_steps,
        speculative_num_draft_tokens=old_steps + 1,
        _draft_worker=dw,
        _target_worker=SimpleNamespace(model_runner=target_runner),
    )


class _FakePolicy:
    def __init__(self):
        self.candidate_steps = [1, 3]
        self.cuda_graph_bs = None
        self.feedback_step = None

    def set_cuda_graph_bs(self, cuda_graph_bs: list[int] | None) -> None:
        self.cuda_graph_bs = cuda_graph_bs

    def get_steps_for_batch(self, batch_size: int) -> int:
        return 1 if batch_size >= 8 else 3

    def on_verify_complete(
        self, num_correct_drafts_per_req: list[int], batch_size: int
    ) -> int | None:
        return self.feedback_step

    def cuda_graph_bs_for_step(self, step: int) -> list[int] | None:
        if self.cuda_graph_bs is None:
            return None
        return [batch_size for batch_size in self.cuda_graph_bs if batch_size <= step]


class TestAdaptiveController(unittest.TestCase):
    def test_batch_activation_is_idempotent(self):
        worker = _FakeWorker(initial_steps=3)
        controller = AdaptiveController(worker, _FakePolicy())
        controller.init_states()

        controller.activate_step_by_batch(batch_size=8)
        controller.activate_step_by_batch(batch_size=8)
        # The worker already runs the registered initial state (the worker
        # registers it at startup, and init_states only builds the other
        # candidates), so only the one real switch to 1 is applied and the
        # repeat activation is a no-op.
        self.assertEqual(worker.applied_steps, [1])

    def test_missing_state_fails_loud(self):
        worker = _FakeWorker(initial_steps=3)
        controller = AdaptiveController(worker, _FakePolicy())
        controller.init_states()
        del controller._states[1]

        with self.assertRaisesRegex(
            ValueError, "Missing adaptive runtime state for steps=1"
        ):
            controller.activate_step_by_batch(batch_size=8)


class TestAdaptiveCommitAfterActivation(unittest.TestCase):
    """B04: the policy commits a decided 3<->15 switch only after
    ``_activate`` applied the runtime state. Until then the worker keeps
    running the old width, the pending decision survives a failed
    activation, and only the slot routed by the activating batch commits."""

    _SINGLE_BUCKET = {
        "1": {
            "candidate_steps": [3, 15],
            "ema_alpha": 1.0,
            "warmup_batches": 0,
            "update_interval": 1,
            "switch_grace_batches": 2,
            "reset_ema_on_switch": True,
        }
    }
    _TWO_BUCKETS = {
        "1": {
            "candidate_steps": [3, 15],
            "ema_alpha": 1.0,
            "warmup_batches": 0,
            "update_interval": 1,
        },
        "8": {
            "candidate_steps": [3],
            "ema_alpha": 1.0,
            "warmup_batches": 0,
            "update_interval": 1,
        },
    }

    def _params(self, config, initial_steps):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(config, f)
            f.flush()
            return AdaptiveSpeculativeParams(
                initial_steps=initial_steps, cfg_path=f.name
            )

    def _decide_down(self, controller, batch_size):
        """Drive the EMA low enough to decide the 15 -> 3 switch."""
        for _ in range(10):
            controller.on_verify_complete([0, 0], batch_size=batch_size)
            if controller._pending_steps is not None:
                return
        self.fail("no switch decided")

    def test_failed_activation_keeps_policy_on_the_active_side(self):
        worker = _FakeWorker(initial_steps=15)
        policy = self._params(self._SINGLE_BUCKET, 15)
        controller = AdaptiveController(worker, policy)
        controller.init_states()
        worker.applied_steps.clear()
        slot = policy._slots[1]

        self._decide_down(controller, batch_size=1)
        self.assertEqual(slot.current_steps, 15)
        self.assertEqual(slot.desired_steps, 3)
        self.assertEqual(slot.ema_accept_len, 0.0)
        self.assertEqual(slot._grace_until, 0)
        self.assertEqual(controller._pending_steps, (1, 3))

        # A failed activation (missing state) raises before anything is
        # committed: the decision is still pending, the slot keeps the
        # active width, the grace clock and the EMA.
        saved = controller._states.pop(3)
        with self.assertRaisesRegex(
            ValueError, "Missing adaptive runtime state for steps=3"
        ):
            controller.activate_step_by_batch(batch_size=1)
        self.assertEqual(worker.speculative_num_steps, 15)
        self.assertEqual(worker.applied_steps, [])
        self.assertEqual(slot.current_steps, 15)
        self.assertEqual(slot.desired_steps, 3)
        self.assertEqual(slot._grace_until, 0)
        self.assertEqual(slot.ema_accept_len, 0.0)
        self.assertEqual(controller._pending_steps, (1, 3))

        # Delayed completion: the state is back, and the next boundary
        # activates the same pending decision and commits it.
        controller.register(saved, 3)
        controller.activate_step_by_batch(batch_size=1)
        self.assertEqual(worker.speculative_num_steps, 3)
        self.assertEqual(worker.applied_steps, [3])
        self.assertEqual(slot.current_steps, 3)
        self.assertEqual(slot.desired_steps, 3)
        self.assertEqual(slot.ema_accept_len, 2.0)  # reseeded at commit
        self.assertEqual(slot._grace_until, slot._batch_count + 2)
        self.assertIsNone(controller._pending_steps)

    def test_eagle_runtime_apply_rolls_back_exact_mutations(self):
        from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

        worker = _runtime_worker()
        old_buffers = tuple(
            getattr(worker._draft_worker, name)
            for name in (
                "_topk1_parents_prealloc",
                "_topk1_score_indices_prealloc",
                "_chain_conf_buf",
                "_vt_conf_buf",
            )
        )
        state = SimpleNamespace(
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            draft_attn_backend="new_draft",
            draft_extend_attn_backend="new_extend",
            cuda_graph_runner="new_graph",
            cuda_graph_runner_for_draft_extend="new_extend_graph",
            qsa_mtp_shared_sparse_indices=None,
            target_attn_backend="new_target",
            target_graph_runner="new_target_graph",
        )
        worker._draft_worker._rebuild_topk1_chain_buffers = lambda: (_ for _ in ()).throw(
            RuntimeError("rebuild failed")
        )
        with patch("sglang.srt.speculative.eagle_worker_v2.get_context") as context:
            with self.assertRaisesRegex(RuntimeError, "rebuild failed"):
                EAGLEWorkerV2.apply_runtime_state(worker, state)
        self.assertEqual(worker.speculative_num_steps, 15)
        self.assertEqual(worker._draft_worker.draft_attn_backend, "old_draft")
        self.assertEqual(worker._target_worker.model_runner.attn_backend, "old_target")
        restored = tuple(
            getattr(worker._draft_worker, name)
            for name in (
                "_topk1_parents_prealloc",
                "_topk1_score_indices_prealloc",
                "_chain_conf_buf",
                "_vt_conf_buf",
            )
        )
        self.assertEqual(restored, old_buffers)
        context.return_value.override.assert_called_once_with(
            "adaptive_spec.restore_rollback",
            speculative_num_steps=15,
            speculative_num_draft_tokens=16,
        )

    def test_eagle_qsa_partial_install_and_context_rollback_keep_original_error(self):
        from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

        class Backend:
            def __init__(self, shared):
                self._mtp_shared_sparse_indices = shared
                self.calls = []

            def set_mtp_shared_sparse_indices(self, state):
                self._mtp_shared_sparse_indices = state
                self.calls.append(state)

        worker = _runtime_worker()
        old_share, new_share = object(), object()
        old_backend, new_backend = Backend(old_share), Backend(old_share)
        worker._draft_worker.draft_attn_backend = old_backend
        worker._draft_worker.draft_extend_attn_backend = None
        state = SimpleNamespace(
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            draft_attn_backend=new_backend,
            draft_extend_attn_backend=None,
            cuda_graph_runner="new_graph",
            cuda_graph_runner_for_draft_extend="new_extend_graph",
            qsa_mtp_shared_sparse_indices=new_share,
            target_attn_backend="new_target",
            target_graph_runner="new_target_graph",
        )

        def partial_install(**kwargs):
            kwargs["draft_attn_backend"].set_mtp_shared_sparse_indices(new_share)
            raise RuntimeError("qsa install failed")

        worker._draft_worker._install_qsa_mtp_index_share = partial_install
        with patch("sglang.srt.speculative.eagle_worker_v2.get_context") as context:
            context.return_value.override.side_effect = RuntimeError("context failed")
            with self.assertRaisesRegex(RuntimeError, "qsa install failed") as caught:
                EAGLEWorkerV2.apply_runtime_state(worker, state)
        self.assertEqual(new_backend._mtp_shared_sparse_indices, old_share)
        self.assertEqual(old_backend._mtp_shared_sparse_indices, old_share)
        self.assertIn("context rollback failed", "\n".join(caught.exception.__notes__))

    def test_eagle_qsa_aggregate_children_are_rolled_back_once(self):
        from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2, EagleDraftWorker

        old_a, old_b, new_share = object(), object(), object()

        class Leaf:
            def __init__(self, old, fail_rollback=False):
                self._mtp_shared_sparse_indices = old
                self.calls = []
                self.fail_rollback = fail_rollback

            def set_mtp_shared_sparse_indices(self, state):
                self.calls.append(state)
                if self.fail_rollback and state is old_a:
                    raise RuntimeError("leaf rollback failed")
                self._mtp_shared_sparse_indices = state

        a = Leaf(old_a, fail_rollback=True)
        b = Leaf(old_b)

        class Aggregate:
            def __init__(self):
                # Duplicate owner tests that backup/set restore is idempotent.
                self.attn_backends = [a, b, a]

            def set_mtp_shared_sparse_indices(self, state):
                for backend in self.attn_backends:
                    backend.set_mtp_shared_sparse_indices(state)

        aggregate = Aggregate()
        worker = _runtime_worker()
        worker._draft_worker.draft_attn_backend = aggregate
        worker._draft_worker.draft_extend_attn_backend = aggregate
        worker._draft_worker._install_qsa_mtp_index_share = (
            EagleDraftWorker._install_qsa_mtp_index_share
        )
        state = SimpleNamespace(
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            draft_attn_backend=aggregate,
            draft_extend_attn_backend=aggregate,
            cuda_graph_runner="new_graph",
            cuda_graph_runner_for_draft_extend="new_extend_graph",
            qsa_mtp_shared_sparse_indices=new_share,
            target_attn_backend="new_target",
            target_graph_runner="new_target_graph",
        )
        worker._draft_worker._rebuild_topk1_chain_buffers = lambda: (_ for _ in ()).throw(
            RuntimeError("rebuild failed")
        )
        with patch("sglang.srt.speculative.eagle_worker_v2.get_context"):
            with self.assertRaisesRegex(RuntimeError, "rebuild failed") as caught:
                EAGLEWorkerV2.apply_runtime_state(worker, state)
        self.assertEqual(a._mtp_shared_sparse_indices, new_share)  # rollback setter failed
        self.assertEqual(b._mtp_shared_sparse_indices, old_b)
        notes = "\n".join(caught.exception.__notes__)
        self.assertIn("QSA rollback failed", notes)
        # New leaf state was installed twice through duplicate aggregate slots;
        # each resolved leaf has exactly one rollback attempt.
        self.assertEqual(sum(x is old_a for x in a.calls), 1)
        self.assertEqual(sum(x is old_b for x in b.calls), 1)

    def test_partial_apply_failure_does_not_commit_policy(self):
        worker = _FakeWorker(initial_steps=15)
        policy = self._params(self._SINGLE_BUCKET, 15)
        controller = AdaptiveController(worker, policy)
        controller.init_states()
        self._decide_down(controller, batch_size=1)
        original_apply = worker.apply_runtime_state

        def fail_after_mutation(state):
            worker.speculative_num_steps = state.speculative_num_steps
            raise RuntimeError("simulated partial apply")

        worker.apply_runtime_state = fail_after_mutation
        with self.assertRaisesRegex(RuntimeError, "partial apply"):
            controller.activate_step_by_batch(batch_size=1)
        self.assertEqual(policy._slots[1].current_steps, 15)
        self.assertEqual(controller._pending_steps, (1, 3))
        worker.speculative_num_steps = 15
        worker.apply_runtime_state = original_apply
        controller.activate_step_by_batch(batch_size=1)
        self.assertEqual(policy._slots[1].current_steps, 3)

    def test_confidence_cancel_replaces_stale_controller_pending(self):
        from sglang.srt.speculative import adaptive_confidence

        with patch.object(
            adaptive_confidence, "confidence_policy_enabled", return_value=True
        ):
            policy = self._params(self._SINGLE_BUCKET, 15)
        worker = _FakeWorker(initial_steps=15)
        controller = AdaptiveController(worker, policy)
        controller.init_states()
        slot = policy._slots[1]
        slot._desired_steps = 3
        controller._pending_steps = (1, 3)
        slot._pmn[15] = 1
        slot.best_steps = lambda: (15, 1.0)
        slot.update = lambda _: slot._recompute()

        controller.on_verify_complete([1], batch_size=1)
        self.assertEqual(controller._pending_steps, (1, 15))
        controller.activate_step_by_batch(batch_size=1)
        self.assertEqual(worker.speculative_num_steps, 15)
        self.assertIsNone(controller._pending_steps)

    def test_cross_bucket_pending_is_rejected_and_commit_is_slot_scoped(self):
        worker = _FakeWorker(initial_steps=15)
        policy = self._params(self._TWO_BUCKETS, 15)
        controller = AdaptiveController(worker, policy)
        controller.init_states()
        worker.applied_steps.clear()
        slot1 = policy._slots[1]
        slot8 = policy._slots[8]

        # Decide the 15 -> 3 switch in the bs=1 bucket.
        self._decide_down(controller, batch_size=1)
        self.assertEqual(controller._pending_steps, (1, 3))
        self.assertEqual(slot1.current_steps, 15)
        self.assertEqual(slot1.desired_steps, 3)

        # The decision is rejected for a batch that routes to the bs=8
        # bucket: the worker moves to the 3 the *other* slot itself wants
        # (its own desired), and only that slot commits. The deciding slot
        # stays uncommitted on the active width.
        controller.activate_step_by_batch(batch_size=8)
        self.assertEqual(worker.speculative_num_steps, 3)
        self.assertEqual(worker.applied_steps, [3])
        self.assertIsNone(controller._pending_steps)
        self.assertEqual(slot8.current_steps, 3)
        self.assertEqual(slot1.current_steps, 15)
        self.assertEqual(slot1.desired_steps, 3)

        # The decision was not lost: it is the desired step of its own
        # bucket, so the next batch of that bucket converges the worker
        # (already at 3) and commits it.
        controller.activate_step_by_batch(batch_size=1)
        self.assertEqual(worker.speculative_num_steps, 3)
        self.assertEqual(worker.applied_steps, [3])  # no redundant switch
        self.assertEqual(slot1.current_steps, 3)
        self.assertEqual(slot1.desired_steps, 3)


if __name__ == "__main__":
    unittest.main()
