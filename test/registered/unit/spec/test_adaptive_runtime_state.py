import json
import tempfile
import unittest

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
