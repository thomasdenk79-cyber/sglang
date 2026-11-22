"""Attribution of draft-acceptance feedback to the forward that produced it.

P0-002D (https://github.com/jpezzulli/sglang-rtxpro6000/pull/55, CLOSED, never
merged -> handled as an idea, not as a patch): under the overlap scheduler the
accept counts that reach ``AdaptiveStepSlot`` belong to the *previous* forward,
while the slot's ``current_steps`` already describes the *next* one.  Feedback
must therefore be booked against the producing forward's step count, never
against the live step.

Two failure modes are pinned here:

* a zero-step (nospec) forward produces no drafts, so its counts are all ``0``
  (bonus tokens only).  Counting them into a drafting EMA drags the controller
  towards nospec, which then reinforces itself.
* the last drafting forward's counts arrive after the slot already moved to
  nospec, where the live-step gate drops them; the step that was actually
  measured keeps no history.

CPU-only: no device, no CUDA graph, no engine.
"""

import json
import tempfile
import unittest
from pathlib import Path

from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams,
    AdaptiveStepSlot,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

# alpha=1.0 makes each observation land exactly, so the expectations below are
# arithmetic rather than "close to".  warmup_batches/update_interval are set
# per test: large warmup to isolate the EMA, zero warmup to drive switches.
_DECIDE_CFG = {
    "candidate_steps": [0, 1, 3, 7],
    "ema_alpha": 1.0,
    "warmup_batches": 0,
    "update_interval": 1,
}
_RECORD_ONLY_CFG = {
    "candidate_steps": [0, 1, 3, 7],
    "ema_alpha": 1.0,
    "warmup_batches": 100,
    "update_interval": 1,
}


class _SpySlot:
    """Records how ``AdaptiveSpeculativeParams`` forwards feedback."""

    def __init__(self):
        self.calls = []
        self.changed = False
        self.current_steps = 3

    def update(self, num_correct_drafts_per_req, producing_steps=None):
        self.calls.append((list(num_correct_drafts_per_req), producing_steps))
        return self.changed


class _FakeWorker:
    """Minimal ``AdaptiveSpecWorker``: only the live step matters here."""

    def __init__(self, initial_steps: int = 3):
        self.speculative_num_steps = initial_steps
        self.applied_steps = []

    def build_adaptive_runtime_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs: list[int] | None = None,
    ) -> SpecRuntimeState:
        return SpecRuntimeState(
            speculative_num_steps=speculative_num_steps,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
            draft_attn_backend=None,
            cuda_graph_runner=None,
            target_attn_backend=None,
            target_graph_runner=None,
            draft_extend_attn_backend=None,
            cuda_graph_runner_for_draft_extend=None,
        )

    def apply_runtime_state(self, state: SpecRuntimeState) -> None:
        self.speculative_num_steps = state.speculative_num_steps
        self.applied_steps.append(state.speculative_num_steps)


class _RecordingPolicy:
    def __init__(self):
        self.candidate_steps = [0, 1, 3, 7]
        self.calls = []
        self.feedback_step = None

    def set_cuda_graph_bs(self, cuda_graph_bs):
        pass

    def get_steps_for_batch(self, batch_size: int) -> int:
        return 1

    def on_verify_complete(
        self, num_correct_drafts_per_req, batch_size, producing_steps=None
    ):
        self.calls.append(
            (list(num_correct_drafts_per_req), batch_size, producing_steps)
        )
        return self.feedback_step

    def cuda_graph_bs_for_step(self, step: int):
        return None


class TestNospecFeedbackIsNotDraftAcceptance(unittest.TestCase):
    def test_nospec_counts_do_not_enter_the_drafting_ema(self):
        slot = AdaptiveStepSlot(initial_steps=3, cfg=_DECIDE_CFG)

        # A nospec round reports "zero accepted drafts" -- it drafted nothing.
        slot.update([0, 0, 0, 0], producing_steps=0)

        self.assertEqual(
            2.0,
            slot.ema_accept_len,
            "a nospec forward must not move the 3-step acceptance EMA",
        )
        self.assertEqual(3, slot.current_steps)

    def test_nospec_rounds_still_count_towards_the_probe_out(self):
        # Regression guard: keeping nospec counts out of the EMA must not stop
        # the slot from counting rounds, or a slot parked at steps=0 can never
        # probe its way back to drafting.
        cfg = {
            "candidate_steps": [0, 1, 3],
            "ema_alpha": 1.0,
            "warmup_batches": 1,
            "update_interval": 1,
        }
        slot = AdaptiveStepSlot(initial_steps=0, cfg=cfg)

        self.assertFalse(slot.update([0, 0], producing_steps=0))
        self.assertTrue(slot.update([0, 0], producing_steps=0))
        self.assertEqual(1, slot.current_steps)


class TestProducingForwardKeepsItsOwnHistory(unittest.TestCase):
    def test_drafting_feedback_survives_the_slot_moving_to_nospec(self):
        # Overlap skew: the drafting forward is still in flight while the slot
        # has already been retargeted to nospec.  The counts must be booked for
        # the step that drafted them, and the nospec interval must not lose the
        # only real measurement of that step.
        cfg = {**_RECORD_ONLY_CFG, "candidate_steps": [0, 3, 7]}
        slot = AdaptiveStepSlot(initial_steps=0, cfg=cfg)
        neutral = slot.ema_accept_len  # initial_steps - 1, i.e. the nospec start

        slot.update([3, 3, 3, 3], producing_steps=3)

        # ... recorded against the producing forward ...
        self.assertEqual(
            3.0,
            slot.ema_for_step(3),
            "the drafting forward's acceptance must be recorded, not dropped",
        )
        # ... without touching what the nospec slot believes about itself.
        self.assertEqual(neutral, slot.ema_accept_len)
        self.assertEqual(0, slot.current_steps)

        # The nospec interval now probes back out.  It has to judge step 3 by
        # the measurement step 3 produced, not by the zeros a nospec round can
        # only ever report and not by a guessed neutral value.
        self.assertTrue(slot._recompute_params())
        self.assertEqual(3, slot.current_steps)
        self.assertEqual(3.0, slot.ema_accept_len)

    def test_a_foreign_sample_does_not_move_the_live_decision(self):
        # alpha < 1 makes contamination observable: a sample booked against the
        # wrong step would drag the live EMA towards the other step's value.
        cfg = {
            "candidate_steps": [0, 1, 3, 7],
            "ema_alpha": 0.5,
            "warmup_batches": 0,
            "update_interval": 1,
        }
        slot = AdaptiveStepSlot(initial_steps=7, cfg=cfg)

        # Perfect acceptance at 7 steps: the 7-step series is what it is.
        # (alpha 0.5 blends the neutral 6.0 start once -> 6.5.)
        self.assertFalse(slot.update([7, 7, 7, 7], producing_steps=7))
        self.assertEqual(7, slot.current_steps)
        self.assertEqual(6.5, slot.ema_accept_len)
        self.assertEqual(6.5, slot.ema_for_step(7))

        # Feedback from the *previous* 1-step forward arrives while the live
        # step is already 7.  It belongs to step 1's history only.
        self.assertFalse(slot.update([0], producing_steps=1))

        self.assertEqual(
            6.5,
            slot.ema_accept_len,
            "a step-1 sample must not pull the live step-7 EMA towards nospec",
        )
        self.assertEqual(7, slot.current_steps)
        # Step 1 starts from its own neutral point (1 - 1 = 0), not from the
        # step-7 EMA it happens to arrive next to.
        self.assertEqual(0.0, slot.ema_for_step(1))
        self.assertEqual(6.5, slot.ema_for_step(7))

    def test_unattributed_feedback_keeps_the_legacy_behaviour(self):
        # Callers that cannot say who produced the counts (no producing_steps)
        # must behave exactly as before: the live step owns the observation.
        slot = AdaptiveStepSlot(initial_steps=3, cfg=_RECORD_ONLY_CFG)
        slot.update([1, 1, 1, 1])

        self.assertEqual(1.0, slot.ema_accept_len)

    def test_the_contamination_the_fix_prevents_is_measurable(self):
        """Counterfactual: the same sample without attribution moves the decision.

        Same slot, same sample, one difference -- whether the producing forward is
        named. This is the size of the defect in the tuned loop's own units, and it
        is what "the fix is observable" means here: 6.5 stays 6.5 instead of
        collapsing to 3.25 (alpha 0.5 pulls half way to the foreign 0.0), which is
        0.75 of the 0.5..1.5 band that separates "keep drafting" from "probe down".
        """
        cfg = {
            "candidate_steps": [0, 1, 3, 7],
            "ema_alpha": 0.5,
            "warmup_batches": 0,
            "update_interval": 1,
        }
        attributed = AdaptiveStepSlot(initial_steps=7, cfg=cfg)
        attributed.update([7, 7, 7, 7], producing_steps=7)
        attributed.update([0], producing_steps=1)

        unattributed = AdaptiveStepSlot(initial_steps=7, cfg=cfg)
        unattributed.update([7, 7, 7, 7], producing_steps=7)
        unattributed.update([0])  # the old behaviour: blame whoever is live now

        self.assertEqual(6.5, attributed.ema_accept_len)
        self.assertEqual(3.25, unattributed.ema_accept_len)

    def test_a_zero_step_round_leaves_no_history_entry(self):
        """A nospec forward measures nothing, so it must not seed step 0's history.

        If it did, the probe out of nospec could judge step 0 -- which has no
        drafts to accept -- by a fabricated number.
        """
        cfg = {
            "candidate_steps": [0, 3, 7],
            "ema_alpha": 1.0,
            "warmup_batches": 0,
            "update_interval": 1,
        }
        slot = AdaptiveStepSlot(initial_steps=0, cfg=cfg)
        for _ in range(3):
            slot.update([0, 0, 0], producing_steps=0)

        self.assertIsNone(slot.ema_for_step(0))
        self.assertNotIn(0, slot._ema_by_producing_step)
        # Still counting rounds, so the slot can and does probe back out.
        self.assertGreater(slot.current_steps, 0)


class TestOverlapSkewThroughTheParams(unittest.TestCase):
    """The same skew through the object production calls, BS routing included.

    ``--speculative-adaptive-config`` is a JSON file keyed by batch size; the
    slot here is the one ``AdaptiveSpeculativeParams`` really builds.
    """

    @staticmethod
    def _params(initial_steps: int, **entry) -> AdaptiveSpeculativeParams:
        cfg = {"1": {"candidate_steps": [0, 3, 7], **entry}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adaptive.json"
            # The file is parsed inside the constructor, so it can go away after.
            path.write_text(json.dumps(cfg), encoding="utf-8")
            return AdaptiveSpeculativeParams(initial_steps=initial_steps, cfg_path=path)

    def test_in_flight_drafting_round_is_measured_not_guessed(self):
        params = self._params(
            initial_steps=0, ema_alpha=1.0, warmup_batches=0, update_interval=1
        )
        slot = params._slots[1]
        self.assertEqual(0, slot.current_steps)

        # The slot dropped to nospec (the batch grew); the drafting round it is
        # still waiting for reports full acceptance at 3 steps.
        switched = params.on_verify_complete(
            [3, 3, 3, 3], batch_size=1, producing_steps=3
        )

        self.assertEqual(3, switched)
        self.assertEqual(3, params.get_steps_for_batch(1))
        # Before attribution this was a guess: the nospec EMA was still negative,
        # so the probe started from the neutral 3 - 1 = 2.0 and judged step 3 by a
        # number no forward had ever produced.
        self.assertEqual(3.0, slot.ema_accept_len)
        self.assertEqual(3.0, slot.ema_for_step(3))

    def test_nospec_rounds_do_not_pull_a_drafting_slot_down(self):
        params = self._params(
            initial_steps=3, ema_alpha=1.0, warmup_batches=0, update_interval=1
        )
        slot = params._slots[1]

        # A nospec round can only ever report zeros -- it drafted nothing.  It
        # must not read as "step 3 accepts nothing" for the drafting EMA.
        self.assertFalse(
            params.on_verify_complete([0, 0, 0], batch_size=1, producing_steps=0)
        )

        self.assertEqual(2.0, slot.ema_accept_len)
        self.assertEqual(3, slot.current_steps)
        self.assertIsNone(slot.ema_for_step(0))


class TestFeedbackPlumbing(unittest.TestCase):
    def test_params_forward_the_producing_step_to_the_slot(self):
        params = AdaptiveSpeculativeParams(initial_steps=3)
        spy = _SpySlot()
        params._slots[1] = spy

        params.on_verify_complete([2, 2], batch_size=1, producing_steps=3)

        self.assertEqual([([2, 2], 3)], spy.calls)

    def test_controller_forwards_the_producing_step_to_the_policy(self):
        worker = _FakeWorker(initial_steps=3)
        policy = _RecordingPolicy()
        controller = AdaptiveController(worker, policy)
        controller.register(_state(3), steps=3)

        controller.on_verify_complete([1, 2], batch_size=2, producing_steps=3)

        self.assertEqual([([1, 2], 2, 3)], policy.calls)

    def test_controller_keeps_policies_without_attribution_working(self):
        # Third-party policies written against the pre-attribution signature
        # must not break when no producing step is known.
        class _LegacyPolicy(_RecordingPolicy):
            def on_verify_complete(self, num_correct_drafts_per_req, batch_size):
                self.calls.append((list(num_correct_drafts_per_req), batch_size, None))
                return None

        worker = _FakeWorker(initial_steps=3)
        policy = _LegacyPolicy()
        controller = AdaptiveController(worker, policy)
        controller.register(_state(3), steps=3)

        controller.on_verify_complete([1, 2], batch_size=2)

        self.assertEqual([([1, 2], 2, None)], policy.calls)

    def test_controller_switches_on_the_producing_step_feedback(self):
        worker = _FakeWorker(initial_steps=3)
        policy = _RecordingPolicy()
        policy.feedback_step = 1
        controller = AdaptiveController(worker, policy)
        controller.register(_state(1), steps=1)
        controller.register(_state(3), steps=3)

        controller.on_verify_complete([0, 0], batch_size=2, producing_steps=3)

        self.assertEqual([1], worker.applied_steps)
        self.assertEqual(1, worker.speculative_num_steps)


def _state(steps: int) -> SpecRuntimeState:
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


if __name__ == "__main__":
    unittest.main()
