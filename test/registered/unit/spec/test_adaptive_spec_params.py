import json
import tempfile
import unittest

from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams,
    AdaptiveStepSlot,
    resolve_candidate_steps_from_config,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")


class TestAdaptiveStepSlot(CustomTestCase):
    def _make_params_from_config(self, initial_steps: int, config: dict):
        return AdaptiveStepSlot(initial_steps=initial_steps, cfg=config)

    def _activate_desired(self, params: AdaptiveStepSlot) -> None:
        """Controller stand-in: the switch commits only once its runtime
        state is live."""
        params.note_runtime_state_activated(params.desired_steps)

    def test_repeated_activation_does_not_extend_grace_or_reseed_ema(self):
        params = self._make_params_from_config(
            15,
            {
                "candidate_steps": [3, 15],
                "reset_ema_on_switch": True,
                "switch_grace_batches": 2,
            },
        )
        params._apply_target_steps(15, 3)
        params.note_runtime_state_activated(3)
        grace = params._grace_until
        ema = params.ema_accept_len
        params._batch_count += 1
        params.note_runtime_state_activated(3)
        self.assertEqual(params._grace_until, grace)
        self.assertEqual(params.ema_accept_len, ema)

    def test_new_decision_to_active_width_cancels_pending_switch(self):
        params = self._make_params_from_config(15, {"candidate_steps": [3, 15]})
        self.assertTrue(params._apply_target_steps(15, 3))
        self.assertTrue(params._apply_target_steps(15, 15))
        self.assertEqual(params.desired_steps, 15)
        params.note_runtime_state_activated(3)
        self.assertEqual(params.current_steps, 15)

    def test_initial_steps_snaps_to_middle_when_missing(self):
        params = self._make_params_from_config(2, {"candidate_steps": [1, 3, 7]})

        self.assertEqual(params.candidate_steps, [1, 3, 7])
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

    def test_update_respects_warmup_and_interval(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 1,
                "update_interval": 2,
            },
        )

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([0, 0]))
        # The decision is only a desire: the worker keeps running the old
        # width until the controller commits it after activation.
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 1)
        self._activate_desired(params)
        self.assertEqual(params.current_steps, 1)

    def test_empty_batches_do_not_consume_warmup_or_shift_steps(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 1,
                "update_interval": 1,
            },
        )

        self.assertFalse(params.update([]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 1)

    def test_update_scales_up_across_candidates(self):
        params = self._make_params_from_config(
            1,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
            },
        )

        self.assertTrue(params.update([1, 1]))
        self.assertEqual(params.current_steps, 1)
        self.assertEqual(params.desired_steps, 3)
        self._activate_desired(params)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 7)

    def test_update_can_scale_down_across_candidates_in_one_recompute(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
            },
        )

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 7)
        self.assertEqual(params.desired_steps, 1)

    def test_exact_rise_threshold_does_not_upshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
            },
        )

        self.assertFalse(params.update([2, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.5)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 7)

    def test_exact_drop_threshold_does_downshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": 0.0,
                "up_hysteresis": 0.5,
            },
        )

        self.assertTrue(params.update([0, 1]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 1)
        self.assertEqual(params.ema_accept_len, 0.5)

    def test_hysteresis_can_prevent_premature_upshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                # Thresholds must stay inside the reachable range: at
                # steps=3 a verify accepts at most 3 drafts, so anything
                # above that is not an observable reading (update() drops
                # such samples as stale leftovers from a previous step count).
                "up_hysteresis": 0.25,
            },
        )

        self.assertFalse(params.update([2, 2]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 7)

    def test_down_hysteresis_can_prevent_premature_downshift(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": -0.75,
            },
        )

        self.assertFalse(params.update([2, 2]))
        self.assertEqual(params.current_steps, 7)

        self.assertTrue(params.update([1, 1]))
        self.assertEqual(params.current_steps, 7)
        self.assertEqual(params.desired_steps, 3)

    def test_multi_batch_sequence_can_ramp_up_then_back_down(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 0.5,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
                "down_hysteresis": 0.0,
            },
        )

        # steps=3 caps an observable reading at 3 accepted drafts, so the
        # ramp up needs two full-chain batches (ema 2.0 -> 2.5 -> 2.75) to
        # clear the 2.5 step-up threshold.
        self.assertFalse(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.5)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 7)
        self.assertEqual(params.ema_accept_len, 2.75)
        self._activate_desired(params)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 7)
        self.assertEqual(params.desired_steps, 3)
        self.assertEqual(params.ema_accept_len, 1.375)
        self._activate_desired(params)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 0.6875)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 1)
        self.assertEqual(params.ema_accept_len, 0.34375)

    def test_zero_step_mixed_slot_drops_probes_and_rechecks(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [0, 3],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": 0.0,
            },
        )

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 0)
        self.assertEqual(params.ema_accept_len, 0.0)
        self._activate_desired(params)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 0)
        self.assertEqual(params.desired_steps, 3)
        self.assertEqual(params.ema_accept_len, 0.0)
        self._activate_desired(params)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 0)
        self.assertEqual(params.ema_accept_len, 0.0)

    def test_ceiling_coeff_caps_steps(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "ceiling_coeff": 1.0,
            },
        )
        # Force low ema to trigger ceiling
        params.ema_accept_len = 1.0
        self.assertTrue(params.update([1, 1]))
        # ceiling = ceil(1.0 * 1.0) = 1, target capped to 1
        self.assertEqual(params.current_steps, 7)
        self.assertEqual(params.desired_steps, 1)

    def test_three_fifteen_drops_stale_samples_and_graces_switch(self):
        """Deferred commit: the decision only sets desired_steps; the EMA
        reseed and the grace window are armed at commit, and the stale-sample
        filter keeps tracking the width that actually ran."""
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [3, 15],
                "ema_alpha": 0.5,
                "warmup_batches": 0,
                "update_interval": 1,
                "switch_grace_batches": 2,
                "reset_ema_on_switch": True,
            },
        )
        params.update([15])
        self.assertEqual(params.ema_accept_len, 2.0)
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params._grace_until, 0)

        # The decision is a desire only: nothing is committed, no reseed,
        # no grace arming.
        self.assertTrue(params._apply_target_steps(3, 15))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.desired_steps, 15)
        self.assertEqual(params.ema_accept_len, 2.0)
        self.assertEqual(params._grace_until, 0)

        # The commit arms the reseed and the grace window...
        self._activate_desired(params)
        self.assertEqual(params.ema_accept_len, 14.0)
        self.assertGreater(params._grace_until, params._batch_count)
        self.assertFalse(params.update([2]))
        self.assertFalse(params.update([0]))
        self.assertEqual(params.current_steps, 15)

        # ...and the next decision is a desire again until committed.
        self.assertTrue(params.update([0]))
        self.assertEqual(params.current_steps, 15)
        self.assertEqual(params.desired_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)
        self._activate_desired(params)
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

    def test_stale_sample_filter_tracks_the_active_width_until_commit(self):
        """While a decision is pending, the worker still runs the old width:
        samples that only that width can produce must keep updating the EMA;
        the filter may only use the decided width after the commit."""
        params = self._make_params_from_config(
            15,
            {
                "candidate_steps": [3, 15],
                "ema_alpha": 0.5,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": -0.25,
            },
        )
        # A pending decision to 3 (e.g. the controller's on_verify_complete
        # decided it one batch before the next activation boundary).
        params.desired_steps = 3
        self.assertEqual(params.current_steps, 15)

        # A 10-accept verify cannot come from a 3-step chain but is a normal
        # reading for the live 15-step chain: the filter uses the ACTIVE
        # width, so the sample is kept and the EMA moves toward it.
        self.assertTrue(params.update([10]))
        self.assertEqual(params.desired_steps, 15)  # active-width decision cancels 3
        self.assertEqual(params.ema_accept_len, 12.0)

        # Reinstate a separate pending down-switch decision, then commit it.
        params.desired_steps = 3

        # After the commit the live width is 3: the same 10-accept reading
        # is now a stale leftover from the outgoing width and must be dropped
        # (the EMA stays at 12.0; only the rise decision from the surviving
        # history fires).
        self._activate_desired(params)
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 12.0)
        self.assertTrue(params.update([10]))
        self.assertEqual(params.ema_accept_len, 12.0)
        self.assertEqual(params.desired_steps, 15)

    def test_commit_ignores_foreign_or_stale_steps(self):
        """A commit only applies to the pending decision: activations of
        other widths (a step-up remap, a foreign or already-consumed
        decision) must not move the slot."""
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [3, 15],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "switch_grace_batches": 2,
                "reset_ema_on_switch": True,
            },
        )
        params.desired_steps = 15
        params._batch_count = 4
        params.note_runtime_state_activated(3)
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)
        params.note_runtime_state_activated(7)
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params._grace_until, 0)
        params.note_runtime_state_activated(15)
        self.assertEqual(params.current_steps, 15)
        self.assertEqual(params.ema_accept_len, 14.0)
        self.assertEqual(params._grace_until, 6)


class TestAdaptiveSpeculativeParams(CustomTestCase):
    def test_config_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5], "up_hysteresis": 0.3},
                    "32": {"candidate_steps": [1, 2]},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=5, cfg_path=f.name)
        self.assertEqual(params._bs_list, [1, 32])
        # Slots are built straight from the config; the launch flag never pollutes
        # them. initial_steps just selects the smallest slot's starting step.
        self.assertEqual(params._slots[1].candidate_steps, [1, 5])
        self.assertEqual(params._slots[1].current_steps, 5)
        self.assertEqual(params._slots[1].up_hysteresis, 0.3)
        self.assertEqual(params._slots[32].candidate_steps, [1, 2])

    def test_launch_flag_not_injected_into_slots(self):
        # initial_steps lives only in a larger slot. It must NOT be merged into
        # any other slot's candidates: slots come straight from the config.
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5]},
                    "8": {"candidate_steps": [1, 3, 7]},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=7, cfg_path=f.name)
        self.assertEqual(params._slots[1].candidate_steps, [1, 5])
        self.assertEqual(params._slots[8].candidate_steps, [1, 3, 7])
        # The slot that does not own initial_steps starts at its own median.
        self.assertEqual(params._slots[1].current_steps, 5)
        self.assertEqual(params._slots[8].current_steps, 7)

    def test_invalid_config_raises(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"not_a_bs": "bad"}, f)
            f.flush()
            with self.assertRaises(ValueError):
                AdaptiveSpeculativeParams(initial_steps=3, cfg_path=f.name)

    def test_entry_hysteresis_overrides_global(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "up_hysteresis": 0.5,
                    "1": {"candidate_steps": [1, 3], "up_hysteresis": 0.1},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=3, cfg_path=f.name)
        self.assertEqual(params._slots[1].up_hysteresis, 0.1)


class TestBatchSizeRouting(CustomTestCase):
    """BS-aware routing: batch size selects the slot, CUDA-graph BS pads first."""

    def _params(self):
        # Slots: bs=1 -> [1,3,5,7], bs=8 -> [0,1,3], bs=32 -> [0,1].
        return AdaptiveSpeculativeParams(initial_steps=3)

    def test_routes_to_floor_slot_without_cuda_graph(self):
        params = self._params()
        # A batch maps to the largest slot BS <= batch (floor), capped at the top slot.
        self.assertEqual(params._route(1).candidate_steps, [1, 3, 5, 7])
        self.assertEqual(params._route(7).candidate_steps, [1, 3, 5, 7])
        self.assertEqual(params._route(8).candidate_steps, [0, 1, 3])
        self.assertEqual(params._route(31).candidate_steps, [0, 1, 3])
        self.assertEqual(params._route(32).candidate_steps, [0, 1])
        self.assertEqual(params._route(1000).candidate_steps, [0])

    def test_cuda_graph_bs_pads_batch_up_before_routing(self):
        params = self._params()
        params.set_cuda_graph_bs([4, 8, 16, 32])
        # bs=5 pads up to the captured graph BS 8 -> slot bs=8.
        self.assertEqual(params._route(5).candidate_steps, [0, 1, 3])
        # bs=17 pads up to 32 -> slot bs=32.
        self.assertEqual(params._route(17).candidate_steps, [0, 1])
        # A batch larger than every captured BS keeps its own value -> top slot.
        self.assertEqual(params._route(100).candidate_steps, [0])

    def test_cuda_graph_bs_for_step_prunes_unreachable_graphs(self):
        params = self._params()
        params.set_cuda_graph_bs([4, 8, 16, 32])
        # step=1 is reachable from every slot.
        self.assertEqual(params.cuda_graph_bs_for_step(1), [4, 8, 16, 32])
        # step=3 lives in the bs=1 and bs=8 slots: graphs 4,8,16 floor into them.
        self.assertEqual(params.cuda_graph_bs_for_step(3), [4, 8, 16])
        # step=5 lives only in the bs=1 slot: only graph BS 4 floors into it.
        self.assertEqual(params.cuda_graph_bs_for_step(5), [4])
        # step=7 lives only in the bs=1 slot: only graph BS 4 floors into it.
        self.assertEqual(params.cuda_graph_bs_for_step(7), [4])

    def test_cuda_graph_bs_for_step_returns_none_when_disabled(self):
        params = self._params()
        self.assertIsNone(params.cuda_graph_bs_for_step(7))
        params.set_cuda_graph_bs(None)
        self.assertIsNone(params.cuda_graph_bs_for_step(7))

    def test_observe_verify_feeds_the_routed_slot(self):
        params = self._params()
        # Drive the bs=1 slot up with perfect acceptance; the bs=32 slot is
        # untouched and stays at its single candidate step.
        for _ in range(40):
            params.on_verify_complete([7, 7, 7], batch_size=1)
        self.assertGreater(params.get_steps_for_batch(1), 1)
        self.assertEqual(params.get_steps_for_batch(32), 1)


class TestResolveCandidateSteps(CustomTestCase):
    def test_default_config(self):
        steps = resolve_candidate_steps_from_config()
        self.assertEqual(steps, [0, 1, 3, 5, 7])

    def test_config_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"1": {"candidate_steps": [2, 4]}}, f)
            f.flush()
            steps = resolve_candidate_steps_from_config(cfg_path=f.name)
        self.assertEqual(steps, [2, 4])

    def test_unions_and_dedups_across_slots(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5]},
                    "8": {"candidate_steps": [3, 5, 7]},
                },
                f,
            )
            f.flush()
            steps = resolve_candidate_steps_from_config(cfg_path=f.name)
        self.assertEqual(steps, [1, 3, 5, 7])


if __name__ == "__main__":
    unittest.main()
