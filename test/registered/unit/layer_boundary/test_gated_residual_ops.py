import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_declared_decoder_boundary as fixture
import torch

from sglang.srt.layers.layer_boundary import layer_stack
from sglang.srt.layers.layer_boundary.residual.gated import GatedResidualState
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpLayerExtensionMixin,
    _build_qwen4_exp_stages,
    _can_defer_hc_to_next_layer,
    _PendingHCCombine,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HC_COUNT = 3
HIDDEN = 4
WIDE = HC_COUNT * HIDDEN


def _expand(hidden_states):
    """The layer stack's input widened into streams; already widened passes
    through, as the write-back returns streams."""
    if hidden_states.shape[-1] == WIDE:
        return hidden_states
    return torch.cat([hidden_states for _ in range(HC_COUNT)], dim=-1)


def _normalize(residual, seed):
    """A stand-in for the per-branch norm each stage's mix applies."""
    return residual * (0.5 + seed)


def _mix(seed):
    """Stands in for GatedResidual.mix: returns the mixed input and the streams,
    their normalization, and optional gate partials consumed at write-back."""

    def mix(hyper_input):
        if hyper_input.shape[0] == 0:
            empty = hyper_input.new_empty((0, HIDDEN))
            # An empty batch puts the un-normalized streams in the second slot.
            return empty, (hyper_input, hyper_input, None)
        normed = _normalize(hyper_input, seed)
        mixed = normed.unflatten(-1, (HC_COUNT, HIDDEN)).mean(dim=-2)
        return mixed, (hyper_input, normed, None)

    return mix


def _combine(block_output, residuals):
    """Stands in for GatedResidual.combine: the injection coefficient is
    computed at write time from the normalized residual the read produced."""
    hyper_input, normed, _ = residuals
    if block_output.shape[0] == 0:
        return hyper_input
    coefficient = 2 * torch.sigmoid(
        normed.unflatten(-1, (HC_COUNT, HIDDEN)).mean(dim=-1)
    )
    injected = block_output.unsqueeze(-2) * coefficient.unsqueeze(-1)
    return (hyper_input.unflatten(-1, (HC_COUNT, HIDDEN)) + injected).flatten(-2)


def _state(attn_mix=None):
    return GatedResidualState(
        expand=_expand,
        attn_mix=attn_mix if attn_mix is not None else _mix(1),
        ffn_mix=_mix(2),
        attn_combine=_combine,
        ffn_combine=_combine,
    )


class TestGatedResidualOps(CustomTestCase):
    def setUp(self):
        self.hidden = torch.arange(2 * HIDDEN, dtype=torch.float32).reshape(2, HIDDEN)
        self.output = torch.full((2, HIDDEN), 5.0)

    def test_entry_widens_the_stack_input(self):
        ops = _state().residual_ops()
        residual = ops.attn_readout.init_residual(self.hidden)
        self.assertEqual(residual.shape, (2, WIDE))
        for stream in range(HC_COUNT):
            torch.testing.assert_close(
                residual[:, stream * HIDDEN : (stream + 1) * HIDDEN], self.hidden
            )

    def test_the_write_back_uses_the_residual_its_own_read_normalized(self):
        state = _state()
        ops = state.residual_ops()
        residual = ops.attn_readout.init_residual(self.hidden)

        self.assertIsNone(state.normed)
        _, residual = ops.attn_readout.read(residual, None)
        normed = state.normed
        self.assertIsNotNone(normed)
        torch.testing.assert_close(normed, _normalize(residual, 1))

        torch.testing.assert_close(
            ops.attn_update.update(self.output, residual),
            _combine(self.output, (residual, normed, None)),
        )

    def test_the_write_back_reads_the_carried_value_not_a_fresh_one(self):
        """The coefficient is computed at write time, so what crosses from the
        read is the normalized residual itself. Replacing it must move the
        write-back; recomputing from the streams would not."""
        state = _state()
        ops = state.residual_ops()
        residual = ops.attn_readout.init_residual(self.hidden)
        _, residual = ops.attn_readout.read(residual, None)

        state.normed = torch.full_like(state.normed, -3.0)
        torch.testing.assert_close(
            ops.attn_update.update(self.output, residual),
            _combine(self.output, (residual, state.normed, None)),
        )

    def test_ffn_write_back_clears_the_carried_value(self):
        state = _state()
        ops = state.residual_ops()
        residual = ops.attn_readout.init_residual(self.hidden)
        ops.attn_readout.read(residual, None)
        _, residual = ops.ffn_readout.update_and_read(
            ops.attn_update, self.output, residual, None
        )
        self.assertIsNotNone(state.normed)

        ops.ffn_update.update(torch.full((2, HIDDEN), 7.0), residual)
        # Nothing survives the layer: the next layer's read produces its own.
        self.assertIsNone(state.normed)

    def test_gate_partials_follow_their_read_and_are_cleared_after_write_back(self):
        def mix(seed):
            def read(residual):
                hidden, (residual, normed, _) = _mix(seed)(residual)
                return hidden, (residual, normed, normed.mean(dim=-1, keepdim=True))

            return read

        def combine(hidden, residuals):
            residual, normed, partials = residuals
            return _combine(hidden * partials, (residual, normed, None))

        state = GatedResidualState(_expand, mix(1), mix(2), combine, combine)
        ops = state.residual_ops()
        residual = _expand(self.hidden)
        ops.attn_readout.read(residual, None)
        _, attn_residuals = mix(1)(residual)
        expected = combine(self.output, attn_residuals)
        _, residual = ops.ffn_readout.update_and_read(
            ops.attn_update, self.output, residual, None
        )
        torch.testing.assert_close(residual, expected)
        _, ffn_residuals = mix(2)(expected)
        result = ops.ffn_update.update(self.output, residual)
        torch.testing.assert_close(result, combine(self.output, ffn_residuals))
        self.assertIsNone(state.normed)
        self.assertIsNone(state.gate_partials)

    def test_reduced_ffn_output_still_writes_the_gated_residual_once(self):
        for already_reduced in (False, True):
            with self.subTest(already_reduced=already_reduced):
                state = _state()
                residual = _expand(self.hidden)
                state.normed = _normalize(residual, 2)
                expected = _combine(self.output * 4, (residual, state.normed, None))
                batch = SimpleNamespace(
                    residual_stream=ResidualStream(residual),
                    forward_mode=ForwardMode.DECODE,
                )
                with (
                    fixture.planning(fixture.parallel_of(attn_dp=1, attn_tp=4)),
                    layer_stack(),
                ):
                    # A MoE model type, whose layers run sparse FFNs.
                    _, ffn = _build_qwen4_exp_stages(
                        SimpleNamespace(model_type="qwen4_exp_text"),
                        0,
                        state.residual_ops(),
                    )
                with patch(
                    "sglang.srt.layers.layer_boundary.exit.sum_output",
                    side_effect=lambda value, *args, **kwargs: value * 4,
                ) as reduce:
                    result = ffn.complete_now(
                        self.output * (4 if already_reduced else 1),
                        batch,
                        already_reduced=already_reduced,
                    )
                self.assertEqual(reduce.call_count, int(not already_reduced))
                torch.testing.assert_close(result, expected)
                self.assertIs(batch.residual_stream.residual, result)
                self.assertIsNone(batch.residual_stream.pending)
                self.assertIsNone(state.normed)

    def test_the_ffn_input_is_read_from_the_updated_streams(self):
        state = _state()
        ops = state.residual_ops()
        residual = ops.attn_readout.init_residual(self.hidden)
        _, residual = ops.attn_readout.read(residual, None)
        attn_normed = state.normed

        got_input, got_residual = ops.ffn_readout.update_and_read(
            ops.attn_update, self.output, residual, None
        )
        want_residual = _combine(self.output, (residual, attn_normed, None))
        want_input, (_, want_normed, _) = _mix(2)(want_residual)
        torch.testing.assert_close(got_residual, want_residual)
        torch.testing.assert_close(got_input, want_input)
        torch.testing.assert_close(state.normed, want_normed)

    def test_a_read_may_contribute_to_the_streams_before_mixing(self):
        """A layer whose own contribution joins the streams ahead of its read
        (the Qwen4 PLE embedding) folds it into the mix it hands the state, so
        the read returns streams this layer has added to."""
        contribution = torch.full((2, WIDE), 0.25)
        state = _state(attn_mix=lambda residual: _mix(1)(residual + contribution))
        ops = state.residual_ops()
        entered = ops.attn_readout.init_residual(self.hidden)

        _, residual = ops.attn_readout.read(entered, None)
        torch.testing.assert_close(residual, entered + contribution)
        # The write-back lands on the contributed streams, once.
        torch.testing.assert_close(
            ops.attn_update.update(self.output, residual),
            _combine(self.output, (entered + contribution, state.normed, None)),
        )

    def test_an_empty_batch_keeps_the_streams_and_their_width(self):
        state = _state()
        ops = state.residual_ops()
        residual = ops.attn_readout.init_residual(torch.empty(0, HIDDEN))
        self.assertEqual(residual.shape, (0, WIDE))

        hidden_states, residual = ops.attn_readout.read(residual, None)
        self.assertEqual(hidden_states.shape, (0, HIDDEN))
        # The mix leaves the un-normalized streams behind on an empty batch.
        torch.testing.assert_close(state.normed, residual)

        written = ops.attn_update.update(torch.empty(0, HIDDEN), residual)
        torch.testing.assert_close(written, residual)

    def test_the_terminal_write_back_leaves_the_streams_widened(self):
        """The stack's terminal read mixes the streams down, so the FFN
        write-back must not contract them."""
        ops = _state().residual_ops()
        residual = ops.attn_readout.init_residual(self.hidden)
        ops.attn_readout.read(residual, None)
        _, residual = ops.ffn_readout.update_and_read(
            ops.attn_update, self.output, residual, None
        )
        written = ops.ffn_update.update(torch.full((2, HIDDEN), 7.0), residual)
        self.assertEqual(written.shape, (2, WIDE))

    def test_attention_combine_then_mix_dispatches_and_carries_next_coefficients(self):
        received = []

        def real_attn_fused(hidden_states, residuals):
            received.append((hidden_states, residuals))
            residual, normed, partials = residuals
            return self.output, (residual, normed, partials)

        fused_residual = torch.full((2, WIDE), 3.0)
        fused_normed = torch.full((2, WIDE), 4.0)
        fused_partials = torch.full((2, HC_COUNT), 5.0)
        fused = Mock(
            return_value=(self.output, (fused_residual, fused_normed, fused_partials))
        )
        state = GatedResidualState(
            _expand, _mix(1), _mix(2), Mock(), Mock(), attn_fused=fused
        )
        ops = state.residual_ops()

        got_input, got_residual = ops.ffn_readout.update_and_read(
            ops.attn_update, self.output, torch.full((2, WIDE), 1.0), None
        )

        fused.assert_called_once()
        state.attn_combine.assert_not_called()
        torch.testing.assert_close(got_input, self.output)
        torch.testing.assert_close(got_residual, fused_residual)
        torch.testing.assert_close(state.normed, fused_normed)
        torch.testing.assert_close(state.gate_partials, fused_partials)

    def test_attention_fusion_fallback_still_combines_and_mixes(self):
        state = GatedResidualState(
            _expand,
            _mix(1),
            _mix(2),
            _combine,
            _combine,
            attn_fused=Mock(return_value=None),
        )
        ops = state.residual_ops()
        residual = _expand(self.hidden)
        state.normed = _normalize(residual, 1)
        state.gate_partials = None

        carried = (residual, state.normed, state.gate_partials)
        expected_residual = _combine(self.output, carried)
        expected_input, _ = _mix(2)(expected_residual)

        got_input, got_residual = ops.ffn_readout.update_and_read(
            ops.attn_update, self.output, residual, None
        )

        state.attn_fused.assert_called_once()
        fused_args = state.attn_fused.call_args.args
        self.assertEqual(len(fused_args), 2)
        self.assertIs(fused_args[0], self.output)
        fused_residuals = fused_args[1]
        self.assertEqual(len(fused_residuals), 3)
        self.assertIs(fused_residuals[0], residual)
        torch.testing.assert_close(fused_residuals[1], carried[1])
        self.assertIsNone(fused_residuals[2])
        torch.testing.assert_close(got_residual, expected_residual)
        torch.testing.assert_close(got_input, expected_input)

    def test_layer_combine_defer_guards_and_next_layer_consume(self):
        block_output = torch.full((2, HIDDEN), 6.0)
        residual = torch.full((2, WIDE), 2.0)
        residuals = (residual, residual, torch.full((2, HC_COUNT), 1.0))
        hc = SimpleNamespace(
            _layer_apply_fused=True, combine=Mock(return_value=residual)
        )
        next_hc = SimpleNamespace()
        hc.combine_then_mix = Mock(return_value=(self.output, residuals))
        layer = SimpleNamespace(
            _hc_defer_to_next_layer=True,
            mlp_hyper_connection=hc,
            mlp=SimpleNamespace(_pending_shared_join=None),
            _hc_norms=None,
        )

        parallel = SimpleNamespace(
            attn_tp_size=1,
            attn_dp_size=1,
            attn_cp_size=1,
            moe_ep_size=1,
        )
        attn_tp = SimpleNamespace(input_scattered=False)
        a2a = SimpleNamespace(is_none=lambda: True)
        with (
            patch("sglang.srt.models.qwen4_exp.get_parallel", return_value=parallel),
            patch("sglang.srt.models.qwen4_exp.get_attn_tp_context", return_value=attn_tp),
            patch("sglang.srt.models.qwen4_exp.get_moe_a2a_backend", return_value=a2a),
        ):
            pending = Qwen4ExpLayerExtensionMixin._ffn_combine(
                layer, block_output, residuals
            )
        self.assertIsInstance(pending, _PendingHCCombine)
        hc.combine.assert_not_called()

        consumer = SimpleNamespace(
            ple=None,
            attn_hyper_connection=next_hc,
            _hc_norms=None,
            _attn_gate_stream_now="stream",
            _add_ple_embedding=Mock(),
        )
        result = Qwen4ExpLayerExtensionMixin._attn_mix(consumer, pending)
        hc.combine_then_mix.assert_called_once_with(
            block_output,
            residuals,
            next_hc,
            shared_output=None,
            shared_gate=None,
            fused_attr="_layer_apply_fused",
            gate_stream="stream",
        )
        self.assertIs(result, hc.combine_then_mix.return_value)

    def test_layer_combine_rejects_topology_and_active_norm_context(self):
        output = torch.full((2, HIDDEN), 6.0)
        residual = torch.full((2, WIDE), 2.0)
        residuals = (residual, residual, torch.full((2, HC_COUNT), 1.0))

        topology_cases = (
            dict(attn_dp_size=2, attn_cp_size=1, moe_ep_size=1, scattered=False, a2a=False),
            dict(attn_dp_size=1, attn_cp_size=2, moe_ep_size=1, scattered=False, a2a=False),
            dict(attn_dp_size=1, attn_cp_size=1, moe_ep_size=2, scattered=False, a2a=False),
            dict(attn_dp_size=1, attn_cp_size=1, moe_ep_size=1, scattered=True, a2a=False),
            dict(attn_dp_size=1, attn_cp_size=1, moe_ep_size=1, scattered=False, a2a=True),
        )
        for case in topology_cases:
            with self.subTest(case=case):
                hc = SimpleNamespace(
                    _layer_apply_fused=True,
                    combine=Mock(return_value=output),
                )
                layer = SimpleNamespace(
                    _hc_defer_to_next_layer=True,
                    mlp_hyper_connection=hc,
                    mlp=SimpleNamespace(_pending_shared_join=None),
                    _hc_norms=None,
                )
                parallel = SimpleNamespace(
                    attn_tp_size=1,
                    attn_dp_size=case["attn_dp_size"],
                    attn_cp_size=case["attn_cp_size"],
                    moe_ep_size=case["moe_ep_size"],
                )
                attn_tp = SimpleNamespace(input_scattered=case["scattered"])
                a2a = SimpleNamespace(is_none=lambda: not case["a2a"])
                with (
                    patch("sglang.srt.models.qwen4_exp.get_parallel", return_value=parallel),
                    patch("sglang.srt.models.qwen4_exp.get_attn_tp_context", return_value=attn_tp),
                    patch("sglang.srt.models.qwen4_exp.get_moe_a2a_backend", return_value=a2a),
                ):
                    result = Qwen4ExpLayerExtensionMixin._ffn_combine(layer, output, residuals)
                self.assertIs(result, output)
                hc.combine.assert_called_once_with(output, residuals)

        combined = residual + 1
        hc = SimpleNamespace(
            _layer_apply_fused=True,
            combine=Mock(return_value=output),
            combine_and_normalize=Mock(return_value=(combined, None)),
        )
        norms = SimpleNamespace(next_norm=object())
        layer = SimpleNamespace(
            _hc_defer_to_next_layer=True,
            mlp_hyper_connection=hc,
            mlp=SimpleNamespace(_pending_shared_join=None),
            _hc_norms=norms,
        )
        parallel = SimpleNamespace(attn_tp_size=1, attn_dp_size=1, attn_cp_size=1, moe_ep_size=1)
        attn_tp = SimpleNamespace(input_scattered=False)
        a2a = SimpleNamespace(is_none=lambda: True)
        with (
            patch("sglang.srt.models.qwen4_exp.get_parallel", return_value=parallel),
            patch("sglang.srt.models.qwen4_exp.get_attn_tp_context", return_value=attn_tp),
            patch("sglang.srt.models.qwen4_exp.get_moe_a2a_backend", return_value=a2a),
        ):
            result = Qwen4ExpLayerExtensionMixin._ffn_combine(layer, output, residuals)
        self.assertIs(result, combined)
        hc.combine.assert_not_called()
        hc.combine_and_normalize.assert_called_once_with(
            output, residuals, norms.next_norm
        )
        self.assertIsNone(norms.output)

    def test_qwen4_pp_stage_defer_fields(self):
        config = SimpleNamespace(
            num_hidden_layers=8,
            ple_layer_ids=(3,),
            hc_count=HC_COUNT,
            hidden_size=HIDDEN,
            hc_lowrank=1,
            rms_norm_eps=1e-5,
        )
        for pp_size, start, end, layer_id, expected in (
            (1, 0, 8, 1, True),
            (1, 4, 7, 4, True),
            (2, 0, 4, 2, False),
            (2, 0, 4, 3, False),
            (2, 4, 8, 4, True),
            (2, 4, 8, 7, False),
        ):
            with self.subTest(pp_size=pp_size, start=start, end=end, layer_id=layer_id):
                allowed = _can_defer_hc_to_next_layer(
                    config,
                    layer_id,
                    pp_size=pp_size,
                    start_layer=start,
                    end_layer=end,
                )
                self.assertEqual(allowed, expected)

    def test_layer_combine_guards_fall_back_without_missing_combine(self):
        cases = (
            (False, True, 1, 2),
            (True, False, 1, 2),
            (True, True, 2, 2),
            (True, True, 1, 0),
            (True, True, 1, 17),
        )
        for defer, fused, tp, rows in cases:
            with self.subTest(defer=defer, fused=fused, tp=tp, rows=rows):
                output = torch.full((rows, HIDDEN), 6.0)
                local_residuals = (
                    torch.full((rows, WIDE), 2.0),
                    torch.full((rows, WIDE), 2.0),
                    torch.full((rows, HC_COUNT), 1.0),
                )
                hc = SimpleNamespace(
                    _layer_apply_fused=fused,
                    combine=Mock(return_value=output),
                    combine_and_normalize=Mock(),
                )
                layer = SimpleNamespace(
                    _hc_defer_to_next_layer=defer,
                    mlp_hyper_connection=hc,
                    mlp=SimpleNamespace(_pending_shared_join=None),
                    _hc_norms=None,
                )
                parallel = SimpleNamespace(
                    attn_tp_size=tp,
                    attn_dp_size=1,
                    attn_cp_size=1,
                    moe_ep_size=1,
                )
                attn_tp = SimpleNamespace(input_scattered=False)
                a2a = SimpleNamespace(is_none=lambda: True)
                with (
                    patch("sglang.srt.models.qwen4_exp.get_parallel", return_value=parallel),
                    patch("sglang.srt.models.qwen4_exp.get_attn_tp_context", return_value=attn_tp),
                    patch("sglang.srt.models.qwen4_exp.get_moe_a2a_backend", return_value=a2a),
                ):
                    result = Qwen4ExpLayerExtensionMixin._ffn_combine(
                        layer, output, local_residuals
                    )
                self.assertIs(result, output)
                hc.combine.assert_called_once()

    def test_layer_combine_missing_gate_partials_and_shared_join_fall_back(self):
        output = torch.full((2, HIDDEN), 6.0)
        residual = torch.full((2, WIDE), 2.0)
        shared_output = torch.full_like(output, 3.0)
        shared_gate = torch.ones((2, 1), dtype=torch.float32)
        for residuals, pending_join in (
            ((residual, residual, None), None),
            (
                (residual, residual, torch.ones((2, HC_COUNT))),
                (shared_output, shared_gate),
            ),
        ):
            with self.subTest(shared=pending_join is not None):
                expected = residual + 1
                hc = SimpleNamespace(
                    _layer_apply_fused=True,
                    combine=Mock(return_value=expected),
                )
                mlp = SimpleNamespace(_pending_shared_join=pending_join)
                layer = SimpleNamespace(
                    _hc_defer_to_next_layer=True,
                    mlp_hyper_connection=hc,
                    mlp=mlp,
                    _hc_norms=None,
                )
                with patch("sglang.srt.models.qwen4_exp.get_parallel") as parallel:
                    parallel.return_value.attn_tp_size = 1
                    result = Qwen4ExpLayerExtensionMixin._ffn_combine(
                        layer, output, residuals
                    )
                self.assertIs(result, expected)
                expected_args = (output, residuals)
                if pending_join is not None:
                    expected_args += pending_join
                hc.combine.assert_called_once_with(*expected_args)
                if pending_join is not None:
                    self.assertIsNone(mlp._pending_shared_join)

    def test_ple_pending_combine_materializes_before_mix(self):
        materialized = torch.full((2, WIDE), 7.0)
        hc = SimpleNamespace(combine=Mock(return_value=materialized))
        pending = _PendingHCCombine(
            hc,
            self.output,
            (self.output, self.output, self.output),
            None,
            None,
        )
        attn_hc = SimpleNamespace(
            mix=Mock(return_value=(self.output, (materialized, materialized, None)))
        )
        consumer = SimpleNamespace(
            ple=object(),
            attn_hyper_connection=attn_hc,
            _add_ple_embedding=Mock(return_value=materialized + 1),
            _hc_norms=None,
            _attn_gate_stream_now=None,
        )

        result = Qwen4ExpLayerExtensionMixin._attn_mix(consumer, pending)

        hc.combine.assert_called_once()
        consumer._add_ple_embedding.assert_called_once_with(materialized)
        attn_hc.mix.assert_called_once()
        self.assertIs(result, attn_hc.mix.return_value)

    def test_attn_tp_slice_moves_the_carried_value_with_the_streams(self):
        state = _state()
        ops = state.residual_ops()
        residual = torch.arange(4 * WIDE, dtype=torch.float32).reshape(4, WIDE)
        state.normed = _normalize(residual, 1)
        partials = torch.arange(4 * HC_COUNT).reshape(4, HC_COUNT)
        state.gate_partials = partials
        with patch(
            "sglang.srt.layers.layer_boundary.residual.gated.get_parallel"
        ) as parallel:
            parallel.return_value.attn_tp_rank = 1
            parallel.return_value.attn_tp_size = 2
            sliced = ops.attn_update.slice_residual_attn_tp(residual)
        torch.testing.assert_close(sliced, residual[2:])
        # The normalized rows must follow the stream rows they scale.
        torch.testing.assert_close(state.normed, _normalize(residual, 1)[2:])
        torch.testing.assert_close(state.gate_partials, partials[2:])


if __name__ == "__main__":
    unittest.main()
