"""Flash-Next DFlash2 requires completed-layer, mean-HC target features."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch
from sglang.srt.models import qwen4_exp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from torch import nn

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_LAYERS = [5, 15, 25, 35, 45]


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ple = None
        self.attn_hyper_connection = SimpleNamespace(hc_norm=None)

    @contextmanager
    def hc_norms(self, *_):
        yield SimpleNamespace(output=None)

    def forward(self, *, hidden_states, **kwargs):
        return hidden_states.add_(1)


def _backbone():
    model = qwen4_exp.Qwen4ExpVLModel.__new__(qwen4_exp.Qwen4ExpVLModel)
    nn.Module.__init__(model)
    model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    model.layers = nn.ModuleList(_Layer() for _ in range(48))
    model._start_layer = 0
    model._end_layer = 48
    model.hc_count = 4
    model.hidden_size = 3
    model.has_ple = False
    model.hyper_connection_mixer = SimpleNamespace(hc_norm=None)
    model.last_hc_hidden_states = None
    return model


def _target(model):
    target = qwen4_exp.Qwen4ExpForConditionalGeneration.__new__(
        qwen4_exp.Qwen4ExpForConditionalGeneration
    )
    nn.Module.__init__(target)
    target.pp_group = model.pp_group
    target.model = model
    target.capture_aux_hidden_states = False
    return target


class TestQwen4ExpDflashCapture(CustomTestCase):
    def test_completed_layers_are_forwarded_as_stable_mean_stream_features(self):
        model = _backbone()
        target = _target(model)
        parallel = SimpleNamespace(tp_size=1, pp_size=1, attn_cp_size=1)
        initial = torch.arange(24, dtype=torch.float32).reshape(2, 12)
        expected = initial.reshape(2, 4, 3).mean(dim=1)
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            capture_hidden_mode=None,
        )
        recorder = SimpleNamespace(
            with_current_layer=lambda _: mock.MagicMock(
                __enter__=lambda _: None, __exit__=lambda *_: None
            )
        )
        with (
            mock.patch.object(qwen4_exp, "get_parallel", return_value=parallel),
            mock.patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False),
            mock.patch.object(qwen4_exp.residual_batch, "start"),
            mock.patch.object(
                qwen4_exp.residual_batch,
                "final_norm",
                side_effect=lambda hidden, *_: hidden,
            ),
            mock.patch.object(qwen4_exp, "_MixStreams"),
            mock.patch.object(
                qwen4_exp,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
        ):
            target.set_dflash_layers_to_capture(_LAYERS)
            output, captured = model(
                input_ids=torch.tensor([0, 0]),
                positions=torch.tensor([0, 1]),
                forward_batch=batch,
                input_embeds=initial,
            )
        self.assertEqual(len(captured), 5)
        for layer, actual in zip(_LAYERS, captured):
            torch.testing.assert_close(actual, expected + layer + 1)
        self.assertEqual(tuple(output.shape), (2, 12))
        self.assertIsNone(model.last_hc_hidden_states)

    def test_wrong_capture_contract_and_parallelism_fail_closed(self):
        model = _backbone()
        target = _target(model)
        with (
            mock.patch.object(
                qwen4_exp,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=1, pp_size=1, attn_cp_size=1),
            ),
            self.assertRaises(ValueError),
        ):
            target.set_dflash_layers_to_capture([5, 15])
        with (
            mock.patch.object(
                qwen4_exp,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=2, pp_size=1, attn_cp_size=1),
            ),
            self.assertRaises(ValueError),
        ):
            target.set_dflash_layers_to_capture(_LAYERS)
        self.assertFalse(target.capture_aux_hidden_states)

    def test_normal_mtp_hidden_state_path_is_unchanged(self):
        model = _backbone()
        hidden = torch.zeros(2, 3)
        hc_hidden = torch.ones(2, 12)
        batch = SimpleNamespace(forward_mode=object(), capture_hidden_mode=None)
        with (
            mock.patch.object(
                qwen4_exp.Qwen4ExpModel, "forward", return_value=(hidden, hc_hidden)
            ),
            mock.patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
        ):
            actual = model(
                input_ids=torch.tensor([0, 0]),
                positions=torch.tensor([0, 1]),
                forward_batch=batch,
            )
        self.assertIs(actual, hidden)
        self.assertIs(model.last_hc_hidden_states, hc_hidden)


if __name__ == "__main__":
    unittest.main()
