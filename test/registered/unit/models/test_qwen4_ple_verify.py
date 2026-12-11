"""Qwen4 PLE verify padding must not overwrite live request state, and an aborted
forward leaves no prefetch pending."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwen4PLEVerifyPadding(CustomTestCase):
    @contextmanager
    def _case(self, pp_spec, lengths, padding_slot=-1, with_cache_loc=True):
        width, pool_size, channels, history = 3, 6, 2, 2
        conv = ShortConvPool(
            size=pool_size,
            state_shape=(channels, history),
            layer_ids=[0],
            dtype=torch.float32,
            device="cpu",
            spec_state_size=pool_size,
            speculative_num_draft_tokens=width,
        )
        ngram = NGramPool(
            size=pool_size,
            context_len=history,
            eos_token_id=17,
            device="cpu",
            spec_state_size=pool_size,
            speculative_num_draft_tokens=width,
        )
        state = conv.layer_cache(0)
        state.copy_(torch.arange(state.numel()).reshape_as(state))
        conv.layer_intermediate_cache(0).fill_(-99)
        ngram.context.copy_(
            torch.arange(ngram.context.numel()).reshape_as(ngram.context)
        )
        ngram.intermediate_context.fill_(-99)
        fb = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=3,
            input_ids=torch.arange(1, 10),
            req_pool_indices=torch.tensor([4, pool_size, 0]),
            seq_lens=torch.tensor([9, 9, 0]),
            seq_lens_sum=18,
            out_cache_loc=torch.tensor([1, 2, 3, 4, 5, 6, 0, 0, 0])
            if with_cache_loc
            else None,
            extend_seq_lens=None if lengths is None else torch.tensor(lengths),
            spec_info=SimpleNamespace(draft_token_num=width, topk=1),
        )
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=conv, view_layer_id=0),
            part_view=lambda _: ngram,
            wait_for_part=lambda _: None,
        )
        backend = SimpleNamespace(
            forward_state_slots=lambda *_: SimpleNamespace(
                working=torch.tensor([3, 5, padding_slot])
            )
        )
        with (
            envs.SGLANG_ENABLE_PP_SPEC.override(pp_spec),
            patch.object(
                qwen4_exp,
                "get_req_to_token_pool",
                return_value=SimpleNamespace(size=pool_size),
            ),
            patch.object(
                qwen4_exp,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(layer_router=router),
            ),
            patch.object(qwen4_exp, "get_attn_backend", return_value=backend),
        ):
            batch = qwen4_exp._prepare_ple_batch(
                fb.input_ids, fb, ngram_size=history + 1, ngram_eos_token_id=17
            )
            yield SimpleNamespace(fb=fb, batch=batch, conv=conv, ngram=ngram)

    def test_verify_padding_masks_tokens_without_length_metadata(self):
        for padding_slot, with_cache_loc in ((-1, True), (5, True), (-1, False)):
            with (
                self.subTest(padding_slot=padding_slot, with_cache_loc=with_cache_loc),
                self._case(True, None, padding_slot, with_cache_loc) as case,
            ):
                self.assertEqual(case.batch.lengths.tolist(), [3, 3, 3])
                self.assertEqual(case.batch.state_indices.tolist(), [3, 5, 0])
                self.assertEqual(
                    case.batch.valid_tokens.tolist(), [True] * 6 + [False] * 3
                )
                self.assertEqual(case.batch.ngram_context[-1, -3:].tolist(), [17] * 3)

    def test_varlen_prefill_silu_reuses_conv_output(self):
        with self._case(True, [3, 3, 0]) as case:
            conv_output = torch.linspace(-3, 3, 18).reshape(9, 2)
            expected = torch.nn.functional.silu(conv_output.clone())
            layer = SimpleNamespace(
                layer_id=0,
                short_conv_dilation=1,
                conv1d=SimpleNamespace(weight=torch.ones(2, 1, 3)),
            )
            with (
                patch.object(qwen4_exp, "_use_qwen4_varlen_prefill", return_value=True),
                patch(
                    "sglang.kernels.ops.mamba.qwen4_short_conv.fused_qwen4_varlen_conv",
                    return_value=conv_output,
                ),
            ):
                actual = qwen4_exp.Qwen4ExpPLELayer._short_conv(
                    layer, torch.zeros_like(conv_output), case.fb, case.batch
                )

            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(actual.data_ptr(), conv_output.data_ptr())

    def test_ple_forward_add_reuses_gated_value_storage(self):
        # U2-37d: the terminal `gated_value + conv_output` add must reuse the
        # gated_value buffer (gated_value is dead after the add) instead of
        # allocating a second full activation copy.
        # Real shapes: key_proj -> (t, hc*h) reshaped to (t, hc, h);
        # value_proj -> (t, h); conv channels -> hc*h.
        tokens, hc, hidden = 9, 4, 8
        hc_hidden = hc * hidden
        conv_output = torch.linspace(-2, 2, tokens * hc_hidden).reshape(
            tokens, hc_hidden
        )
        embeddings = torch.linspace(-1, 1, tokens * hc_hidden).reshape(
            tokens, hc_hidden
        )
        value_vec = torch.linspace(-1, 1, tokens * hidden).reshape(tokens, hidden)
        captured = {}

        class _Embedding:
            enable_ple_fusion = False

            def __call__(self, batch, forward_batch):
                return embeddings

        layer = SimpleNamespace(
            layer_id=0,
            hidden_size=hidden,
            hc_count=hc,
            short_conv_dilation=1,
            conv1d=SimpleNamespace(weight=torch.ones(2, 1, 3)),
            _rnd_side_state=None,
            _prefetch_state=None,
            ple_embedding=_Embedding(),
            key_proj=lambda _e: (embeddings, None),
            value_proj=lambda _e: (value_vec, None),
            norm_key=None,
            norm_query=None,
            norm_conv=None,
        )
        valid_tokens = torch.ones(tokens, dtype=torch.bool)
        batch = SimpleNamespace(
            mode=SimpleNamespace(is_target_verify=lambda: False),
            use_decode_fast_path=False,
            valid_tokens=valid_tokens,
            processed_tokens=tokens,
            physical_tokens=tokens,
            state_indices=torch.zeros(tokens, dtype=torch.long),
            tokens_per_seq=valid_tokens,
            intermediate_state_indices=None,
        )
        forward_batch = SimpleNamespace(
            _original_forward_mode=None, forward_mode=None
        )

        def fake_short_conv(gated_value_normed, fb, b):
            # Identity norm means gated_value_normed shares the gated_value
            # storage; snapshot the expected sum before the add mutates it.
            # The normed tensor arrives already flattened to (t, hc*h).
            captured["gate_ptr"] = gated_value_normed.data_ptr()
            captured["expected"] = gated_value_normed + conv_output
            return conv_output

        # `layer` is a plain namespace, so bind the norm/conv doubles on the
        # instance (forward is called unbound, like the SiLU test above).
        layer._apply_ple_norm = lambda norm, x: x
        layer._short_conv = fake_short_conv

        with patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False):
            output = qwen4_exp.Qwen4ExpPLELayer.forward(
                layer,
                torch.linspace(-1, 1, tokens * hc_hidden).reshape(
                    tokens, hc_hidden
                ),
                forward_batch,
                batch,
            )

        torch.testing.assert_close(output, captured["expected"], rtol=0, atol=0)
        self.assertEqual(output.data_ptr(), captured["gate_ptr"])

    def test_full_row_part_b_matches_general_verify_path(self):
        def run(part_b, padding_slot, with_cache_loc):
            with (
                patch.object(qwen4_exp, "_RND_PLE_B", part_b),
                self._case(
                    True,
                    None,
                    padding_slot=padding_slot,
                    with_cache_loc=with_cache_loc,
                ) as case,
            ):
                batch = case.batch
                x = torch.arange(1, 19, dtype=torch.float32).reshape(9, 2)
                layer = SimpleNamespace(
                    layer_id=0,
                    conv_channels=2,
                    short_conv_state_len=2,
                    short_conv_dilation=1,
                    conv1d=SimpleNamespace(weight=torch.ones(2, 1, 3)),
                )
                output = qwen4_exp.Qwen4ExpPLELayer._short_conv(
                    layer, x, case.fb, batch
                )
                qwen4_exp._commit_ple_batch(batch, case.fb)
                return (
                    batch.rows_full,
                    batch.ngram_context.clone(),
                    output,
                    case.conv.layer_intermediate_cache(0).clone(),
                    case.ngram.intermediate_context.clone(),
                )

        for padding_slot, with_cache_loc in ((4, False), (-1, False), (4, True)):
            with self.subTest(
                padding_slot=padding_slot, with_cache_loc=with_cache_loc
            ):
                reference = run(False, padding_slot, with_cache_loc)
                accelerated = run(True, padding_slot, with_cache_loc)
                self.assertTrue(reference[0])
                self.assertTrue(accelerated[0])
                for expected, actual in zip(reference[1:], accelerated[1:]):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_partial_row_part_b_keeps_padding_path(self):
        with (
            patch.object(qwen4_exp, "_RND_PLE_B", True),
            self._case(True, [3, 2, 0]) as case,
        ):
            self.assertFalse(case.batch.rows_full)
            self.assertEqual(
                case.batch.valid_tokens.tolist(), [True] * 5 + [False] * 4
            )
            self.assertEqual(case.batch.ngram_context[-1, -3:].tolist(), [17] * 3)

    def test_decode_padding_keeps_dummy_state_in_both_paths(self):
        for fast in (False, True):
            for padding_slot in (-1, 5):
                with (
                    self.subTest(fast=fast, padding_slot=padding_slot),
                    self._case(False, None, padding_slot) as case,
                    envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.override(fast),
                ):
                    case.fb.forward_mode = ForwardMode.DECODE
                    case.fb.input_ids = torch.tensor([101, 102, 103])
                    case.fb.out_cache_loc = torch.tensor([1, 2, 0])
                    case.fb.spec_info = None
                    batch = qwen4_exp._prepare_ple_batch(
                        case.fb.input_ids,
                        case.fb,
                        ngram_size=3,
                        ngram_eos_token_id=17,
                    )
                    self.assertEqual(batch.state_indices.tolist(), [3, 5, 0])
                    self.assertEqual(batch.valid_tokens.tolist(), [True, True, False])
                    torch.testing.assert_close(
                        batch.ngram_context[:2],
                        torch.cat(
                            (case.ngram.context[[3, 5]], case.fb.input_ids[:2, None]),
                            dim=1,
                        ),
                    )

    def test_unfused_verify_preserves_maximum_request_row(self):
        for pp_spec in (False, True):
            for lengths in (None, [3, 3, 0], [2, 1, 0]):
                with (
                    self.subTest(pp_spec=pp_spec, lengths=lengths),
                    self._case(pp_spec, lengths) as case,
                ):
                    batch = case.batch
                    state = case.conv.layer_cache(0)
                    before = state.clone()
                    x = torch.arange(1, 19, dtype=torch.float32).reshape(9, 2)
                    layer = SimpleNamespace(
                        layer_id=0,
                        conv_channels=2,
                        short_conv_state_len=2,
                        short_conv_dilation=1,
                        conv1d=SimpleNamespace(weight=torch.ones(2, 1, 3)),
                    )
                    qwen4_exp.Qwen4ExpPLELayer._short_conv(layer, x, case.fb, batch)
                    full = torch.cat(
                        (before[[3, 5]], x[:6].reshape(2, 3, 2).transpose(1, 2)), dim=2
                    )
                    expected = full.unfold(2, 2, 1)[:, :, 1:4].permute(0, 2, 1, 3)
                    counts = [3, 3] if lengths is None else lengths[:2]
                    valid = torch.arange(3)[None, :] < torch.tensor(counts)[:, None]
                    expected = torch.where(valid[:, :, None, None], expected, 0)
                    rows = [4, 6] if pp_spec else [0, 1]
                    torch.testing.assert_close(
                        case.conv.layer_intermediate_cache(0)[rows], expected
                    )
                    scratch = case.conv.layer_intermediate_cache(0)
                    self.assertTrue(scratch[0 if pp_spec else 2].eq(0).all())
                    untouched = [1, 2, 3, 5] if pp_spec else [3, 4, 5, 6]
                    self.assertTrue(scratch[untouched].eq(-99).all())
                    torch.testing.assert_close(state, before)

    def test_ngram_verify_preserves_maximum_request_row(self):
        for pp_spec in (False, True):
            for lengths in (None, [3, 3, 0], [2, 1, 0]):
                with (
                    self.subTest(pp_spec=pp_spec, lengths=lengths),
                    self._case(pp_spec, lengths) as case,
                ):
                    before = case.ngram.context.clone()
                    qwen4_exp._commit_ple_batch(case.batch, case.fb)
                    contexts = torch.cat(
                        (before[[3, 5]], case.fb.input_ids[:6].reshape(2, 3)), dim=1
                    )
                    expected = contexts.unfold(1, 2, 1)[:, 1:]
                    counts = [3, 3] if lengths is None else lengths[:2]
                    valid = torch.arange(3)[None, :] < torch.tensor(counts)[:, None]
                    expected = torch.where(valid[:, :, None], expected, 17)
                    rows = [4, 6] if pp_spec else [0, 1]
                    torch.testing.assert_close(
                        case.ngram.intermediate_context[rows], expected
                    )
                    scratch = case.ngram.intermediate_context
                    self.assertTrue(scratch[0 if pp_spec else 2].eq(17).all())
                    untouched = [1, 2, 3, 5] if pp_spec else [3, 4, 5, 6]
                    self.assertTrue(scratch[untouched].eq(-99).all())
                    torch.testing.assert_close(case.ngram.context, before)


class _FailingLayer:
    ple = None

    @contextmanager
    def hc_norms(self, prepared_input, next_reader):
        yield SimpleNamespace(output=None)

    def __call__(self, **kwargs):
        raise RuntimeError("layer failed")


class TestQwen4ExpAbortedForward(CustomTestCase):
    def test_a_forward_that_raises_drops_the_next_layers_prefetch(self):
        ple = qwen4_exp.Qwen4ExpPLELayer.__new__(qwen4_exp.Qwen4ExpPLELayer)
        torch.nn.Module.__init__(ple)
        ple._prefetch_state = None
        ple._prefetch_stream = "prefetch stream"
        waited = []

        def start_prefetch(batch, forward_batch):
            ple._prefetch_state = "pending"

        ple.start_prefetch = start_prefetch
        model = qwen4_exp.Qwen4ExpModel.__new__(qwen4_exp.Qwen4ExpModel)
        torch.nn.Module.__init__(model)
        model.layers = [_FailingLayer(), SimpleNamespace(ple=ple)]
        model._start_layer, model._end_layer = 0, 2
        model.has_ple = True
        model.ple_ngram_size = model.ple_ngram_eos_token_id = None
        model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True)
        )
        with (
            patch.object(qwen4_exp.residual_batch, "start"),
            patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False),
            patch.object(qwen4_exp, "_prepare_ple_batch", return_value=None),
            patch.object(
                qwen4_exp.torch,
                "get_device_module",
                return_value=SimpleNamespace(
                    current_stream=lambda: SimpleNamespace(wait_stream=waited.append)
                ),
            ),
            self.assertRaisesRegex(RuntimeError, "layer failed"),
        ):
            model.forward(
                input_ids=torch.zeros(1, dtype=torch.long),
                positions=None,
                forward_batch=forward_batch,
                inputs_embeds=torch.zeros(1, 1),
            )
        self.assertIsNone(ple._prefetch_state)
        self.assertEqual(waited, ["prefetch stream"])


if __name__ == "__main__":
    unittest.main()
