"""A reduced-vocabulary draft slices an FP8 target lm_head on its vocab axis.

Fp8LinearMethod stores the lm_head weight transposed, ``[hidden, vocab]``.
Indexing that tensor with the hot token ids on axis 0 asks for a
``[hot, vocab]`` tensor instead of the ``[hidden, hot]`` draft head.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.speculative.draft_hot_head import is_fp8_head, slice_hot_fp8_head
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

VOCAB, HIDDEN = 96, 16
HOT = torch.tensor([90, 3, 41, 17, 64, 0, 95, 33], dtype=torch.int64)
FP8 = torch.float8_e4m3fn


def _fp8_target_head():
    """A per-row FP8 head in the Fp8LinearMethod layout, plus its BF16 source."""
    torch.manual_seed(0)
    dense = torch.randn(VOCAB, HIDDEN, dtype=torch.float32)
    scale = dense.abs().amax(dim=1, keepdim=True) / 448.0  # [vocab, 1]
    qweight = (dense / scale).to(FP8)  # [vocab, hidden]
    return qweight.t(), scale, dense


def _dequant_rows(head_t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return head_t.t().to(torch.float32) * scale.reshape(-1, 1)


class TestSliceHotFp8Head(CustomTestCase):
    def test_slices_vocab_axis_and_keeps_layout(self):
        head, scale, _ = _fp8_target_head()
        hot_head, hot_scale = slice_hot_fp8_head(head, scale.t().contiguous(), HOT)

        self.assertEqual(hot_head.dtype, FP8)
        self.assertEqual(tuple(hot_head.shape), (HIDDEN, HOT.numel()))
        self.assertTrue(hot_head.t().is_contiguous())
        self.assertEqual(tuple(hot_scale.shape), (1, HOT.numel()))
        self.assertTrue(
            torch.equal(
                _dequant_rows(hot_head, hot_scale), _dequant_rows(head, scale)[HOT]
            )
        )

    def test_scale_shape_convention_is_preserved(self):
        head, scale, _ = _fp8_target_head()
        for target_scale, expected in (
            (scale, (HOT.numel(), 1)),
            (scale.reshape(-1), (HOT.numel(),)),
            (scale.t().contiguous(), (1, HOT.numel())),
        ):
            _, hot_scale = slice_hot_fp8_head(head, target_scale, HOT)
            self.assertEqual(tuple(hot_scale.shape), expected)
            self.assertTrue(torch.equal(hot_scale.reshape(-1), scale.reshape(-1)[HOT]))

        per_tensor = torch.tensor(0.5)
        _, hot_scale = slice_hot_fp8_head(head, per_tensor, HOT)
        self.assertIs(hot_scale, per_tensor)

    def test_hot_logits_match_full_head_logits(self):
        head, scale, _ = _fp8_target_head()
        hot_head, hot_scale = slice_hot_fp8_head(head, scale, HOT)
        hidden = torch.randn(5, HIDDEN)
        full = hidden @ _dequant_rows(head, scale).t()
        hot = hidden @ _dequant_rows(hot_head, hot_scale).t()
        # A GEMM over a different N may block its reduction differently, so the
        # logits agree to rounding, not bitwise; the gathered weights are exact.
        torch.testing.assert_close(hot, full[:, HOT], rtol=1e-5, atol=1e-5)

    def test_axis0_indexing_is_the_wrong_tensor(self):
        head, _, _ = _fp8_target_head()
        # Ids above the hidden size cannot index axis 0 at all ...
        with self.assertRaises(IndexError):
            head[HOT]
        # ... and ids that happen to fit give [hot, vocab], not [hidden, hot].
        fitting = HOT % HIDDEN
        self.assertEqual(tuple(head[fitting].shape), (HOT.numel(), VOCAB))

    def test_rejects_bad_inputs(self):
        head, scale, _ = _fp8_target_head()
        with self.assertRaisesRegex(ValueError, "does not fit"):
            slice_hot_fp8_head(head, scale, torch.tensor([0, VOCAB]))
        with self.assertRaisesRegex(ValueError, "does not fit"):
            slice_hot_fp8_head(head, scale, torch.tensor([-1, 2]))
        with self.assertRaisesRegex(ValueError, "weight_scale"):
            slice_hot_fp8_head(head, scale[:7], HOT)
        with self.assertRaisesRegex(ValueError, "2-D"):
            slice_hot_fp8_head(head.reshape(-1), scale, HOT)


class _DraftModel:
    def __init__(self, tie_word_embeddings=False):
        self.tie_word_embeddings = tie_word_embeddings
        self.embed = None
        self.lm_head = torch.nn.Module()
        self.lm_head.weight = torch.nn.Parameter(
            torch.zeros(VOCAB, HIDDEN, dtype=torch.bfloat16), requires_grad=False
        )
        self.lm_head.weight_scale = None
        self.lm_head.quant_method = SimpleNamespace(name="draft-own")

    def set_embed_and_head(self, embed, head):
        self.embed = embed
        if head is not None and not self.tie_word_embeddings:
            del self.lm_head.weight
            self.lm_head.weight = head


def _worker(head, target_lm_head, draft_model, hot=HOT):
    worker = EagleDraftWorker.__new__(EagleDraftWorker)
    worker.speculative_algorithm = SimpleNamespace(is_eagle3=lambda: False)
    worker.hot_token_id = hot
    worker.target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(model=SimpleNamespace(lm_head=target_lm_head))
    )
    worker.draft_runner = SimpleNamespace(model=draft_model)
    embed = torch.zeros(VOCAB, HIDDEN)
    return (
        worker,
        patch.object(
            EagleDraftWorker,
            "_resolve_shared_embed_and_head",
            return_value=(embed, head),
        ),
        embed,
    )


def _target_lm_head(head, scale, **method_flags):
    target = torch.nn.Module()
    target.weight = torch.nn.Parameter(head, requires_grad=False)
    target.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    target.input_scale = None
    target.quant_method = SimpleNamespace(**method_flags)
    return target


class TestInitLmHeadFp8Target(CustomTestCase):
    def test_fp8_target_head_binds_hot_rows_and_target_method(self):
        head, scale, _ = _fp8_target_head()
        target = _target_lm_head(head, scale.t().contiguous())
        draft = _DraftModel()
        worker, resolve, embed = _worker(target.weight, target, draft)
        with resolve:
            worker.init_lm_head()

        self.assertIs(draft.embed, embed)
        self.assertTrue(is_fp8_head(draft.lm_head.weight))
        self.assertEqual(tuple(draft.lm_head.weight.shape), (HIDDEN, HOT.numel()))
        self.assertEqual(tuple(draft.lm_head.weight_scale.shape), (1, HOT.numel()))
        self.assertIsNone(draft.lm_head.input_scale)
        self.assertIs(draft.lm_head.quant_method, target.quant_method)
        self.assertTrue(
            torch.equal(
                _dequant_rows(draft.lm_head.weight.data, draft.lm_head.weight_scale),
                _dequant_rows(head, scale)[HOT],
            )
        )
        # The target head is shared read-only: it must be left untouched.
        self.assertEqual(tuple(target.weight.shape), (HIDDEN, VOCAB))
        self.assertEqual(tuple(target.weight_scale.shape), (1, VOCAB))

    def test_dense_target_head_path_is_unchanged(self):
        _, _, dense = _fp8_target_head()
        dense = dense.to(torch.bfloat16)
        target = torch.nn.Module()
        target.weight = torch.nn.Parameter(dense, requires_grad=False)
        draft = _DraftModel()
        own_method = draft.lm_head.quant_method
        worker, resolve, _ = _worker(target.weight, target, draft)
        with resolve:
            worker.init_lm_head()

        self.assertEqual(draft.lm_head.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(draft.lm_head.weight, dense[HOT]))
        self.assertIs(draft.lm_head.quant_method, own_method)
        self.assertIsNone(draft.lm_head.weight_scale)

    def test_unsupported_fp8_method_is_a_clear_error(self):
        head, scale, _ = _fp8_target_head()
        for flags in ({"block_quant": True}, {"use_marlin": True}, {"use_mxfp8": True}):
            target = _target_lm_head(head, scale, **flags)
            worker, resolve, _ = _worker(target.weight, target, _DraftModel())
            with resolve, self.assertRaisesRegex(ValueError, "FP8 target lm_head"):
                worker.init_lm_head()

    def test_tied_draft_head_is_a_clear_error(self):
        head, scale, _ = _fp8_target_head()
        target = _target_lm_head(head, scale)
        worker, resolve, _ = _worker(
            target.weight, target, _DraftModel(tie_word_embeddings=True)
        )
        with resolve, self.assertRaisesRegex(ValueError, "did not bind"):
            worker.init_lm_head()

    def test_request_size_of_the_wrong_axis_gather(self):
        # 49152 hot ids on a [2560, 248320] one-byte head: the axis-0 gather asks
        # for [49152, 248320] bytes, the vocab-axis gather for [2560, 49152].
        hot, hidden, vocab = 49152, 2560, 248320
        self.assertEqual(hot * vocab / 2**30, 11.3671875)
        self.assertEqual(hot * hidden / 2**20, 120.0)


if __name__ == "__main__":
    unittest.main()
