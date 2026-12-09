import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative import context_vocab
from sglang.srt.speculative.draft_context_vocab import DraftContextVocab


class _LaunchCapture:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


class DraftContextVocabTest(unittest.TestCase):
    def test_update_scales_lengths_in_plan_kernel(self):
        launch = _LaunchCapture()
        source = torch.empty((4, 8))
        accept_lens = torch.tensor([1, 2], dtype=torch.int32)
        with patch.object(context_vocab, "_plan_context_vocab_kernel", launch):
            context_vocab.update_context_vocab(
                ids=torch.arange(12, dtype=torch.int32),
                accept_lens=accept_lens,
                width=6,
                hot_mask=torch.zeros(8, dtype=torch.bool),
                resident=torch.empty(0, dtype=torch.int64),
                cursor=torch.zeros(1, dtype=torch.int64),
                dirty=torch.empty(0, dtype=torch.int32),
                source_head=source,
                source_scale=torch.empty(8),
                weight=torch.empty((4, 1)),
                weight_scale=torch.empty(1),
                token_map=torch.tensor([0]),
                hot_count=1,
                length_scale=3,
            )

        self.assertEqual(len(launch.calls), 1)
        _, args, kwargs = launch.calls[0]
        self.assertIs(args[1], accept_lens)
        self.assertEqual(kwargs["WIDTH"], 6)
        self.assertEqual(kwargs["LENGTH_SCALE"], 3)

    def test_topk_defers_length_scaling_to_plan_kernel(self):
        owner = DraftContextVocab.__new__(DraftContextVocab)
        owner._torch = torch
        owner.source_head = torch.empty((1, 8))
        call = {}

        def capture(ids, accept_lens, width, length_scale=1):
            call.update(
                ids=ids,
                accept_lens=accept_lens,
                width=width,
                length_scale=length_scale,
            )

        owner._update = capture
        topk_ids = torch.arange(24, dtype=torch.int32).reshape(2, 4, 3)
        accept_lens = torch.tensor([1, 2], dtype=torch.int32)

        owner.update_topk(topk_ids, accept_lens)

        self.assertEqual(call["accept_lens"].data_ptr(), accept_lens.data_ptr())
        self.assertTrue(call["accept_lens"].is_contiguous())
        self.assertEqual(call["width"], 12)
        self.assertEqual(call["length_scale"], 3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA kernel exactness test")
    def test_scaled_lengths_match_eager_fifo(self):
        from sglang.kernels.ops.speculative.context_vocab import update_context_vocab

        device = "cuda"
        ids = torch.tensor(
            [[[6, 7, 8], [9, 10, 11]], [[12, 6, 7], [0, 0, 0]]],
            dtype=torch.int32,
            device=device,
        )
        lengths = torch.tensor([2, 1], dtype=torch.int32, device=device)
        resident = torch.full((6,), -1, dtype=torch.int64, device=device)
        cursor = torch.zeros(1, dtype=torch.int64, device=device)
        dirty = torch.zeros(6, dtype=torch.int32, device=device)
        source = torch.arange(16 * 13, device=device, dtype=torch.float32).to(
            torch.float8_e4m3fn
        ).reshape(13, 16).t().contiguous()
        source_scale = torch.arange(1, 14, dtype=torch.float32, device=device)
        weight = torch.empty((16, 7), dtype=source.dtype, device=device)
        weight_scale = torch.empty(7, dtype=torch.float32, device=device)
        token_map = torch.zeros(7, dtype=torch.int64, device=device)

        update_context_vocab(
            ids.reshape(-1),
            lengths,
            6,
            torch.zeros(13, dtype=torch.bool, device=device),
            resident,
            cursor,
            dirty,
            source,
            source_scale,
            weight,
            weight_scale,
            token_map,
            1,
            length_scale=3,
        )
        torch.cuda.synchronize()

        self.assertEqual(resident.tolist(), [12, 6, 7, 9, 10, 11])
        self.assertEqual(
            weight_scale[1:].tolist(),
            source_scale[resident].tolist(),
        )
        self.assertEqual(token_map[1:].tolist(), resident.tolist())

    def test_topk_normalizes_noncontiguous_lengths(self):
        owner = DraftContextVocab.__new__(DraftContextVocab)
        owner._torch = torch
        owner.source_head = torch.empty((1, 8))
        call = {}
        owner._update = lambda ids, lengths, width, length_scale=1: call.update(
            lengths=lengths, width=width, length_scale=length_scale
        )
        topk_ids = torch.arange(24, dtype=torch.int32).reshape(2, 4, 3)
        accept_lens = torch.tensor([1, 9, 2, 9], dtype=torch.int32)[::2]

        owner.update_topk(topk_ids, accept_lens)

        self.assertFalse(accept_lens.is_contiguous())
        self.assertTrue(call["lengths"].is_contiguous())
        self.assertEqual(call["lengths"].tolist(), [1, 2])


if __name__ == "__main__":
    unittest.main()
