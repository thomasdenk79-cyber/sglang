"""The QSA pending index-key ring is sized for the widest verify window.

A ring of exactly ``compress_ratio`` slots aliases tokens of one verify
forward once ``speculative_num_draft_tokens`` exceeds the ratio, so target
verify CUDA graph capture rejected chain windows wider than the ratio.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_pending_ring_slots,
)
from sglang.srt.mem_cache.qsa_kv_pool import get_qsa_pending_ring_size
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Mode:
    def is_target_verify(self):
        return True


class TestQSAPendingRing(CustomTestCase):
    def test_ring_size(self):
        self.assertEqual(get_qsa_pending_ring_size(4, 1), 4)
        self.assertEqual(get_qsa_pending_ring_size(4, 4), 8)
        self.assertEqual(get_qsa_pending_ring_size(4, 16), 20)
        for ratio in (2, 4, 8):
            for window in range(2, 33):
                ring = get_qsa_pending_ring_size(ratio, window)
                self.assertEqual(ring % ratio, 0)
                self.assertGreaterEqual(ring, ratio + window - 1)

    def test_verify_window_does_not_alias(self):
        ratio, window = 4, 16
        ring = get_qsa_pending_ring_size(ratio, window)
        for start in range(0, 3 * ratio):
            positions = torch.arange(start, start + window)
            slots = build_pending_ring_slots(
                token_to_batch_idx=torch.zeros(window, dtype=torch.int32),
                req_pool_indices=torch.tensor([3]),
                sequence_lengths=torch.tensor([start + window]),
                logical_positions=positions,
                compress_ratio=ratio,
                ring_size=ring,
                is_extend=False,
            )
            self.assertEqual(slots.unique().numel(), window)
            # The oldest group a window can complete keeps distinct slots
            # from every token written later in the same forward.
            first_end = ((start // ratio) + 1) * ratio - 1
            members = build_group_ring_slots(
                req_pool_indices=torch.tensor([3]),
                group_end_positions=torch.tensor([first_end]),
                sequence_ids=torch.tensor([0]),
                compress_ratio=ratio,
                ring_size=ring,
            )[0]
            later = slots[positions > first_end]
            self.assertFalse(torch.isin(members, later).any())

    def test_verify_capture_guard_accepts_ring_window(self):
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )

        guard = QwenSparseAttnBackend._require_chain_speculation
        spec = SimpleNamespace(topk=1, draft_token_num=16)
        pool = SimpleNamespace(qsa_ring_size=get_qsa_pending_ring_size(4, 16))
        guard(SimpleNamespace(compress_ratio=4, token_to_kv_pool=pool), _Mode(), spec)
        narrow = SimpleNamespace(qsa_ring_size=4)
        with self.assertRaises(NotImplementedError):
            guard(
                SimpleNamespace(compress_ratio=4, token_to_kv_pool=narrow),
                _Mode(),
                spec,
            )


if __name__ == "__main__":
    unittest.main()
