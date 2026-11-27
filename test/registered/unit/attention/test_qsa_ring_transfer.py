"""QSA pending ring: transfer-descriptor stride and the legacy ring-width fallback.

A request owns ``qsa_ring_size`` pending rows (wider than the compression ratio
once the verify window exceeds it). Disaggregated transfer must export that
stride, not one compression-ratio page, and metadata without a ring width must
behave like the pre-ring layout (ring == ratio) instead of dividing by zero.
"""

import unittest

import torch

from sglang.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_pending_ring_slots,
)
from sglang.srt.mem_cache.qsa_kv_pool import (
    QSATokenToKVPool,
    get_qsa_pending_ring_size,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

RATIO = 4
RING = get_qsa_pending_ring_size(RATIO, 16)  # 20


def _pool(ring, requests=3, row_words=4):
    pool = object.__new__(QSATokenToKVPool)
    pool.qsa_ring_size = ring
    pool.qsa_compress_ratio = RATIO
    pool.full_attention_layer_id_mapping = {0: 0}
    rows = ring * requests
    keys = torch.arange(rows * row_words, dtype=torch.int32).view(rows, row_words)
    pool.qsa_key_state_buffer_pool = [keys]
    pool.qsa_rope_position_buffer = keys.clone()
    return pool


class TestQsaPendingTransferStride(CustomTestCase):
    def test_stride_is_one_ring_per_request(self):
        for ring in (RING, RATIO, 32):
            pool = _pool(ring)
            _, sizes, strides = pool.get_qsa_pending_state_buf_infos()
            row = pool.qsa_key_state_buffer_pool[0][0].nbytes
            self.assertEqual(strides, [row * ring] * 2, f"ring={ring}")
            self.assertEqual(sizes, [row * ring * 3] * 2)

    def test_descriptor_selects_the_requests_own_rows(self):
        # Rebuild request 1's rows from the descriptor alone, as a transfer engine does.
        pool = _pool(RING)
        _, _, strides = pool.get_qsa_pending_state_buf_infos()
        flat = pool.qsa_key_state_buffer_pool[0].view(torch.uint8).view(-1)
        row = pool.qsa_key_state_buffer_pool[0][0].nbytes
        request = 1
        got = flat[request * strides[0] : (request + 1) * strides[0]].view(torch.int32)
        want = pool.qsa_key_state_buffer_pool[0][request * RING : (request + 1) * RING]
        self.assertEqual(got.numel() * 4, RING * row)
        self.assertTrue(torch.equal(got.view(RING, -1), want))

    def test_layer_without_qsa_exports_nothing(self):
        pool = _pool(RING)
        pool.full_attention_layer_id_mapping = {}
        self.assertEqual(pool.get_qsa_pending_state_buf_infos(), ([], [], []))


class TestQsaRingSlotHelpers(CustomTestCase):
    def _pending(self, ring, is_extend, lengths=32):
        return build_pending_ring_slots(
            token_to_batch_idx=torch.arange(4, dtype=torch.int32),
            req_pool_indices=torch.tensor([1, 1, 2, 3], dtype=torch.int32),
            sequence_lengths=torch.full((4,), lengths, dtype=torch.int32),
            logical_positions=torch.tensor([29, 30, 33, 41], dtype=torch.int64),
            compress_ratio=RATIO,
            ring_size=ring,
            is_extend=is_extend,
        )

    def test_wide_ring_slots(self):
        slots = self._pending(RING, is_extend=False).tolist()
        self.assertEqual(slots, [1 * 20 + 9, 1 * 20 + 10, 2 * 20 + 13, 3 * 20 + 1])

    def test_missing_ring_width_falls_back_to_the_ratio(self):
        for is_extend in (False, True):
            legacy = self._pending(0, is_extend=is_extend)
            explicit = self._pending(RATIO, is_extend=is_extend)
            self.assertTrue(torch.equal(legacy, explicit), f"is_extend={is_extend}")

    def test_extend_dump_rows_use_the_ring_not_the_request(self):
        # Length 40: positions below 40 are complete groups and dump into [0, ring).
        slots = self._pending(RING, is_extend=True, lengths=40).tolist()
        self.assertEqual(slots[:2], [29 % 20, 30 % 20])
        self.assertEqual(slots[3], 3 * 20 + 41 % 20)

    def test_group_slots_wide_and_legacy(self):
        def group(ring):
            return build_group_ring_slots(
                req_pool_indices=torch.tensor([2], dtype=torch.int32),
                group_end_positions=torch.tensor([23], dtype=torch.int64),
                sequence_ids=torch.tensor([0]),
                compress_ratio=RATIO,
                ring_size=ring,
            ).tolist()

        self.assertEqual(group(RING), [[2 * 20 + p for p in (0, 1, 2, 3)]])
        self.assertEqual(group(0), group(RATIO))
        self.assertEqual(group(RATIO), [[2 * 4 + p for p in (0, 1, 2, 3)]])


if __name__ == "__main__":
    unittest.main()
