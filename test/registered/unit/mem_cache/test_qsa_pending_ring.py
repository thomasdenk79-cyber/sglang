# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SGLang contributors
"""CPU regression test for QSA pending index-key ring sizing.

The ring-width formula and its use are derived from the upstream donor snapshot
of this project (sglang @ 0fd0cd30dc64583aea61b7821a3ca6f771e91ddb):
``get_qsa_pending_ring_size`` in ``sglang/srt/mem_cache/qsa_kv_pool.py``.
"""

from __future__ import annotations


import inspect
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_group_ring_slots,
    build_pending_ring_slots,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
)
from sglang.srt.mem_cache.qsa_kv_pool import (
    QSATokenToKVPool,
    get_qsa_pending_ring_size,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

RATIO = 4


class TestQSAPendingRing(CustomTestCase):
    def test_ring_sizing(self):
        expected = {1: 4, 2: 8, 4: 8, 8: 12, 16: 20}
        self.assertEqual(
            {d: get_qsa_pending_ring_size(RATIO, d) for d in expected}, expected
        )
        for draft in range(1, 33):
            ring = get_qsa_pending_ring_size(RATIO, draft)
            window = max(1, draft)
            self.assertEqual(ring % RATIO, 0)
            self.assertGreaterEqual(ring, RATIO + window - 1)
            self.assertGreaterEqual(ring - RATIO + 1, draft)
        # The old hardcoded ring=RATIO cannot serve any verify window > 1.
        self.assertTrue(all(RATIO - RATIO + 1 < d for d in range(2, 33)))

    def test_pending_slots_collision_free(self):
        ring = get_qsa_pending_ring_size(RATIO, 16)
        draft = 16
        requests = torch.tensor([0, 3, 7], dtype=torch.long)
        for start in range(ring):
            slots = build_pending_ring_slots(
                token_to_batch_idx=torch.ones(draft, dtype=torch.long),
                req_pool_indices=requests,
                sequence_lengths=torch.tensor([0, 100, 100], dtype=torch.long),
                logical_positions=torch.arange(start, start + draft, dtype=torch.long),
                compress_ratio=RATIO,
                ring_size=ring,
                is_extend=False,
            )
            self.assertEqual(int(torch.unique(slots).numel()), draft)
            self.assertGreaterEqual(int(slots.min()), 3 * ring)
            self.assertLess(int(slots.max()), 4 * ring)

        # Negative control: the undersized ring aliases the same window.
        aliased = build_pending_ring_slots(
            token_to_batch_idx=torch.ones(draft, dtype=torch.long),
            req_pool_indices=requests,
            sequence_lengths=torch.tensor([0, 100, 100], dtype=torch.long),
            logical_positions=torch.arange(7, 7 + draft, dtype=torch.long),
            compress_ratio=RATIO,
            ring_size=RATIO,
            is_extend=False,
        )
        self.assertLess(int(torch.unique(aliased).numel()), draft)

    def test_group_ring_readback(self):
        ring = get_qsa_pending_ring_size(RATIO, 16)
        requests = torch.tensor([0, 3, 7], dtype=torch.long)
        for group_end in range(4, 40):
            slots = build_group_ring_slots(
                req_pool_indices=requests,
                group_end_positions=torch.tensor([group_end], dtype=torch.long),
                sequence_ids=torch.ones(1, dtype=torch.long),
                compress_ratio=RATIO,
                ring_size=ring,
            )[0]
            expected = torch.tensor(
                [3 * ring + (p % ring) for p in range(group_end - 3, group_end + 1)]
            )
            self.assertTrue(torch.equal(slots, expected))

    def test_verify_guard_boundary(self):
        backend = SimpleNamespace(
            compress_ratio=RATIO,
            token_to_kv_pool=SimpleNamespace(
                qsa_ring_size=get_qsa_pending_ring_size(RATIO, 16)
            ),
        )
        mode = SimpleNamespace(is_target_verify=lambda: True)
        for draft in (1, 4, 16, 17):
            QwenSparseAttnBackend._require_chain_speculation(
                backend, mode, SimpleNamespace(topk=1, draft_token_num=draft)
            )
        with self.assertRaises(NotImplementedError):
            QwenSparseAttnBackend._require_chain_speculation(
                backend, mode, SimpleNamespace(topk=1, draft_token_num=18)
            )

    def test_struct_and_pool_plumbing(self):
        fields = getattr(QSAIndexerMetadata, "__struct_fields__", None)
        if fields is None:
            fields = getattr(QSAIndexerMetadata, "__annotations__", {})
        self.assertIn("ring_size", fields)
        self.assertIn("qsa_ring_size", inspect.signature(QSATokenToKVPool.__init__).parameters)
        self.assertIn("self.qsa_ring_size", inspect.getsource(QSATokenToKVPool.__init__))


if __name__ == "__main__":
    unittest.main()
