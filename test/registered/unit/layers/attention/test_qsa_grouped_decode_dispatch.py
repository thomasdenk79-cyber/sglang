"""Grouped QSA decode-MQA dispatch and parity.

A wrong dispatch is not an error but silently scoring a request against another
request's compressed pages, so rows may share one tile only when they lie inside
one request's uniform target-verify window. T1 verifies with an adaptive width
(up to 16 draft tokens); every width with a supported divisor is grouped and the
rest keep the per-row scorer. The CUDA test pins bit-exact logits and top-k
indices of the grouped kernel against the per-row kernel.
"""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.qsa import mqa
from sglang.srt.layers.attention.qsa.mqa import grouped_decode_rows
from sglang.srt.layers.attention.qsa.qsa_indexer import _grouped_verify_rows
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_ON = {"QWEN_A_MQA_DEC_GRP": "1"}


def _batch(draft_token_num, topk=1, ragged=None, with_spec_info=True):
    spec_info = (
        None
        if not with_spec_info
        else SimpleNamespace(
            draft_token_num=draft_token_num, topk=topk, ragged_verify_layout=ragged
        )
    )
    return SimpleNamespace(spec_info=spec_info)


class TestGroupedDispatch(unittest.TestCase):
    def test_verify_rows_follow_the_adaptive_width(self):
        self.assertEqual(_grouped_verify_rows(True, _batch(4), 24), 4)
        self.assertEqual(_grouped_verify_rows(True, _batch(8), 64), 8)
        self.assertEqual(_grouped_verify_rows(True, _batch(16), 128), 16)
        self.assertEqual(_grouped_verify_rows(True, _batch(12), 96), 4)
        for width in (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15):
            self.assertEqual(_grouped_verify_rows(True, _batch(width), 8 * width), 1)

    def test_verify_rows_refuse_other_layouts(self):
        self.assertEqual(_grouped_verify_rows(True, _batch(4, topk=2), 24), 1)
        self.assertEqual(_grouped_verify_rows(True, _batch(4, ragged=object()), 24), 1)
        self.assertEqual(
            _grouped_verify_rows(True, _batch(4, with_spec_info=False), 24), 1
        )
        self.assertEqual(_grouped_verify_rows(True, _batch(4), 26), 1)
        self.assertEqual(_grouped_verify_rows(True, _batch(16), 24), 1)
        self.assertEqual(_grouped_verify_rows(True, _batch(4), 0), 1)
        self.assertEqual(_grouped_verify_rows(False, _batch(4), 24), 1)
        self.assertEqual(
            _grouped_verify_rows(True, SimpleNamespace(spec_info=object()), 24), 1
        )

    def test_kernel_gate(self):
        with mock.patch.dict(os.environ, _ON):
            self.assertEqual(grouped_decode_rows(24, 8, 4, 4), 4)
            self.assertEqual(grouped_decode_rows(128, 8, 4, 16), 16)
            self.assertEqual(grouped_decode_rows(64, 8, 8, 8), 8)
            # Q tile wider than 64 columns, unpackable N, too few heads, ragged.
            self.assertEqual(grouped_decode_rows(128, 8, 8, 16), 1)
            self.assertEqual(grouped_decode_rows(24, 8, 1, 4), 1)
            self.assertEqual(grouped_decode_rows(24, 2, 4, 4), 1)
            self.assertEqual(grouped_decode_rows(24, 8, 4, 1), 1)
            self.assertEqual(grouped_decode_rows(24, 8, 4, 2), 1)
            self.assertEqual(grouped_decode_rows(25, 8, 4, 4), 1)
        with mock.patch.dict(os.environ, {"QWEN_A_MQA_DEC_GRP": "0"}):
            self.assertEqual(grouped_decode_rows(24, 8, 4, 4), 1)


def _verify_inputs(width, num_reqs, score_heads, heads_in, page_size, pad_reqs, seed):
    """Target-verify rows [request, draft]: every row of a request carries the
    request's page ids, lengths grow by one per draft row, trailing graph-padding
    requests have zero length."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = num_reqs + pad_reqs
    rows = total * width
    num_pages = 96
    max_pages = 24
    q = torch.zeros(rows, heads_in, 128, dtype=torch.bfloat16)
    q[:, :score_heads] = torch.randn(rows, score_heads, 128, generator=gen).to(
        torch.bfloat16
    )
    k_cache = torch.randn(num_pages, page_size, 1, 128, generator=gen).to(
        torch.bfloat16
    )
    page_table = torch.zeros(rows, max_pages, dtype=torch.int32)
    lens = torch.zeros(rows, dtype=torch.int32)
    for req in range(num_reqs):
        pages = torch.randperm(num_pages, generator=gen)[:max_pages].to(torch.int32)
        # Start lengths straddle 64-key group and page boundaries.
        base = int(torch.randint(1, max_pages * page_size - width, (1,), generator=gen))
        for d in range(width):
            row = req * width + d
            page_table[row] = pages
            lens[row] = base + d
    max_model_len = max_pages * page_size
    return q, k_cache, page_table, lens, max_model_len


@unittest.skipUnless(
    torch.cuda.is_available() and mqa.HAS_TILELANG, "needs CUDA and TileLang"
)
class TestGroupedDecodeParity(unittest.TestCase):
    def _check(self, width, score_heads, heads_in, page_size, num_reqs, pad_reqs, seed):
        q, k, table, lens, max_len = (
            t.cuda() if torch.is_tensor(t) else t
            for t in _verify_inputs(
                width, num_reqs, score_heads, heads_in, page_size, pad_reqs, seed
            )
        )
        group = _grouped_verify_rows(True, _batch(width), q.shape[0])
        self.assertGreater(group, 1)
        with mock.patch.dict(os.environ, _ON):
            self.assertEqual(
                grouped_decode_rows(q.shape[0], heads_in, score_heads, group), group
            )
            grouped = mqa.qsa_mqa_decode(
                q, k, table, lens, max_len, group_rows=group, score_heads=score_heads
            )
        reference = mqa.qsa_mqa_decode(
            q[:, :score_heads].contiguous(), k, table, lens, max_len
        )
        padded_reference = mqa.qsa_mqa_decode(q, k, table, lens, max_len)
        torch.cuda.synchronize()
        msg = f"W={width} heads={score_heads} page={page_size} group={group}"
        self.assertTrue(torch.equal(reference, padded_reference), msg)
        self.assertTrue(torch.equal(grouped, reference), msg)
        topk = min(64, max_len)
        ref_vals, ref_idx = reference.topk(topk, dim=-1)
        got_vals, got_idx = grouped.topk(topk, dim=-1)
        self.assertTrue(torch.equal(ref_vals, got_vals), msg)
        self.assertTrue(torch.equal(ref_idx, got_idx), msg)
        # Padding rows stay fully masked.
        self.assertTrue(torch.isneginf(grouped[num_reqs * width :]).all(), msg)

    def test_flash_next_shapes(self):
        # Flash-Next: 4 index heads padded to 8, 16-key compressed pages.
        for seed, width in enumerate((4, 8, 12, 16)):
            for num_reqs, pad in ((1, 0), (8, 0), (6, 2)):
                self._check(width, 4, 8, 16, num_reqs, pad, seed)

    def test_other_geometries(self):
        self._check(4, 8, 8, 16, 5, 1, 11)
        self._check(8, 8, 8, 64, 3, 0, 12)
        self._check(16, 4, 8, 32, 4, 0, 13)
        self._check(4, 2, 8, 8, 3, 1, 14)


if __name__ == "__main__":
    unittest.main()
