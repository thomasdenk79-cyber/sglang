"""CPU unit test: QSA graph page-table writers must round the row's page
starts up (ceiling), so a valid partial last page is never dropped.

Regression for the floor clamp left by the page-table sizing of the graph
page table: both writers clamp against the physical req_to_token row width,
so a row whose width is not a full-page multiple still has one real page
start in its trailing partial page. The Triton graph kernels are CUDA-only
(GPU-pending; covered by test_qsa_graph_metadata_kernels_match_legacy_host_path
in test/registered/kernels/ops/attention/qsa/test_qsa.py); this file pins
the host replay writer's behaviour and the kernels' page-count formula.
"""

import inspect
import unittest

import torch

from sglang.srt.layers.attention.qsa import graph_metadata as gm
from sglang.srt.layers.attention.qsa.metadata import QSAIndexerMetadata
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend


class _Pool:
    qsa_compress_ratio = 4
    # compressed slots per full-KV page (page 64 tokens / ratio 4)
    qsa_compressed_page_size = 16
    qsa_block_topk = 512


class TestQSAGraphPageCeiling(unittest.TestCase):
    def test_host_writer_writes_partial_last_page(self):
        """Host replay refresh on a row of 140 tokens (2 full pages + a
        partial page starting at column 128) must write all
        ceil(140/64) = 3 page starts; the floor clamp stopped at 2 and
        silently dropped the trailing page. Entries past the row width stay
        sentinel: the ceiling read clamps at the row, never past it."""
        ratio, full_page = 4, 64
        row_tokens = 140
        max_pages = 4  # table wider than the row so the tail must stay sentinel
        num_rows = 2
        sentinel = -7

        backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
        # Page-aligned token table: request r's token i lives in full page
        # (r * 2 * max_pages + i // full_page) at offset i % full_page, so
        # the page id at column c * full_page is r * 2 * max_pages + c.
        rows = torch.arange(num_rows, dtype=torch.int32)[:, None]
        cols = torch.arange(row_tokens, dtype=torch.int32)[None, :]
        backend.req_to_token = (
            (rows * (2 * max_pages) + cols // full_page) * full_page
            + cols % full_page
        ).contiguous()

        indexer = QSAIndexerMetadata(
            sequence_lengths=torch.tensor([130, 140], dtype=torch.int32),
            token_to_batch_idx=torch.arange(num_rows, dtype=torch.int32),
            token_slot_table=torch.zeros((num_rows, 1), dtype=torch.int32),
            out_cache_loc=torch.zeros(num_rows, dtype=torch.int64),
            token_to_kv_pool=_Pool(),
            compress_ratio=ratio,
            block_topk=512,
            ring_size=8,
            req_pool_indices=torch.arange(num_rows, dtype=torch.int32),
            is_cuda_graph=True,
            graph_write_locs=torch.zeros(num_rows, dtype=torch.int32),
            graph_compressed_page_table=torch.full(
                (num_rows, max_pages), sentinel, dtype=torch.int32
            ),
            graph_compressed_lengths=torch.zeros(num_rows, dtype=torch.int32),
            graph_prefix_lengths=torch.zeros(num_rows, dtype=torch.int32),
            decode_logical_positions=torch.zeros(num_rows, dtype=torch.int32),
            pending_ring_slots=torch.zeros(num_rows, dtype=torch.int64),
            graph_ring_group_locs=torch.zeros((num_rows, ratio), dtype=torch.int32),
        )
        backend._update_qsa_cuda_graph_metadata(
            indexer, torch.arange(num_rows, dtype=torch.int32)
        )

        expected = torch.tensor(
            [
                [0, 1, 2, sentinel],
                [2 * max_pages, 2 * max_pages + 1, 2 * max_pages + 2, sentinel],
            ],
            dtype=torch.int32,
        )
        self.assertTrue(
            torch.equal(indexer.graph_compressed_page_table, expected),
            indexer.graph_compressed_page_table,
        )

    def test_graph_kernels_count_page_starts_with_ceiling(self):
        """The CUDA-only graph kernels must count the row's page starts with
        the same ceiling as the host writer (floor would drop a valid
        partial last page)."""
        source = inspect.getsource(gm)
        self.assertEqual(
            source.count("(req_to_token_row_stride + FULL_PAGE - 1) // FULL_PAGE"),
            2,
            "both graph-metadata kernels must use the ceiling page count",
        )
        for kernel in (
            gm._qsa_graph_row_metadata_kernel,
            gm._qsa_draft_steps_metadata_kernel,
        ):
            self.assertIn("row_width_pages", inspect.getsource(kernel.fn))


if __name__ == "__main__":
    unittest.main()
