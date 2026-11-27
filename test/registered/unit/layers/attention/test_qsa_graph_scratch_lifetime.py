"""QSA scratch that a CUDA graph was captured with outlives a larger eager batch.

Captured graphs keep raw pointers to the FA2 K/V scratch and to the Cake
(selection, gate, workspace) set. When an eager batch needs more rows the cache
swaps in larger tensors; the captured ones must stay referenced, otherwise graph
replays write into memory the allocator has handed to other tensors (upstream
sglang PR #53163 for the FA2 scratch; the Cake set here is the fork's G-KV port).
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.qsa import cake_decode
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CPU = torch.device("cpu")


def _backend():
    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend._fa2_scratch = {}
    backend._fa2_graph_scratch = {}
    backend._cake_buffers = None
    backend._cake_graph_buffers = {}
    backend._cake_scales = {0: (1.0, 1.0)}
    backend._cuda_graph_max_tokens = 4
    backend.req_to_token_pool = SimpleNamespace(req_to_token=torch.zeros(1, 1, dtype=torch.int32))
    return backend


class TestFa2ScratchLifetime(CustomTestCase):
    def test_graph_scratch_survives_a_larger_eager_request(self):
        backend = _backend()
        args = (2, 8, torch.bfloat16, CPU)
        k_graph, _ = backend._get_fa2_scratch(16, *args, in_graph=True)
        k_eager, _ = backend._get_fa2_scratch(64, *args, in_graph=False)
        self.assertNotEqual(k_graph.data_ptr(), k_eager.data_ptr())
        kept = backend._fa2_graph_scratch[k_graph.data_ptr()]
        self.assertEqual(kept[0].data_ptr(), k_graph.data_ptr())
        self.assertEqual(kept[0].shape[0], 16)

    def test_eager_only_scratch_is_not_pinned(self):
        backend = _backend()
        args = (2, 8, torch.bfloat16, CPU)
        backend._get_fa2_scratch(16, *args, in_graph=False)
        backend._get_fa2_scratch(64, *args, in_graph=False)
        self.assertEqual(backend._fa2_graph_scratch, {})


class TestCakeBufferLifetime(CustomTestCase):
    def _decode(self, backend, rows, in_graph):
        q = torch.zeros(rows, 4, 256, dtype=torch.bfloat16)
        k = torch.zeros(8, 2, 128, dtype=torch.uint8)
        metadata = SimpleNamespace(
            is_cuda_graph=in_graph,
            row_req_pool_indices=torch.zeros(rows, dtype=torch.int32),
            sequence_lengths=torch.full((rows,), 8, dtype=torch.int32),
        )
        topk = torch.zeros(rows, 2, dtype=torch.int32)
        layer = SimpleNamespace(scaling=256**-0.5, layer_id=0)
        scales = (torch.zeros(1), torch.zeros(1), torch.ones(1), torch.ones(1))
        with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
             mock.patch.object(cake_decode, "require_cake"), \
             mock.patch.object(cake_decode, "workspace_bytes", return_value=1024), \
             mock.patch.object(cake_decode, "cake_nvfp4_decode",
                               side_effect=lambda q, *a, **kw: torch.zeros_like(q)):
            backend._forward_nvfp4_cake_decode(q, layer, None, metadata, topk, k, k, scales)
        return backend._cake_buffers

    def test_graph_cake_set_survives_a_larger_eager_batch(self):
        backend = _backend()
        captured = self._decode(backend, rows=4, in_graph=True)
        grown = self._decode(backend, rows=12, in_graph=False)
        self.assertNotEqual(captured[2].data_ptr(), grown[2].data_ptr())
        self.assertIs(backend._cake_graph_buffers[captured[2].data_ptr()], captured)
        self.assertNotIn(grown[2].data_ptr(), backend._cake_graph_buffers)


if __name__ == "__main__":
    unittest.main()
