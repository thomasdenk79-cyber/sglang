"""CPU unit tests for QSA Triton decode precedence and fail-closed Cake loading."""

import types
import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa import cake_decode
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    UnquantizedKVCacheMethod,
)


def _fake_plain_pool(dtype=torch.float8_e4m3fn):
    pool = object.__new__(MHATokenToKVPool)
    pool.quant_method = UnquantizedKVCacheMethod()
    pool.dtype = dtype
    return pool


class _FakeRunner:
    def __init__(self, pool):
        self.token_to_kv_pool = pool
        self.req_to_token_pool = None
        self.device = torch.device("cpu")
        self.model_config = None


class TestQSATritonPrecedenceAndCakeFailClosed(unittest.TestCase):
    def test_triton_decode_disables_fused_kv_pool_in_init(self):
        pool = _fake_plain_pool(torch.float8_e4m3fn)
        runner = _FakeRunner(pool)

        with envs.SGLANG_OPT_TRITON_DECODE_ATTN.override(True):
            backend = QwenSparseAttnBackend(runner)
        self.assertTrue(backend._triton_decode_attn)
        self.assertFalse(backend._fused_kv_pool_eligible)

        with envs.SGLANG_OPT_TRITON_DECODE_ATTN.override(False):
            backend_off = QwenSparseAttnBackend(runner)
        self.assertFalse(backend_off._triton_decode_attn)
        self.assertTrue(backend_off._fused_kv_pool_eligible)

    def test_triton_decode_blocks_try_fused_kv_attention_defense_in_depth(self):
        backend = QwenSparseAttnBackend()
        backend._triton_decode_attn = True
        backend._fused_kv_pool_eligible = True
        q = mock.Mock(is_cuda=True)
        kv = mock.Mock()
        with mock.patch(
            "sglang.srt.layers.attention.qwen_sparse_attn_backend._resolve_trtllm_sparse_decode"
        ) as resolve:
            out = backend._try_fused_kv_attention(q, kv, kv, None, None, None)
        self.assertIsNone(out)
        resolve.assert_not_called()

    def test_late_pool_binding_preserves_triton_precedence(self):
        pool = _fake_plain_pool(torch.bfloat16)
        runner = _FakeRunner(None)
        with envs.SGLANG_OPT_TRITON_DECODE_ATTN.override(True):
            backend = QwenSparseAttnBackend(runner)
        runner.token_to_kv_pool = pool
        # _capture_cuda_graph_metadata binds token_to_kv_pool then checks
        # _graph_seq_lens (None -> raises RuntimeError after setting eligibility).
        with self.assertRaises(RuntimeError):
            backend._capture_cuda_graph_metadata(
                bs=1,
                num_tokens=1,
                req_pool_indices=None,
                seq_lens=None,
                forward_mode=None,
                spec_info=None,
            )
        self.assertFalse(backend._fused_kv_pool_eligible)

    def test_cake_fail_closed_on_nvfp4_pool_in_init(self):
        runner = _FakeRunner(object())
        with (
            envs.SGLANG_QSA_NVFP4_DECODE.override("cake"),
            mock.patch(
                "sglang.srt.layers.attention.qwen_sparse_attn_backend._qsa_nvfp4_quant_method",
                return_value=object(),
            ),
            mock.patch.object(cake_decode, "load_cake", return_value=None),
            mock.patch.object(cake_decode, "load_error", return_value="missing .so"),
        ):
            with self.assertRaisesRegex(RuntimeError, "missing .so"):
                QwenSparseAttnBackend(runner)

    def test_cake_does_not_fail_on_non_nvfp4_pool_or_when_unset(self):
        runner = _FakeRunner(_fake_plain_pool(torch.float8_e4m3fn))
        with (
            envs.SGLANG_QSA_NVFP4_DECODE.override("cake"),
            mock.patch.object(cake_decode, "load_cake", return_value=None),
        ):
            backend = QwenSparseAttnBackend(runner)
        self.assertTrue(backend._nvfp4_cake)

        with (
            envs.SGLANG_QSA_NVFP4_DECODE.override(""),
            mock.patch(
                "sglang.srt.layers.attention.qwen_sparse_attn_backend._qsa_nvfp4_quant_method",
                return_value=object(),
            ),
            mock.patch.object(cake_decode, "load_cake", return_value=None),
        ):
            backend_off = QwenSparseAttnBackend(_FakeRunner(object()))
        self.assertFalse(backend_off._nvfp4_cake)

    def test_cake_forward_fails_closed_when_unloadable_and_skips_only_bad_shape(self):
        backend = QwenSparseAttnBackend()
        q = torch.zeros(1, 16, 256, dtype=torch.bfloat16)
        k_buf = torch.zeros(4, 2, 128, dtype=torch.uint8)
        layer = types.SimpleNamespace(layer_id=0, scaling=256**-0.5)
        topk = torch.zeros(1, 8, dtype=torch.int32)

        with (
            mock.patch.object(cake_decode, "load_cake", return_value=None),
            mock.patch.object(cake_decode, "load_error", return_value="ImportError: nope"),
        ):
            with self.assertRaisesRegex(RuntimeError, "ImportError: nope"):
                backend._forward_nvfp4_cake_decode(
                    q, layer, None, None, topk, k_buf, k_buf, None
                )

        # Once loadable, an unsupported shape (e.g. fp16 q) still falls back cleanly.
        q_fp16 = torch.zeros(1, 16, 256, dtype=torch.float16)
        with mock.patch.object(cake_decode, "load_cake", return_value=object()):
            out = backend._forward_nvfp4_cake_decode(
                q_fp16, layer, None, None, topk, k_buf, k_buf, None
            )
        self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main()
