import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import triton_backend
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4MXBlock16KVCacheMethod,
)
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    MiniMaxSparseKVPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestKVPoolVHeadDimNoDequant(unittest.TestCase):
    def test_hybrid_fp4_pool_reports_width_without_buffer_read(self):
        quant_method = FP4MXBlock16KVCacheMethod()
        pool = HybridLinearKVPool(
            size=16,
            dtype=torch.bfloat16,
            page_size=1,
            head_num=2,
            head_dim=256,
            full_attention_layer_ids=[3, 7],
            device="cpu",
            mamba_pool=None,
            enable_memory_saver=False,
            quant_method=quant_method,
        )
        with patch.object(
            quant_method,
            "dequantize_kv_tensor",
            side_effect=AssertionError("must not dequantize KV pool"),
        ):
            self.assertEqual(pool.get_v_head_dim(), 256)

    def test_composite_and_mla_pools_skip_buffer_reads(self):
        mla_hybrid = HybridLinearKVPool(
            size=16,
            dtype=torch.bfloat16,
            page_size=1,
            head_num=1,
            head_dim=576,
            full_attention_layer_ids=[3],
            device="cpu",
            mamba_pool=None,
            enable_memory_saver=False,
            use_mla=True,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
        swa_pool = SWAKVPool(
            size=16,
            size_swa=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=128,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device="cpu",
            enable_memory_saver=False,
        )
        minimax_pool = MiniMaxSparseKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=128,
            idx_head_dim=64,
            dense_layer_ids=[0],
            sparse_layer_ids=[1],
            device="cpu",
            enable_memory_saver=False,
            start_layer=0,
            end_layer=2,
        )
        for pool, child_name in (
            (mla_hybrid, "full_kv_pool"),
            (swa_pool, "full_kv_pool"),
            (minimax_pool, "main_pool"),
        ):
            with patch.object(
                getattr(pool, child_name),
                "get_value_buffer",
                side_effect=AssertionError("must not call get_value_buffer"),
            ):
                self.assertEqual(pool.get_v_head_dim(), 512 if pool is mla_hybrid else 128)

    def test_zero_layer_pools_report_width_without_buffer_reads(self):
        mha = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=128,
            layer_num=0,
            device="cpu",
            enable_memory_saver=False,
        )
        mla = MLATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=0,
            device="cpu",
            enable_memory_saver=False,
        )
        self.assertEqual(mha.get_v_head_dim(), 128)
        self.assertEqual(mla.get_v_head_dim(), 512)

    def test_triton_width_lookup_prefers_pool_metadata(self):
        pool = SimpleNamespace(
            start_layer=3,
            layers_mapping={3: (0, True)},
            swa_kv_pool=SimpleNamespace(get_v_head_dim=lambda: 128),
            full_kv_pool=SimpleNamespace(get_v_head_dim=lambda: 256),
        )
        runner = SimpleNamespace(
            token_to_kv_pool=pool,
            model_config=SimpleNamespace(v_head_dim=256, swa_v_head_dim=256),
        )
        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.sliding_window_size = 128
        with patch.object(triton_backend, "mambaish_config", return_value=None):
            self.assertEqual(backend._value_widths(runner), (128, ()))


if __name__ == "__main__":
    unittest.main()
