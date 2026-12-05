import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.kernels import gdn_triton
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestGDNCompileStateWrites(unittest.TestCase):
    def test_custom_ops_declare_pool_mutations(self):
        packed = str(torch.ops.sglang.gdn_packed_decode.default._schema)
        conv = str(torch.ops.sglang.gdn_causal_conv1d_update_decode.default._schema)
        self.assertIn("Tensor(a6!)initial_state", packed.replace(" ", ""))
        self.assertIn("Tensor(a7!)out", packed.replace(" ", ""))
        self.assertIn("Tensor(a1!)conv_state", conv.replace(" ", ""))

    def test_packed_decode_uses_custom_op_while_compiling(self):
        compiled_op = Mock()
        eager = Mock()
        kernel = TritonGDNKernel()
        mixed = torch.zeros(2, 8)
        state = torch.zeros(4, 2, 2, 2)
        out_args = {
            "mixed_qkv": mixed,
            "a": torch.zeros(2, 2),
            "b": torch.zeros(2, 2),
            "A_log": torch.zeros(2),
            "dt_bias": torch.zeros(2),
            "scale": 1.0,
            "ssm_states": state,
            "cache_indices": torch.tensor([0, 1]),
            "num_v_heads": 2,
            "head_v_dim": 2,
        }
        with (
            patch.object(torch.compiler, "is_compiling", return_value=True),
            patch.object(gdn_triton, "_gdn_packed_decode_op", compiled_op),
            patch.object(gdn_triton, "_gdn_packed_decode", eager),
        ):
            result = kernel.packed_decode(**out_args)
        compiled_op.assert_called_once()
        eager.assert_not_called()
        self.assertIs(
            compiled_op.call_args.kwargs["initial_state"], out_args["ssm_states"]
        )
        self.assertEqual(tuple(result.shape), (1, 2, 2, 2))

    def test_decode_conv_uses_custom_op_while_compiling(self):
        layer_cache = SimpleNamespace(
            conv=[torch.zeros(4, 6, 3)],
            temporal=torch.zeros(4, 1, 2, 2),
            replayssm_d=None,
            replayssm_k=None,
            replayssm_g=None,
        )
        backend = object.__new__(GDNAttnBackend)
        backend.req_to_token_pool = SimpleNamespace(
            mamba2_layer_cache=lambda _layer_id: layer_cache
        )
        backend.forward_metadata = ForwardMetadata(
            query_start_loc=torch.tensor([0, 2]),
            mamba_cache_indices=torch.tensor([0, 1]),
        )
        marker = RuntimeError("conv custom op selected")
        compiled_op = Mock(side_effect=marker)
        eager = Mock()
        layer = SimpleNamespace(
            layer_id=0,
            conv_weights=torch.zeros(6, 4),
            bias=None,
            activation="silu",
        )
        batch = SimpleNamespace(batch_size=2)
        with (
            patch.object(torch.compiler, "is_compiling", return_value=True),
            patch.object(gdn_backend, "_gdn_causal_conv1d_update_decode_op", compiled_op),
            patch.object(gdn_backend, "causal_conv1d_update", eager),
            self.assertRaisesRegex(RuntimeError, "conv custom op selected"),
        ):
            backend.forward_decode(
                layer, batch, torch.zeros(2, 6), torch.zeros(2, 2), torch.zeros(2, 2)
            )
        compiled_op.assert_called_once()
        eager.assert_not_called()

    def test_v3_mha_kv_pool_allocations_do_not_alias(self):
        pool = MHATokenToKVPool(
            size=8,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
        )
        self.assertFalse(hasattr(pool, "_kv_fused"))
        self.assertNotEqual(
            pool.k_buffer[0].untyped_storage().data_ptr(),
            pool.v_buffer[0].untyped_storage().data_ptr(),
        )


if __name__ == "__main__":
    unittest.main()
