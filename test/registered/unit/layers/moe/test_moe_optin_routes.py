import os
import subprocess
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch


class MoeOptInRoutesTest(unittest.TestCase):
    def test_default_imports_keep_optin_producers_lazy(self):
        code = """
import sys
from sglang.srt.layers.moe import topk
from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass
assert topk._router_fast_topk is False
assert 'sglang.kernels.ops.moe.moe_router_softmax_fast' not in sys.modules
assert 'sglang.srt.layers.moe.prune_singleton' not in sys.modules
assert flashinfer_cutlass._DONOR_SM120_SWIGLU is False
print('lazy-optin-ok')
"""
        env = {
            key: value
            for key, value in os.environ.items()
            if key
            not in (
                "SGLANG_ROUTER_FAST_TOPK",
                "SGLANG_MOE_PRUNE_SINGLETON_TAU",
                "SGLANG_DONOR_SM120_SWIGLU",
            )
        }
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("lazy-optin-ok", result.stdout)

    def test_packed_router_fallback_uses_stock_fused_gate(self):
        from sglang.srt.layers.moe import topk

        expected_weights = torch.tensor([[0.75, 0.25]], dtype=torch.float32)
        expected_ids = torch.tensor([[1, 0]], dtype=torch.int32)
        fast = ModuleType("sglang.kernels.ops.moe.moe_router_softmax_fast")
        fast.covered = mock.Mock(return_value=False)
        fast.route_softmax_fast = mock.Mock()
        fused = ModuleType("sglang.kernels.ops.moe.moe_fused_gate")
        fused.moe_fused_gate = mock.Mock(return_value=(expected_weights, expected_ids))

        hidden_states = torch.empty((1, 4), dtype=torch.bfloat16)
        gating_output = torch.empty((1, 4), dtype=torch.bfloat16)
        with (
            mock.patch.object(topk, "_router_fast_topk", True),
            mock.patch.object(topk, "_is_cuda", True),
            mock.patch.object(topk, "_use_aiter", False),
            mock.patch.object(
                topk, "_use_rocm_triton_softmax_topk", return_value=False
            ),
            mock.patch.dict(
                sys.modules,
                {
                    fast.__name__: fast,
                    fused.__name__: fused,
                },
            ),
        ):
            weights, ids = topk.fused_topk(hidden_states, gating_output, 2, True)

        self.assertIs(weights, expected_weights)
        self.assertIs(ids, expected_ids)
        fast.covered.assert_called_once()
        fast.route_softmax_fast.assert_not_called()
        fused.moe_fused_gate.assert_called_once()

    def test_expert_tier_missing_oea_producer_is_treated_as_disarmed(self):
        from sglang.srt.layers.moe.expert_tier import integration

        class QuantMethod:
            draft_moe_gemv = None

        class Backend:
            def is_flashinfer_cutlass(self):
                return True

        layer = SimpleNamespace(
            quant_method=QuantMethod(),
            moe_tp_size=1,
            moe_ep_size=1,
            num_fused_shared_experts=0,
            inference_moe_w13_interleaved=False,
        )
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_EXPERT_TIER_K": "1",
                "SGLANG_EXPERT_TIER_SOURCE": "mmap",
            },
        ):
            integration.validate_layer(
                layer,
                backend=Backend(),
                method_type=QuantMethod,
                in_prologue=False,
            )

    def test_singleton_prune_enablement_calls_only_when_enabled(self):
        from sglang.srt.layers.moe import prune_singleton

        ids = torch.tensor([[0, 1]], dtype=torch.int32)
        weights = torch.tensor([[0.9, 0.1]], dtype=torch.float32)
        with (
            mock.patch.object(prune_singleton, "ENABLED", False),
            mock.patch.object(prune_singleton, "prune_singleton_routes_") as run,
        ):
            prune_singleton.maybe_prune_singleton_routes(ids, weights)
            run.assert_not_called()
        with (
            mock.patch.object(prune_singleton, "ENABLED", True),
            mock.patch.object(prune_singleton, "prune_singleton_routes_") as run,
        ):
            prune_singleton.maybe_prune_singleton_routes(ids, weights)
            run.assert_called_once()

    def test_router_gemv_unsupported_shape_keeps_linear_fallback(self):
        from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

        block = object.__new__(Qwen2MoeSparseMoeBlock)
        torch.nn.Module.__init__(block)
        expected = torch.zeros((1, 32), dtype=torch.bfloat16)
        gate = mock.Mock(return_value=(expected, None))
        gate.weight = torch.empty((32, 3), dtype=torch.bfloat16)
        gate.bias = None
        block.gate = gate
        block._router_gemv_enabled = True

        result = block._forward_router_logits(torch.empty((1, 3), dtype=torch.bfloat16))
        self.assertIs(result, expected)
        gate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
