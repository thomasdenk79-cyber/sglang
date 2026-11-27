"""The SM120 NVFP4 SwiGLU MoE hook names its route once per process.

A serving log must show whether the fused kernel or CUTLASS served the MoE, so a
benchmark cannot silently measure the fallback; the line is emitted once per route
(no per-call cost)."""

import unittest
from unittest import mock

from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as fc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSwigluRouteLog(CustomTestCase):
    def test_each_route_is_logged_once(self):
        with mock.patch.object(fc, "_SWIGLU_ROUTES_LOGGED", set()):
            with self.assertLogs(fc.logger, level="INFO") as logs:
                for rows in (1, 5, 40):
                    fc._log_swiglu_route_once("fused", rows)
                fc._log_swiglu_route_once("cutlass:shape", 600)
                fc._log_swiglu_route_once("cutlass:shape", 1024)
        self.assertEqual(
            [r.getMessage() for r in logs.records],
            [
                "SM120 NVFP4 SwiGLU MoE route=fused (first at rows=1)",
                "SM120 NVFP4 SwiGLU MoE route=cutlass:shape (first at rows=600)",
            ],
        )


class TestSwigluRoutedScaling(CustomTestCase):
    """The fused route scales like the CUTLASS route (PR #48262 head parity)."""

    def _run(self, apply_scaling):
        import contextlib
        from types import SimpleNamespace

        import torch

        x = torch.zeros(3, 256, dtype=torch.bfloat16)
        fused = torch.ones(3, 256, dtype=torch.bfloat16)
        dispatch = SimpleNamespace(
            hidden_states=x,
            topk_output=SimpleNamespace(
                topk_weights=torch.ones(3, 1), topk_ids=torch.zeros(3, 1, dtype=torch.int32)
            ),
        )
        quant_info = SimpleNamespace(
            quant_type="fp4", w13_weight=None, w2_weight=None, quant_scales=None,
            pair_w2_weight=None, swiglu_alpha=None, swiglu_beta=None, swiglu_limit=None,
            apply_routed_scaling_factor=apply_scaling,
        )
        runner_config = SimpleNamespace(
            is_gated=True, activation="silu", moe_ep_size=1, moe_tp_size=1,
            routed_scaling_factor=2.5,
        )
        with contextlib.ExitStack() as stack:
            enter = stack.enter_context
            enter(mock.patch.object(fc, "_flashinfer_cutlass_fused_moe", return_value=(None, None)))
            enter(mock.patch.object(fc, "_prescale_router_weight_on_input", side_effect=lambda d, r: d))
            enter(mock.patch.object(fc, "_prepare_input", return_value=(x, None, torch.bfloat16, 256)))
            enter(mock.patch.object(fc, "is_sm120", return_value=True))
            enter(mock.patch.object(fc, "_flashinfer_autotune_active", return_value=False))
            enter(mock.patch.object(fc, "use_symmetric_memory", return_value=contextlib.nullcontext()))
            enter(mock.patch.object(fc, "get_parallel", return_value=SimpleNamespace(tp_group=None)))
            enter(mock.patch.object(fc, "is_allocation_symmetric", return_value=False))
            enter(mock.patch.object(fc.envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE, "get", return_value=False))
            enter(mock.patch.object(fc.envs.FLASHINFER_NVFP4_4OVER6, "get", return_value=False))
            enter(mock.patch(
                "sglang.kernels.ops.gemm.sm120_nvfp4_moe.try_nvfp4_moe_swiglu",
                return_value=fused.clone(),
            ))
            enter(mock.patch.object(fc, "_SWIGLU_ROUTES_LOGGED", set()))
            return fc._run_flashinfer_cutlass(
                dispatch_output=dispatch, quant_info=quant_info, runner_config=runner_config
            )

    def test_fused_result_gets_the_routed_scaling_factor(self):
        self.assertEqual(float(self._run(True)[0, 0]), 2.5)
        self.assertEqual(float(self._run(False)[0, 0]), 1.0)


if __name__ == "__main__":
    unittest.main()
