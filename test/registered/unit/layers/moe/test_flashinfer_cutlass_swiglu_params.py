"""Unit tests for FlashInfer CUTLASS MoE runner helpers."""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
    FlashInferCutlassMoeQuantInfo,
    FlashInferCutlassMxfp4MoeQuantInfo,
    _call_cutlass_moe_with_oom_retry,
    _fused_experts_flashinfer_mxfp4_cutlass,
    _run_flashinfer_cutlass,
    materialize_swiglu_params_for_cutlass,
)
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

GPT_OSS_ALPHA = 1.702
GPT_OSS_LIMIT = 7.0
NUM_LOCAL_EXPERTS = 4
HIDDEN = 128
INTERMEDIATE = 128
TOP_K = 2
STARTUP_AUTOTUNE_TOKENS = 256
CUTLASS_FUSED_MOE_IMPORT = (
    "sglang.srt.layers.moe.moe_runner.flashinfer_cutlass._flashinfer_cutlass_fused_moe"
)


class _SingleRankMoeLayer(torch.nn.Module):
    moe_tp_size = 1
    moe_tp_rank = 0
    moe_ep_size = 1
    moe_ep_rank = 0


class TestMaterializeSwigluParamsForCutlass(CustomTestCase):
    def _materialize(self, activation="silu", **config_kwargs):
        config = MoeRunnerConfig(activation=activation, is_gated=True, **config_kwargs)
        return materialize_swiglu_params_for_cutlass(
            config, num_local_experts=NUM_LOCAL_EXPERTS, device=torch.device("cpu")
        )

    def test_gpt_oss_triple_matches_reference_epilogue(self):
        # The reference epilogue is silu(gate) * clamp(alpha*up + 1, ±limit).
        # With the old beta=0.0 default the up term lost its +1.
        torch.manual_seed(0)
        gate = torch.randn(64, dtype=torch.float32)
        up = torch.randn(64, dtype=torch.float32)

        def reference(alpha_v, beta_v, limit_v):
            return torch.nn.functional.silu(gate) * torch.clamp(
                alpha_v * up + beta_v, -limit_v, limit_v
            )

        alpha, beta, limit = self._materialize(
            gemm1_alpha=GPT_OSS_ALPHA, gemm1_clamp_limit=GPT_OSS_LIMIT
        )
        got = reference(alpha[0], beta[0], limit[0])
        want = reference(GPT_OSS_ALPHA, 1.0, GPT_OSS_LIMIT)
        self.assertTrue(torch.allclose(got, want))
        wrong = reference(GPT_OSS_ALPHA, 0.0, GPT_OSS_LIMIT)
        self.assertFalse(torch.allclose(got, wrong))


def _dispatch_output(num_tokens):
    return StandardDispatchOutput(
        hidden_states=torch.empty(num_tokens, HIDDEN, dtype=torch.bfloat16),
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=torch.full(size=(num_tokens, TOP_K), fill_value=1.0 / TOP_K),
            topk_ids=torch.zeros(num_tokens, TOP_K, dtype=torch.int32),
            router_logits=torch.empty(num_tokens, NUM_LOCAL_EXPERTS),
        ),
    )


def _run_bf16_cutlass(num_tokens):
    _run_flashinfer_cutlass(
        dispatch_output=_dispatch_output(num_tokens),
        quant_info=FlashInferCutlassMoeQuantInfo(
            quant_type="bf16",
            w13_weight=torch.empty(
                NUM_LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN, dtype=torch.bfloat16
            ),
            w2_weight=torch.empty(
                NUM_LOCAL_EXPERTS, HIDDEN, INTERMEDIATE, dtype=torch.bfloat16
            ),
        ),
        runner_config=MoeRunnerConfig(layer=_SingleRankMoeLayer()),
    )


def _run_mxfp4_w4a16_cutlass(num_tokens):
    _fused_experts_flashinfer_mxfp4_cutlass(
        dispatch_output=_dispatch_output(num_tokens),
        quant_info=FlashInferCutlassMxfp4MoeQuantInfo(
            w13_weight=torch.empty(
                NUM_LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8
            ),
            w2_weight=torch.empty(
                NUM_LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 2, dtype=torch.uint8
            ),
            w13_weight_scale=torch.empty(
                NUM_LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 32, dtype=torch.uint8
            ),
            w2_weight_scale=torch.empty(
                NUM_LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 32, dtype=torch.uint8
            ),
        ),
        runner_config=MoeRunnerConfig(layer=_SingleRankMoeLayer()),
    )


def _captured_tune_max_num_tokens(run_site, num_tokens):
    from flashinfer.fused_moe.core import ActivationType

    kwargs_seen = {}

    def fused_moe_stub(**kwargs):
        kwargs_seen.update(kwargs)
        return [kwargs["output"]]

    with mock.patch(
        target=CUTLASS_FUSED_MOE_IMPORT,
        return_value=(fused_moe_stub, ActivationType),
    ):
        run_site(num_tokens)
    return kwargs_seen["tune_max_num_tokens"]


class TestCutlassMoeOomRetry(CustomTestCase):
    def test_split_pinned_overlay_result(self):
        x = torch.arange(12).reshape(6, 2)
        out = torch.zeros_like(x)

        def overlay(**kw):
            if len(kw["input"]) > 2:
                raise MemoryError("CUDA out of memory")
            return [kw["input"].clone(), torch.empty(1), torch.empty(4, 2), torch.empty(4)]

        with (
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.cuda.empty_cache"),
        ):
            result = _call_cutlass_moe_with_oom_retry(
                overlay, input=x, output=out, token_selected_experts=x, token_final_scales=x
            )
        self.assertIs(result[0], out)
        torch.testing.assert_close(out, x)

    def test_splits_token_rows_after_workspace_oom(self):
        output = torch.zeros(4, 2)

        def call(**kwargs):
            rows = kwargs["input"].shape[0]
            if rows == 4:
                raise MemoryError("CUDA out of memory")
            self.assertEqual(kwargs["input_sf"].shape, (5, rows))
            kwargs["output"].copy_(kwargs["token_final_scales"][:, :2])
            return [kwargs["output"]]

        scales = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        with (
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.cuda.empty_cache") as empty_cache,
        ):
            result = _call_cutlass_moe_with_oom_retry(
                call,
                input=torch.zeros(4, 3),
                output=output,
                input_sf=torch.arange(20).reshape(5, 4),
                use_deepseek_fp8_block_scale=True,
                token_selected_experts=torch.zeros(4, 2, dtype=torch.int32),
                token_final_scales=scales,
            )

        self.assertIs(result[0], output)
        torch.testing.assert_close(output, scales)
        empty_cache.assert_called_once_with()

    def test_split_accepts_tensor_result_and_copies_non_aliased_output(self):
        output = torch.zeros(4, 2)

        def call(**kwargs):
            if kwargs["input"].shape[0] == 4:
                raise MemoryError("CUDA out of memory")
            return kwargs["token_final_scales"][:, :2].clone()

        scales = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        with (
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.cuda.empty_cache"),
        ):
            result = _call_cutlass_moe_with_oom_retry(
                call,
                input=torch.zeros(4, 3),
                output=output,
                token_selected_experts=torch.zeros(4, 2, dtype=torch.int32),
                token_final_scales=scales,
            )

        self.assertIs(result[0], output)
        torch.testing.assert_close(output, scales)

    def test_unsplittable_oom_and_host_memory_error_propagate(self):
        cuda_call = mock.Mock(side_effect=torch.cuda.OutOfMemoryError("workspace"))
        with (
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.cuda.empty_cache") as empty_cache,
        ):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                _call_cutlass_moe_with_oom_retry(
                    cuda_call,
                    input=torch.zeros(1, 2),
                    output=torch.zeros(1, 2),
                )
        empty_cache.assert_not_called()

        vt_call = mock.Mock(side_effect=MemoryError("CUDA out of memory"))
        with mock.patch("torch.cuda.is_current_stream_capturing", return_value=False):
            with self.assertRaisesRegex(MemoryError, "CUDA out of memory"):
                _call_cutlass_moe_with_oom_retry(
                    vt_call,
                    input=torch.zeros(4, 2),
                    output=torch.zeros(4, 2),
                    vt_lens=torch.tensor([2, 2]),
                )
        self.assertEqual(vt_call.call_count, 1)

        host_call = mock.Mock(side_effect=MemoryError("host allocation"))
        with self.assertRaisesRegex(MemoryError, "host allocation"):
            _call_cutlass_moe_with_oom_retry(host_call)
        host_call.assert_called_once_with()

    def test_never_splits_during_cuda_graph_capture(self):
        call = mock.Mock(side_effect=torch.cuda.OutOfMemoryError("workspace"))
        with mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                _call_cutlass_moe_with_oom_retry(call, input=torch.zeros(4, 2))
        call.assert_called_once()


class TestCutlassMoeTuneMaxNumTokens(CustomTestCase):
    def test_every_token_count_hits_a_startup_tuned_bucket(self):
        """A prefill-sized MoE call must look up a bucket the decode-shaped startup
        autotune tuned, up to the DP-gathered chunk capped at FlashInfer's default."""
        from flashinfer.fused_moe.utils import (
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket,
        )

        dp_attention = dict(tp_size=4, attn_dp_size=4)
        for fields, tuned_ceiling in (
            (dict(chunked_prefill_size=8192), 8192),
            (dict(chunked_prefill_size=-1), 8192),
            (dict(chunked_prefill_size=1024, **dp_attention), 4096),
            (dict(chunked_prefill_size=4096, **dp_attention), 8192),
            (dict(chunked_prefill_size=8192, disaggregation_mode="prefill"), 8192),
        ):
            with (
                get_context().override_server_args(**fields),
                get_parallel().override(tp_group=None),
            ):
                for run_site in (_run_bf16_cutlass, _run_mxfp4_w4a16_cutlass):
                    tuned = get_hybrid_num_tokens_buckets(
                        _captured_tune_max_num_tokens(
                            run_site=run_site, num_tokens=STARTUP_AUTOTUNE_TOKENS
                        )
                    )
                    for num_tokens in (1, 257, 777, 2048, 4097, 8192, 16384):
                        with self.subTest(
                            site=run_site.__name__, num_tokens=num_tokens, **fields
                        ):
                            bucket = map_to_hybrid_bucket(
                                x=num_tokens,
                                max_num_tokens=_captured_tune_max_num_tokens(
                                    run_site=run_site, num_tokens=num_tokens
                                ),
                            )
                            self.assertIn(bucket, tuned)
                            self.assertGreaterEqual(
                                bucket, min(num_tokens, tuned_ceiling)
                            )
                            self.assertLessEqual(bucket, tuned_ceiling)

    def test_pd_decode_server_sizes_each_call(self):
        """A PD decode server runs no prefill, so it must not pay for prefill-sized
        tuning: each call passes its own token count rounded up to a power of 2."""
        with (
            get_context().override_server_args(
                chunked_prefill_size=8192, disaggregation_mode="decode"
            ),
            get_parallel().override(tp_group=None),
        ):
            for run_site in (_run_bf16_cutlass, _run_mxfp4_w4a16_cutlass):
                for num_tokens, per_call in (
                    (1, 1),
                    (STARTUP_AUTOTUNE_TOKENS, 256),
                    (257, 512),
                    (777, 1024),
                    (16384, 16384),
                ):
                    with self.subTest(site=run_site.__name__, num_tokens=num_tokens):
                        self.assertEqual(
                            _captured_tune_max_num_tokens(
                                run_site=run_site, num_tokens=num_tokens
                            ),
                            per_call,
                        )


if __name__ == "__main__":
    unittest.main()
