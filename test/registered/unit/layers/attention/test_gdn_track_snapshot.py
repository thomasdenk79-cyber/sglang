import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import use_track_state_snapshot
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.gdn_backend import GDNKernelDispatcher
from sglang.srt.layers.attention.linear.kernels import gdn_triton
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.mamba import mamba
from sglang.srt.layers.attention.mamba.mamba import MambaMixer2
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestGDNTrackSnapshot(unittest.TestCase):
    def test_gdn_prefill_casts_tracked_activation_to_pool_dtype(self):
        layer = SimpleNamespace(
            layer_id=0,
            q_dim=2,
            k_dim=2,
            v_dim=2,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=2,
            head_k_dim=2,
            head_v_dim=2,
            A_log=torch.zeros(1),
            dt_bias=torch.zeros(1),
            conv_weights=torch.zeros(6, 1, 2),
            bias=None,
            activation="silu",
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: False),
            extend_prefix_lens=torch.tensor([0, 64]),
            extend_seq_lens_cpu=[2, 2],
            batch_size=2,
        )
        qkv = torch.randn(4, 6, dtype=torch.float16)
        metadata = ForwardMetadata(
            query_start_loc=torch.tensor([0, 2, 4]),
            mamba_cache_indices=torch.tensor([6, 2]),
            has_mamba_track_mask=True,
            track_conv_indices=torch.tensor([[0, 1], [2, 3]]),
            conv_states_mask_indices=torch.tensor([4, 5]),
            track_ssm_h_src=torch.empty(0, dtype=torch.long),
            track_ssm_h_dst=torch.empty(0, dtype=torch.long),
            track_ssm_h_batch_src=torch.empty(0, dtype=torch.long),
            track_chunk_idx=torch.tensor([0, 0]),
            track_ssm_final_src=torch.empty(0, dtype=torch.long),
            track_ssm_final_dst=torch.empty(0, dtype=torch.long),
        )
        backend = object.__new__(GDNAttnBackend)
        backend.forward_metadata = metadata
        backend.requires_contiguous_prefill_state = False
        conv_states = torch.zeros(8, 6, 2, dtype=torch.bfloat16)
        cache = SimpleNamespace(conv=[conv_states], temporal=torch.zeros(8, 1, 2, 2))
        backend.req_to_token_pool = SimpleNamespace(mamba2_layer_cache=lambda _: cache)
        backend._convolve_prefill = Mock(side_effect=lambda *_args, **_kwargs: _args[2])
        backend.kernel_dispatcher = SimpleNamespace(
            extend_kernel=SimpleNamespace(supports_track_state_snapshot=False),
            extend=lambda **kwargs: (kwargs["v"], None, None),
        )
        with (
            patch.object(gdn_backend, "is_cuda", return_value=False),
            patch.object(gdn_backend, "is_hip", return_value=False),
            patch.object(gdn_backend, "is_xpu", return_value=False),
            patch.object(gdn_backend, "is_npu", return_value=False),
            patch.object(gdn_backend, "is_cpu", return_value=True),
            patch.object(gdn_backend, "causal_conv1d_fn", side_effect=lambda x, *a, **k: x),
            patch.object(gdn_backend, "fused_gdn_gating", return_value=(None, None)),
        ):
            backend.forward_extend(layer, batch, qkv, None, None)
        expected = qkv.view(2, 2, 6).transpose(1, 2).to(conv_states.dtype)
        self.assertTrue(torch.equal(conv_states[[4, 5]], expected))

    def test_mamba_prefill_casts_tracked_activation_to_pool_dtype(self):
        mixer = SimpleNamespace(
            tp_size=1,
            intermediate_size=4,
            conv_dim=8,
            num_heads=2,
            head_dim=2,
            n_groups=1,
            groups_ssm_state_size=2,
            activation="silu",
            conv1d=SimpleNamespace(weight=torch.zeros(8, 1, 4), bias=None),
            A=torch.zeros(2),
            D=torch.zeros(2),
            dt_bias=torch.zeros(2),
            in_proj=lambda hidden_states: (hidden_states, None),
            norm=lambda hidden_states, gate: hidden_states,
            out_proj=lambda hidden_states: (hidden_states, None),
        )
        hidden_states = torch.randn(4, 14, dtype=torch.float16)
        conv_state = torch.zeros(8, 8, 3, dtype=torch.bfloat16)
        metadata = SimpleNamespace(
            mamba_cache_indices=torch.tensor([6]),
            query_start_loc=torch.tensor([0, 4]),
            num_prefills=1,
            num_decodes=0,
            num_prefill_tokens=4,
            is_target_verify=False,
            draft_token_num=None,
            mixed_metadata=SimpleNamespace(
                has_initial_states=None,
                prep_initial_states=False,
                extend_seq_lens_cpu=[4],
                chunk_size=4,
                seq_idx=None,
                chunk_indices=None,
                chunk_offsets=None,
            ),
            has_mamba_track_mask=True,
            track_conv_indices=torch.tensor([[0, 1, 2], [1, 2, 3]]),
            conv_states_mask_indices=torch.tensor([5, 2]),
            track_ssm_seq_idx=None,
            track_ssm_end_locs=None,
        )
        with (
            patch.object(
                mamba, "causal_conv1d_fn", side_effect=lambda x, *a, **k: x, create=True
            ),
            patch.object(mamba, "mamba_chunk_scan_combined", return_value=(None, None)),
        ):
            MambaMixer2.forward(
                mixer,
                hidden_states=hidden_states,
                layer_cache=SimpleNamespace(
                    conv=[conv_state], temporal=torch.zeros(8, 2, 2, 2)
                ),
                metadata=metadata,
            )
        x = hidden_states[:, 4:12]
        expected = x[metadata.track_conv_indices].transpose(1, 2).to(conv_state.dtype)
        self.assertTrue(torch.equal(conv_state[[5, 2]], expected))

    def test_snapshot_gate_matches_kernel_and_invariant_mode(self):
        kernel = SimpleNamespace(supports_track_state_snapshot=True)
        with patch.object(gdn_backend, "is_batch_invariant_mode_enabled", return_value=True):
            self.assertTrue(use_track_state_snapshot(kernel))
        with patch.object(gdn_backend, "is_batch_invariant_mode_enabled", return_value=False):
            self.assertFalse(use_track_state_snapshot(kernel))
        self.assertFalse(
            use_track_state_snapshot(SimpleNamespace(supports_track_state_snapshot=False))
        )

    def test_triton_extend_forwards_track_snapshot(self):
        kernel = TritonGDNKernel()
        chunk = Mock(return_value=("o", "final", "h"))
        x = torch.zeros(1, 2, 1, 2)
        state = torch.zeros(1, 1, 2, 2)
        track = torch.zeros(1, 1, 2, 2)
        track_idx = torch.zeros(1, dtype=torch.int32)
        with (
            patch.object(gdn_triton, "chunk_gated_delta_rule", chunk),
            patch.object(kernel.__class__, "supports_track_state_snapshot", True),
        ):
            result = kernel.extend(
                x,
                x,
                x,
                x[:, :, 0],
                x[:, :, 0],
                ssm_states=state,
                cache_indices=torch.zeros(1, dtype=torch.int32),
                query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
                track_state=track,
                track_chunk_idx=track_idx,
            )
        self.assertEqual(result, ("o", "final", "h"))
        self.assertIs(chunk.call_args.kwargs["track_state"], track)
        self.assertIs(chunk.call_args.kwargs["track_chunk_idx"], track_idx)

    def test_snapshot_copy_rounds_once_to_pool_dtype(self):
        snapshot = torch.full((2, 1, 1, 1), 1.0 + 2.0**-11 + 2.0**-23)
        pool = torch.zeros(4, 1, 1, 1, dtype=torch.float16)
        metadata = ForwardMetadata(
            query_start_loc=torch.tensor([0, 1]),
            mamba_cache_indices=torch.zeros(1, dtype=torch.long),
            has_mamba_track_mask=True,
            track_ssm_h_src=torch.tensor([0, 1]),
            track_ssm_h_dst=torch.tensor([3, 2]),
            track_ssm_h_batch_src=torch.tensor([0, 1]),
            track_ssm_final_src=torch.empty(0, dtype=torch.long),
            track_ssm_final_dst=torch.empty(0, dtype=torch.long),
        )
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            MambaAttnBackendBase,
        )

        MambaAttnBackendBase._track_mamba_state_extend(
            None, None, None, pool, metadata, h_track_buf=snapshot
        )
        self.assertTrue(torch.equal(pool[3], snapshot[0].to(torch.float16)))
        self.assertTrue(torch.equal(pool[2], snapshot[1].to(torch.float16)))


if __name__ == "__main__":
    unittest.main()
