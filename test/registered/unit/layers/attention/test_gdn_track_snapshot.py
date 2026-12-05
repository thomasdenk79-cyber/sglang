import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import use_track_state_snapshot
from sglang.srt.layers.attention.linear.kernels import gdn_triton
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestGDNTrackSnapshot(unittest.TestCase):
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
