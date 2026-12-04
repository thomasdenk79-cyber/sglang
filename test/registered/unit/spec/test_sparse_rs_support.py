"""Unit coverage for the fail-closed HotRS sparse support contract."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative.sparse_rs import rs_draft_proposal_sparse
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.spec_utils import (
    require_sparse_rs_batch,
    sparse_rs_batch_eligible,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sampling_info(top_ks, *, all_greedy=False, any_greedy=False, **facts):
    top_ks = torch.tensor(top_ks, dtype=torch.int32)
    return SamplingBatchInfo(
        vocab_size=32,
        device="cpu",
        top_ks=top_ks,
        temperatures=torch.ones((top_ks.numel(), 1)),
        top_ps=torch.ones(top_ks.numel()),
        min_ps=torch.zeros(top_ks.numel()),
        facts=SamplingFacts(
            all_greedy=all_greedy,
            any_greedy=any_greedy,
            need_top_k=True,
            max_top_k=int(top_ks.max().item()),
            **facts,
        ),
    )


class TestSparseDraftSupport(CustomTestCase):
    def test_torch_topk_fallback_returns_target_space_hot_tokens(self):
        logits = torch.tensor([[3.0, 1.0, 4.0, 2.0], [0.0, 5.0, 1.0, 4.0]])
        hot_map = torch.tensor([10, 11, 12, 13], dtype=torch.int64)

        probs, tokens, topk_p, topk_index = rs_draft_proposal_sparse(
            next_token_logits=logits,
            temperatures=torch.ones(2),
            top_ks=torch.tensor([2, 2], dtype=torch.int32),
            top_ps=torch.ones(2),
            uniforms=torch.tensor([0.25, 0.75]),
            hot_token_id=hot_map,
            k=2,
            topk_impl="torch",
        )

        self.assertEqual(probs.shape, (2, 2))
        torch.testing.assert_close(probs.sum(dim=1), torch.ones(2))
        self.assertTrue(torch.isin(tokens, hot_map).all())
        self.assertTrue(torch.isin(topk_index[:, 0], hot_map).all())
        for row in range(2):
            self.assertIn(topk_index[row, 0].item(), tokens[row].tolist())

    def test_eligibility_requires_all_non_greedy_supported_top_k_rows(self):
        with patch("sglang.srt.speculative.spec_utils.SPEC_SPARSE_RS", True):
            self.assertTrue(sparse_rs_batch_eligible(_sampling_info([2, 128])))
            self.assertFalse(
                sparse_rs_batch_eligible(_sampling_info([1, 4], any_greedy=True))
            )
            self.assertFalse(sparse_rs_batch_eligible(_sampling_info([-1, 4])))
            self.assertFalse(sparse_rs_batch_eligible(_sampling_info([4, 129])))
            self.assertFalse(sparse_rs_batch_eligible(_sampling_info([4], grammar=True)))
            self.assertTrue(require_sparse_rs_batch(_sampling_info([2])))
            self.assertFalse(
                require_sparse_rs_batch(
                    _sampling_info([1], all_greedy=True, any_greedy=True)
                )
            )
            with self.assertRaisesRegex(RuntimeError, "all-non-greedy"):
                require_sparse_rs_batch(_sampling_info([1], any_greedy=True))

    def test_draft_result_unpack_rejects_missing_sparse_support(self):
        with patch("sglang.srt.speculative.spec_utils.SPEC_SPARSE_RS", True):
            info = _sampling_info([4])
            with self.assertRaisesRegex(RuntimeError, "did not produce support"):
                EagleDraftWorker._unpack_draft_result((1, 2, 3, 4), info)
            dense = EagleDraftWorker._unpack_draft_result(
                (1, 2, 3, 4), _sampling_info([1], all_greedy=True, any_greedy=True)
            )
            self.assertEqual(dense, (1, 2, 3, 4, None, None))

    def test_eagle_draft_input_filters_sparse_support(self):
        spec = EagleDraftInput(
            topk_p=torch.ones((3, 1)),
            topk_index=torch.arange(3).unsqueeze(1),
            bonus_tokens=torch.arange(3),
            draft_support_probs=torch.arange(6, dtype=torch.float32).view(3, 2),
            draft_support_tokens=torch.arange(6).view(3, 2),
        )
        spec.filter_batch(torch.tensor([0, 2]))
        self.assertEqual(spec.draft_support_probs.shape, (2, 2))
        torch.testing.assert_close(
            spec.draft_support_tokens, torch.tensor([[0, 1], [4, 5]])
        )


if __name__ == "__main__":
    unittest.main()
