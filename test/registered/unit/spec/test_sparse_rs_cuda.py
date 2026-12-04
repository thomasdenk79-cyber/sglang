import unittest

import torch

from sglang.kernels.ops.speculative.sparse_rs import rs_draft_proposal_sparse
from sglang.srt.utils import get_device_sm
from sglang.test.test_utils import CustomTestCase


@unittest.skipIf(not torch.cuda.is_available() or get_device_sm() != 120, "SM120")
class SparseRsCudaTest(CustomTestCase):
    def test_triton_matches_torch_sparse_proposal(self):
        torch.manual_seed(7)
        rows, vocab, k = 8, 4096, 64
        logits = torch.randn((rows, vocab), dtype=torch.bfloat16, device="cuda")
        temperatures = torch.tensor([0.7, 0.9] * 4, dtype=torch.float32, device="cuda")
        top_ks = torch.tensor([64, 32] * 4, dtype=torch.int32, device="cuda")
        top_ps = torch.full((rows,), 0.9, dtype=torch.float32, device="cuda")
        uniforms = torch.rand((rows,), device="cuda")
        ref = rs_draft_proposal_sparse(
            next_token_logits=logits,
            temperatures=temperatures,
            top_ks=top_ks,
            top_ps=top_ps,
            uniforms=uniforms,
            k=k,
            topk_impl="torch",
        )
        got = rs_draft_proposal_sparse(
            next_token_logits=logits,
            temperatures=temperatures,
            top_ks=top_ks,
            top_ps=top_ps,
            uniforms=uniforms,
            k=k,
            topk_impl="triton",
        )
        torch.testing.assert_close(got[0], ref[0], rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(got[1], ref[1], rtol=0, atol=0)
        torch.testing.assert_close(got[2], ref[2], rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(got[3], ref[3], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
