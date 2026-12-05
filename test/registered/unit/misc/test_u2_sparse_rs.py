"""CPU smoke for the U2-A09 sparse reject-sampling kernels (Option R re-tag).

Verifies the module imports on CPU (torch/triton only, plus the pb_dl pair),
that the context-vocab knob is off by default, and that the proposal entry
points are module-level callables.
"""

import unittest

from sglang.kernels.ops.speculative import sparse_rs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestU2SparseRsSmoke(unittest.TestCase):
    def test_context_vocab_off_by_default(self):
        self.assertFalse(sparse_rs._DRAFT_CTX_VOCAB)

    def test_public_entry_points(self):
        for name in (
            "rs_draft_proposal_sparse",
            "rs_draft_extend_proposal_sparse",
            "chain_speculative_sampling_sparse",
        ):
            self.assertTrue(callable(getattr(sparse_rs, name)), name)


if __name__ == "__main__":
    unittest.main()
