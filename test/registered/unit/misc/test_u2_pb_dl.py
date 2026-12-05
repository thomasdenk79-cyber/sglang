"""CPU smoke for the U2-A09 H4 DL-reset kernel module (COPY row, NEW-TEST-REQUIRED).

The Triton launch itself is GPU-only; this gate pins the module import and the
eager argument validation that runs before any kernel is scheduled.
"""

import unittest

import torch

from sglang.kernels.ops.speculative import pb_dl
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestU2PbDlSmoke(unittest.TestCase):
    def test_public_api_present(self):
        self.assertTrue(callable(pb_dl.reset_chain))
        self.assertTrue(hasattr(pb_dl, "dl_decision"))
        self.assertTrue(hasattr(pb_dl, "_reset_kernel"))

    def test_reset_chain_validates_argument_shapes(self):
        steps, k = 4, 2
        state = (
            torch.zeros(1),  # product
            torch.zeros(1, dtype=torch.int32),  # lengths
            torch.zeros(1, dtype=torch.bool),  # predicate
            torch.zeros(1, dtype=torch.int32),  # forwards
            steps,
            0.5,  # tau
        )
        seed = torch.zeros((), dtype=torch.int32)
        p0 = torch.ones(1)
        seed_q = torch.zeros(1, k)
        seed_t = torch.zeros(1, k, dtype=torch.int32)
        tokens = torch.zeros(1, steps + 1, dtype=torch.int32)  # wrong: steps+1
        vt = torch.zeros(1, steps + 1)
        q = torch.zeros(steps * k)
        t = torch.zeros(steps * k, dtype=torch.int32)
        with self.assertRaises(AssertionError):
            pb_dl.reset_chain(seed, p0, seed_q, seed_t, tokens, vt, None, q, t, state)


if __name__ == "__main__":
    unittest.main()
