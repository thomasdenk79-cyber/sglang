"""CPU smoke for the U2-A09 host-selected verify-width policy (Option R re-tag).

Verifies the HOSTW config gate, verify-width selection and the request-major
payload trim on CPU tensors only.
"""

import unittest

import torch

from sglang.srt.speculative.hostw_policy import (
    read_max_length,
    select_verify_steps,
    trim_draft_payload,
    validate_hostw_config,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestU2HostwPolicySmoke(unittest.TestCase):
    def test_config_gate(self):
        validate_hostw_config(
            max_running_requests=1,
            decode_max_bs=1,
            capture_bs=[1],
            disable_padding=True,
            index_sharing=False,
        )
        with self.assertRaises(ValueError):
            validate_hostw_config(
                max_running_requests=2,
                decode_max_bs=1,
                capture_bs=[1],
                disable_padding=True,
                index_sharing=False,
            )

    def test_select_and_trim_and_read(self):
        self.assertEqual(select_verify_steps(2, (3, 7, 15), 15), 3)
        payload = trim_draft_payload(
            2, torch.zeros(2, 4, dtype=torch.long), draft_probs=None
        )
        self.assertEqual(tuple(payload["draft_tokens"].shape), (2, 2))
        self.assertEqual(read_max_length(torch.tensor([1, 3, 2]), 3), 3)


if __name__ == "__main__":
    unittest.main()
