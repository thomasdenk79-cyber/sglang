"""CPU smoke for the U2-A09 DL policy module (families-u2 row retagged DEFER->COPY/A09).

Verifies the module imports on CPU without torch and that the sequential DL
reference (tau parsing, step-up destinations, prefix truncation) behaves.
"""

import unittest

from sglang.srt.speculative.dl_policy import dl_stepup_steps, dl_tau, reference
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestU2DlPolicySmoke(unittest.TestCase):
    def test_dl_tau_parses_and_bounds(self):
        self.assertEqual(dl_tau({}), 0.0)
        self.assertEqual(dl_tau({"SGLANG_RND_DL_TAU": "0.5"}), 0.5)
        with self.assertRaises(ValueError):
            dl_tau({"SGLANG_RND_DL_TAU": "2"})

    def test_stepup_destination_requires_registered_state(self):
        env = {"SGLANG_RND_DL_STEPUP": "1", "SGLANG_RND_DL_TAU": "0.5"}
        self.assertEqual(dl_stepup_steps(7, (3, 7, 15), env), 15)
        self.assertEqual(dl_stepup_steps(7, (3, 7), env), 7)

    def test_reference_stops_at_first_failed_position(self):
        result = reference([0.9, 0.1, 0.9], tau=0.5, steps=3)
        self.assertEqual(result.length, 1)


if __name__ == "__main__":
    unittest.main()
