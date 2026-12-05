"""CPU smoke for the U2-A09 VT policy module (families-u2 row retagged DEFER->COPY/A09).

Verifies the tau agreement rules and the prefix_length CPU reference.
"""

import unittest

from sglang.srt.speculative.vt_policy import (
    prefix_length,
    validate_environment,
    vt_grammar_enabled,
    vt_tau,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestU2VtPolicySmoke(unittest.TestCase):
    def test_default_environment_is_vt_off(self):
        self.assertEqual(validate_environment({}), 0.0)
        self.assertTrue(vt_grammar_enabled({}))

    def test_dl_tau_implies_vt_and_conflict_is_refused(self):
        self.assertEqual(vt_tau({"SGLANG_RND_DL_TAU": "0.5"}), 0.5)
        with self.assertRaises(ValueError):
            vt_tau({"SGLANG_RND_DL_TAU": "0.5", "SGLANG_RND_VT_TAU": "0.4"})

    def test_prefix_length_stops_below_tau(self):
        self.assertEqual(prefix_length([0.9, 0.9, 0.1], tau=0.5), 2)


if __name__ == "__main__":
    unittest.main()
