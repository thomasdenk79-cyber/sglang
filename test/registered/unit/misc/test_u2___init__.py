"""CPU smoke for the U2-A09 speculative kernel registry rows (COPY row, NEW-TEST-REQUIRED).

Pins that the package imports without CUDA and that the two topk-1 chain-tree
entries added by A09 are registered and resolvable to real module attributes.
"""

import importlib
import unittest

from sglang.kernels.ops import speculative as spec_ops
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestU2SpeculativeRegistrySmoke(unittest.TestCase):
    def test_topk1_chain_registry_entries_registered(self):
        entries = set(spec_ops._TRITON_KERNELS)
        self.assertIn(("topk1", "draft_extend_select_topk1"), entries)
        self.assertIn(("topk1", "build_chain_tree_topk1"), entries)

    def test_registered_entries_resolve(self):
        module = importlib.import_module(
            "sglang.kernels.ops.speculative.topk1"
        )
        for name in ("draft_extend_select_topk1", "build_chain_tree_topk1"):
            self.assertTrue(callable(getattr(module, name)), name)


if __name__ == "__main__":
    unittest.main()
