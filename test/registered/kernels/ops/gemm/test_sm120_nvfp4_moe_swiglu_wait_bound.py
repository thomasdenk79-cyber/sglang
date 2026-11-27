"""The SM120 NVFP4 SwiGLU MoE kernel's GEMM2 tiles spin on a per-unit GEMM1
counter. That wait must be bounded and must name the kernel when it gives up, so
a broken dependency counter cannot hang the stream until the channel is torn
down with an anonymous launch failure. CPU-only: inspects the kernel source."""

import re
import unittest
from pathlib import Path

import sglang
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

KERNEL = (
    Path(sglang.__file__).parent
    / "kernels/jit/csrc/gemm/sm120_nvfp4_moe_swiglu.cuh"
)


def _main_kernel_body(source: str) -> str:
    start = source.index("persistent_main(Params p)")
    end = source.index("}  // namespace nvfp4_swiglu_moe", start)
    return source[start:end]


class TestSwigluMoeWaitBound(unittest.TestCase):
    def setUp(self):
        self.source = KERNEL.read_text()
        self.body = _main_kernel_body(self.source)

    def test_every_spin_loop_is_bounded(self):
        spins = [m.start() for m in re.finditer(r"while\s*\(", self.body)]
        self.assertTrue(spins, "expected the GEMM1 dependency wait")
        for pos in spins:
            loop = self.body[pos : self.body.index("__threadfence();", pos)]
            self.assertIn("g1done", loop)
            self.assertIn("globaltimer_ns()", loop)
            self.assertIn("kG1WaitTimeoutNs", loop)
            self.assertIn("__trap();", loop)

    def test_counter_is_rechecked_before_trapping(self):
        # The deadline is wall-clock time, which keeps running while the waiting CTA is
        # descheduled; the trap must only fire if the counter is still short afterwards.
        start = self.body.index("> kG1WaitTimeoutNs) {")
        branch = self.body[start : self.body.index("__trap();", start)]
        recheck = re.search(r"done\s*=\s*atomicAdd\(&p\.g1done\[u\],\s*0\);", branch)
        self.assertIsNotNone(recheck, "no counter re-read after the deadline")
        exit_ = re.search(r"if\s*\(done\s*>=\s*S::NT1\)\s*break;", branch)
        self.assertIsNotNone(exit_, "no early exit when the producer finished")
        self.assertLess(recheck.start(), exit_.start())
        self.assertLess(exit_.start(), branch.index("printf("))

    def test_timeout_names_the_kernel(self):
        self.assertIn('"sm120_nvfp4_moe_swiglu: GEMM2 tile', self.body)

    def test_timeout_is_far_above_one_tile(self):
        m = re.search(r"kG1WaitTimeoutNs\s*=\s*(\d+)ull", self.source)
        self.assertIsNotNone(m)
        # One GEMM1 tile takes microseconds; anything under 100 ms risks a false trap
        # under time-slicing, anything over a few seconds hides the hang again.
        self.assertGreaterEqual(int(m.group(1)), 100_000_000)
        self.assertLessEqual(int(m.group(1)), 3_000_000_000)

    def test_global_timer_is_read_from_ptx(self):
        self.assertIn('"mov.u64 %0, %%globaltimer;"', self.source)


if __name__ == "__main__":
    unittest.main()
