"""The SM120 NVFP4 SwiGLU MoE hook names its route once per process.

A serving log must show whether the fused kernel or CUTLASS served the MoE, so a
benchmark cannot silently measure the fallback; the line is emitted once per route
(no per-call cost)."""

import unittest
from unittest import mock

from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as fc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSwigluRouteLog(CustomTestCase):
    def test_each_route_is_logged_once(self):
        with mock.patch.object(fc, "_SWIGLU_ROUTES_LOGGED", set()):
            with self.assertLogs(fc.logger, level="INFO") as logs:
                for rows in (1, 5, 40):
                    fc._log_swiglu_route_once("fused", rows)
                fc._log_swiglu_route_once("cutlass:shape", 600)
                fc._log_swiglu_route_once("cutlass:shape", 1024)
        self.assertEqual(
            [r.getMessage() for r in logs.records],
            [
                "SM120 NVFP4 SwiGLU MoE route=fused (first at rows=1)",
                "SM120 NVFP4 SwiGLU MoE route=cutlass:shape (first at rows=600)",
            ],
        )


if __name__ == "__main__":
    unittest.main()
