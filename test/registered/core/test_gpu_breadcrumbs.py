import unittest

import torch

from sglang.srt.debug_utils import gpu_breadcrumbs as gb
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Linear(2, 2)


class _Inner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer(), _Layer()])


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Inner()

    def forward(self, x):
        for layer in self.model.layers:
            x = layer.mlp(x)
        return x


class TestGpuBreadcrumbs(unittest.TestCase):
    def test_all_completed_on_sync_device(self):
        b = gb.GpuBreadcrumbs("cpu")
        b.mark("a")
        b.mark("b")
        out = "\n".join(b.report())
        self.assertIn("COMPLETED seq=2 'b'", out)
        self.assertIn("all marked work completed", out)

    def test_first_incomplete_is_named(self):
        b = gb.GpuBreadcrumbs("cpu")
        b.mark("ok")
        b.mark("stalled-kernel-phase")
        b.mark("after")
        b._host[0] = 1  # simulate: only the first copy landed
        out = "\n".join(b.report())
        self.assertIn("COMPLETED seq=1 'ok'", out)
        self.assertIn("FIRST-INCOMPLETE seq=2 'stalled-kernel-phase'", out)

    def test_empty_and_unknown(self):
        b = gb.GpuBreadcrumbs("cpu")
        self.assertIn("no marker", b.report()[0])
        b.mark("x")
        b._host[0] = 999
        self.assertIn("not in ring", "\n".join(b.report()))

    def test_layer_hooks_do_not_change_output(self):
        torch.manual_seed(0)
        m = _Model()
        x = torch.randn(3, 2)
        ref = m(x)
        gb._instance = gb.GpuBreadcrumbs("cpu")
        try:
            self.assertEqual(gb.attach_layer_hooks(m, "target"), 2)
            out = m(x)
            self.assertTrue(torch.equal(ref, out))
            labels = [e[1] for e in gb._instance._ring]
            self.assertEqual(
                labels,
                [
                    "begin target:L0.mlp:Linear",
                    "end target:L0.mlp:Linear",
                    "begin target:L1.mlp:Linear",
                    "end target:L1.mlp:Linear",
                ],
            )
            self.assertIn("COMPLETED seq=4", "\n".join(gb._instance.report()))
        finally:
            gb._instance = None

    def test_module_level_noop_without_instance(self):
        gb._instance = None
        gb.mark("x")
        gb.log_report()


if __name__ == "__main__":
    unittest.main()
