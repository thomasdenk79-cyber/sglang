"""CPU smoke for the U2-A09 draft MoE NVFP4 GEMV module (COPY row, NEW-TEST-REQUIRED).

The Triton GEMV itself is GPU-only; this gate pins the module import and the
pure-CPU shape contract that every caller checks before the kernel launches.
"""

import unittest

import torch

from sglang.srt.layers.moe import draft_moe_gemv as dmg
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestU2DraftMoeGemvSmoke(unittest.TestCase):
    def test_public_api_present(self):
        for name in (
            "DraftMoeGemvConfig",
            "DraftMoeWorkspace",
            "unsupported_reason",
            "make_workspace",
            "draft_moe_gemv",
        ):
            self.assertTrue(hasattr(dmg, name), name)

    def test_unsupported_reason_shape_contract(self):
        cfg = dmg.DEFAULT_CONFIG
        self.assertIsNone(dmg.unsupported_reason(hidden_size=512, intermediate_size=256, cfg=cfg))
        self.assertIsNotNone(
            dmg.unsupported_reason(hidden_size=500, intermediate_size=256, cfg=cfg)
        )
        self.assertIsNotNone(
            dmg.unsupported_reason(
                hidden_size=512,
                intermediate_size=256,
                cfg=dmg.DraftMoeGemvConfig(
                    block_n1=6,
                    block_k1=512,
                    warps1=4,
                    stages1=2,
                    block_n2=16,
                    block_k2=128,
                    splits2=10,
                    warps2=2,
                    stages2=3,
                ),
            )
        )

    def test_make_workspace_allocates_cpu_buffers(self):
        cfg = dmg.DEFAULT_CONFIG
        ws = dmg.make_workspace(
            num_routes=2,
            hidden_size=512,
            intermediate_size=256,
            device=torch.device("cpu"),
            cfg=cfg,
        )
        self.assertEqual(tuple(ws.act.shape), (2, 256))
        self.assertEqual(ws.act.dtype, torch.bfloat16)
        self.assertEqual(ws.partials.dtype, torch.float32)
        self.assertTrue(torch.all(ws.counters == 0))


if __name__ == "__main__":
    unittest.main()
