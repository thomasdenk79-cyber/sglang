"""qfuse NVFP4 decode MoE (qf_moe, qf_moe_tc) against FlashInfer CUTLASS.

Weights use the Qwen3.8-Flash-Next shape (E=512, H=2560, I=640, top_k=10) and the
block-scale layout of the ModelOpt loader: row-major E4M3 scales (what CSF
decoding yields) swizzled with ``swizzle_blockscale``. qf_moe_tc must be bitwise
equal to ``cutlass_fused_moe(use_fused_finalize=False)`` for 1..64 rows; qf_moe
must stay within the rounding-level bound its runtime verification uses.
"""

import gc
import os
import unittest

import torch

from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="base-b-kernel-unit", runner_config="1-gpu-small")

# QFUSE_TEST_EXPERTS lowers E when the GPU is shared with a live server.
E = int(os.environ.get("QFUSE_TEST_EXPERTS", "512"))
TOPK, H, I = 10, 2560, 640


def make_weights(gen, per_expert_gs=False):
    from sglang.srt.layers.quantization.utils import swizzle_blockscale

    def fp4(rows, cols):
        return torch.randint(0, 256, (E, rows, cols // 2), dtype=torch.uint8, generator=gen).cuda()

    def scales(rows, cols):
        # E4M3 bytes 0x28..0x47 are the normal values 0.125 .. 3.75.
        sf = torch.randint(0x28, 0x48, (E, rows, cols // 16), dtype=torch.uint8, generator=gen)
        return swizzle_blockscale(sf.cuda().view(torch.float8_e4m3fn)).contiguous()

    def alphas(scale):
        return (scale * (0.5 + torch.rand(E, generator=gen))).cuda()

    if per_expert_gs:
        gs1 = (48.0 + 32.0 * torch.rand(E, generator=gen)).cuda()
        gs2 = (24.0 + 16.0 * torch.rand(E, generator=gen)).cuda()
    else:
        gs1 = torch.tensor(64.0, device="cuda")
        gs2 = torch.tensor(32.0, device="cuda")
    return dict(
        w13=fp4(2 * I, H),
        w2=fp4(H, I),
        scales=[
            gs1,
            scales(2 * I, H).view(torch.int32),
            alphas(1.0 / (64.0 * 256.0)),
            gs2,
            scales(H, I).view(torch.int32),
            alphas(1.0 / (32.0 * 128.0)),
        ],
    )


def make_inputs(T, gen, x_scale=1.0):
    x = (torch.randn(T, H, generator=gen) * x_scale).to(torch.bfloat16)
    logits = torch.randn(T, E, generator=gen)
    weights, ids = torch.topk(torch.softmax(logits, dim=-1), TOPK, dim=-1)
    return x.cuda(), ids.to(torch.int32).cuda(), weights.float().cuda()


def cutlass(x, ids, weights, w):
    from flashinfer.fused_moe import cutlass_fused_moe

    return cutlass_fused_moe(
        input=x,
        token_selected_experts=ids,
        token_final_scales=weights,
        fc1_expert_weights=w["w13"].view(torch.long),
        fc2_expert_weights=w["w2"].view(torch.long),
        output_dtype=torch.bfloat16,
        quant_scales=w["scales"],
        use_fused_finalize=False,
    )[0]


def qfuse(kind, x, ids, weights, w):
    from sglang.kernels.ops.moe import qfuse_moe

    qfuse_moe.prealloc(x, 16)
    fn = qfuse_moe.nvfp4_moe_tc_decode if kind == "tc" else qfuse_moe.nvfp4_moe_decode
    return fn(x, ids, weights, w["w13"], w["w2"], w["scales"])


def rel_l2(got, ref):
    return float((got.float() - ref.float()).norm() / ref.float().norm())


@unittest.skipIf(
    not torch.cuda.is_available() or get_device_sm() != 120,
    "qfuse requires an SM120 GPU",
)
class TestQfuseMoe(CustomTestCase):
    def test_tc_bitwise_vs_cutlass(self):
        for per_expert_gs in (False, True):
            gen = torch.Generator().manual_seed(1 + per_expert_gs)
            w = make_weights(gen, per_expert_gs)
            for T in range(1, 65):
                for x_scale in (1.0, 8.0):
                    x, ids, weights = make_inputs(T, gen, x_scale)
                    msg = f"T={T} x_scale={x_scale} per_expert_gs={per_expert_gs}"
                    with self.subTest(msg):
                        ref = cutlass(x, ids, weights, w)
                        got = qfuse("tc", x, ids, weights, w)
                        self.assertFalse(torch.isnan(ref.float()).any().item(), msg)
                        self.assertTrue(torch.equal(got, ref), f"{msg}: rel_l2={rel_l2(got, ref):.3g}")
            del w
            gc.collect()
            torch.cuda.empty_cache()

    def test_qf_within_rounding(self):
        gen = torch.Generator().manual_seed(3)
        w = make_weights(gen)
        for T in range(1, 17):
            x, ids, weights = make_inputs(T, gen)
            with self.subTest(T=T):
                ref = cutlass(x, ids, weights, w)
                got = qfuse("qf", x, ids, weights, w)
                self.assertTrue(torch.equal(got, qfuse("qf", x, ids, weights, w)))
                self.assertLess(rel_l2(got, ref), 0.05)

    def test_skipped_and_shared_experts(self):
        gen = torch.Generator().manual_seed(5)
        w = make_weights(gen)
        x, ids, weights = make_inputs(48, gen)
        ids[~(ids == 3).any(dim=1), 0] = 3
        ids[5, 2:] = -1
        ids[9, :] = -1
        ref = cutlass(x, ids, weights, w)
        got = qfuse("tc", x, ids, weights, w)
        self.assertTrue(torch.equal(got, ref))
        self.assertEqual(int(got[9].abs().sum()), 0)

    def test_cuda_graph_replay(self):
        gen = torch.Generator().manual_seed(11)
        w = make_weights(gen)
        for kind, T in (("tc", 32), ("qf", 4)):
            x, ids, weights = make_inputs(T, gen)
            qfuse(kind, x, ids, weights, w)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = qfuse(kind, x, ids, weights, w)
            for seed in range(3):
                nx, nids, nw = make_inputs(T, torch.Generator().manual_seed(100 + seed))
                x.copy_(nx)
                ids.copy_(nids)
                weights.copy_(nw)
                graph.replay()
                eager = qfuse(kind, x, ids, weights, w)
                self.assertTrue(torch.equal(out, eager), f"{kind} replay {seed}")


if __name__ == "__main__":
    unittest.main()
