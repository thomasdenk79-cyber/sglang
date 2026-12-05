"""Exactness and L2-flushed latency of qfuse MoE vs FlashInfer CUTLASS per row count.

Qwen3.8-Flash-Next shape (E=512, H=2560, I=640, top_k=10), random NVFP4 weights
with loader-layout (swizzled) block scales. Each timed call is preceded by a write
of ``--flush-mb`` MiB so weights come from HBM, as in a decode step.

  python benchmark/kernels/bench_qfuse_moe.py --tokens 1,2,4,8,12,16,32,64
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../test/registered/kernels/ops/moe"))
from test_qfuse_moe import cutlass, make_inputs, make_weights, qfuse, rel_l2  # noqa: E402


def donor(x, ids, weights, w):
    from sglang.kernels.ops.gemm.sm120_nvfp4_moe import try_nvfp4_moe_swiglu

    return try_nvfp4_moe_swiglu(
        x, w["w13"], w["w2"], w["scales"], ids, weights, output_dtype=torch.bfloat16
    )


def timed(fn, flush, iters):
    for _ in range(3):
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for s, e in zip(starts, ends):
        flush.add_(1)
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    t = sorted(s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends))
    return t[len(t) // 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default=",".join(str(t) for t in range(1, 65)))
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--flush-mb", type=int, default=192)
    p.add_argument("--donor", action="store_true", help="also time the donor SwiGLU kernel")
    a = p.parse_args()
    gen = torch.Generator().manual_seed(0)
    w = make_weights(gen)
    flush = torch.zeros(a.flush_mb << 18, dtype=torch.float32, device="cuda")
    cols = ["T", "tc==cutlass", "qf rel_l2", "cutlass us", "qf us", "tc us", "best/cutlass"]
    if a.donor:
        cols.insert(-1, "donor us")
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for T in [int(t) for t in a.tokens.split(",")]:
        x, ids, weights = make_inputs(T, gen)
        ref = cutlass(x, ids, weights, w)
        tc_eq = torch.equal(qfuse("tc", x, ids, weights, w), ref)
        qf_ok = T <= 16
        qf_err = rel_l2(qfuse("qf", x, ids, weights, w), ref) if qf_ok else float("nan")
        t_ref = timed(lambda: cutlass(x, ids, weights, w), flush, a.iters)
        t_qf = timed(lambda: qfuse("qf", x, ids, weights, w), flush, a.iters) if qf_ok else float("nan")
        t_tc = timed(lambda: qfuse("tc", x, ids, weights, w), flush, a.iters)
        row = [T, tc_eq, f"{qf_err:.2e}", f"{t_ref:.1f}", f"{t_qf:.1f}", f"{t_tc:.1f}"]
        best = min(t for t in (t_qf, t_tc) if t == t)
        if a.donor:
            row.append(f"{timed(lambda: donor(x, ids, weights, w), flush, a.iters):.1f}")
        row.append(f"{t_ref / best:.2f}x")
        print("| " + " | ".join(str(c) for c in row) + " |", flush=True)


if __name__ == "__main__":
    main()
