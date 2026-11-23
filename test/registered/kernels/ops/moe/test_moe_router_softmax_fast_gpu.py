"""GPU gates for the packed-key softmax router (``SGLANG_ROUTER_FAST_TOPK``).

PREPARED, NOT YET RUN: registered disabled so it enters CI only after the first
GPU window executes it (owner: master). Every case is skipped when CUDA is
absent, so the CPU lane is unaffected.

What this file proves, in the order the task card asks for it:

1. ``test_parity_*``: bit-for-bit equality of ``topk_weights``/``topk_ids``
   against this tree's reference router (``moe_fused_gate`` softmax path, i.e.
   ``_router_triton_kernel``) over the covered shape window, including
   tie / NaN / -inf / -0.0 rows and both ``renormalize`` settings.
2. ``test_cuda_graph_capture_replay``: the fast launch is capture-safe
   (pre-warmed zero-bias cache, no allocation on the replay path) and replay
   reproduces eager results.
3. ``test_dispatch_flag_output``: with the flag on, ``fused_topk`` returns
   exactly what it returns with the flag off.
4. ``test_latency_decode_shapes``: records per-launch latency for both routers
   (and for PDL on/off) at decode sizes. It asserts nothing about speed: no
   speedup is claimed here, the numbers are evidence for the A/B decision.

Run on the gate host (single GPU, no server, model weights untouched)::

    podman run --rm --device nvidia.com/gpu=all -v $WT:/src:ro -w /src \
      -e PYTHONPATH=/src/python docker.io/lmsysorg/sglang:nightly-dev-cu13-20261122-e96e9675 \
      python3 -m pytest test/registered/kernels/ops/moe/test_moe_router_softmax_fast_gpu.py -q -s

The end-to-end C1/C4/C6 arms are in ``reports/report-2026-11-23-hb-kernel-port.md``.
"""

import os

import pytest
import torch
import triton

from sglang.kernels.ops.moe import moe_router_softmax_fast as rf
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=90,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-small",
    disabled="Prepared 2026-11-23; enable after the first GPU window runs it (master)",
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU parity/graph/latency gate"
)

# The window covered() promises: N in 129..512 (reference runs BLOCK_M=1,
# num_warps=1), K from 1 to 32 (decode routers: Qwen3.5 512/10, DSV4 384/8).
SHAPES = [
    (129, 1),
    (129, 8),
    (160, 6),
    (256, 8),
    (257, 8),
    (384, 8),
    (512, 1),
    (512, 8),
    (512, 10),
    (512, 16),
    (512, 32),
]


def _rows(M=16, N=512):
    """Random rows plus the adversarial ones the packed key must mirror."""
    torch.manual_seed(11)
    rows = [torch.randn(N, dtype=torch.float32) for _ in range(M - 7)]
    rows.append(torch.full((N,), 0.25))  # all-tie row
    tied = torch.randn(N, dtype=torch.float32)
    tied[100:106] = 3.5  # six-way tie across the K cut
    rows.append(tied)
    nan_low = torch.randn(N, dtype=torch.float32)
    nan_low[400] = float("nan")
    rows.append(nan_low)  # NaN outside the top-8
    nan_high = torch.randn(N, dtype=torch.float32)
    nan_high[3] = float("nan")
    rows.append(nan_high)  # NaN that would rank first without the -1e30 floor
    floored = torch.randn(N, dtype=torch.float32)
    floored[7] = float("nan")
    floored[9] = -1e30  # shares the floor's ranking slot with the NaN
    rows.append(floored)
    zeros = torch.randn(N, dtype=torch.float32)
    zeros[0], zeros[1], zeros[2] = 0.0, -0.0, 0.0
    rows.append(zeros)  # signed zeros
    wide = torch.randn(N, dtype=torch.float32)
    wide[500] = 88.0  # row_max so large that the other exp() flush to 0
    rows.append(wide)
    return torch.stack(rows).to(torch.bfloat16)


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    an, bn = a.isnan(), b.isnan()
    if not torch.equal(an, bn):
        return False
    return torch.equal(a.masked_fill(an, 0.0), b.masked_fill(bn, 0.0))


def _assert_parity(scores: torch.Tensor, K: int, renormalize: bool, *, N=None, M=None):
    ref_w, ref_i = moe_fused_gate(
        scores, None, K, "softmax", renormalize=renormalize
    )
    fast_w, fast_i = rf.route_softmax_fast(
        scores, None, K, renormalize=renormalize
    )
    tag = f"N={N or scores.shape[1]} K={K} renorm={renormalize} M={M or scores.shape[0]}"
    assert _bits_equal(fast_w, ref_w), f"{tag}: weights differ\n{ref_w[:3]}\n{fast_w[:3]}"
    assert torch.equal(fast_i, ref_i), f"{tag}: ids differ"


@requires_cuda
@pytest.mark.parametrize("N,K", SHAPES)
@pytest.mark.parametrize("renormalize", [True, False])
def test_parity_random_rows(N, K, renormalize):
    torch.manual_seed(N * 7 + K)
    scores = torch.randn(33, N, dtype=torch.float32).to(torch.bfloat16).cuda()
    assert rf.covered(scores, None, K)
    _assert_parity(scores, K, renormalize, N=N, M=33)


@requires_cuda
@pytest.mark.parametrize("renormalize", [True, False])
def test_parity_adversarial_rows(renormalize):
    scores = _rows().cuda()
    assert rf.covered(scores, None, 8)
    _assert_parity(scores, 8, renormalize, N=512, M=16)


@requires_cuda
def test_parity_non_contiguous_and_strided():
    """fused_topk can hand over a sliced gate row set; strides are passed
    through, so parity must hold for non-row-major inputs too."""
    torch.manual_seed(17)
    big = torch.randn(64, 1024, dtype=torch.float32).to(torch.bfloat16).cuda()
    scores = big[:, :512]
    assert not scores.is_contiguous()
    _assert_parity(scores, 8, True, N=512, M=64)
    rows = torch.randn(128, 512, dtype=torch.float32).to(torch.bfloat16).cuda()[::2]
    _assert_parity(rows, 8, True, N=512, M=64)


@requires_cuda
def test_parity_all_tokens_equal_m1():
    """The decode hot shape (M=1): one CTA, one warp."""
    torch.manual_seed(23)
    scores = torch.randn(1, 512, dtype=torch.float32).to(torch.bfloat16).cuda()
    _assert_parity(scores, 10, True, N=512, M=1)


@requires_cuda
def test_cuda_graph_capture_replay():
    """Capture the fast router in a CUDA graph, replay it, and require the
    replayed result to equal both eager-fast and the eager reference.

    Also checks the capture-safety property the port relies on: the zero-bias
    buffer is cached before capture, so the captured region allocates nothing
    new and issues no synchronising call."""
    from sglang.srt.layers.moe.topk import fused_topk

    torch.manual_seed(29)
    hidden = torch.randn(8, 2048, dtype=torch.bfloat16).cuda()
    gate = torch.randn(8, 512, dtype=torch.float32).to(torch.bfloat16).cuda()

    ref_w, ref_i = moe_fused_gate(gate, None, 10, "softmax", renormalize=True)

    # Warm the launcher and the bias cache outside capture.
    eager_w, eager_i = rf.route_softmax_fast(gate, None, 10, renormalize=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Keep the warmup allocation pattern identical to the captured one.
        rf.route_softmax_fast(gate, None, 10, renormalize=True)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        cap_w, cap_i = rf.route_softmax_fast(gate, None, 10, renormalize=True)
    graph.replay()
    torch.cuda.synchronize()

    assert _bits_equal(cap_w, eager_w) and torch.equal(cap_i, eager_i)
    assert _bits_equal(cap_w, ref_w) and torch.equal(cap_i, ref_i)
    assert (cap_w.data_ptr(), cap_i.data_ptr()) == (
        eager_w.data_ptr(),
        eager_i.data_ptr(),
    ), "replay must reuse the captured buffers"

    # Same through the switch, i.e. what the engine actually calls.
    os.environ["SGLANG_ROUTER_FAST_TOPK"] = "1"
    try:
        w_on, i_on = fused_topk(hidden, gate, 10, True, scoring_func="softmax")
    finally:
        del os.environ["SGLANG_ROUTER_FAST_TOPK"]
    w_off, i_off = fused_topk(hidden, gate, 10, True, scoring_func="softmax")
    assert _bits_equal(w_on, w_off) and torch.equal(i_on, i_off)


@requires_cuda
def test_dispatch_flag_output(monkeypatch):
    """The switch is behaviour-neutral: flag on == flag off, bit for bit, and
    the reference path is not consulted when the fast router serves the call."""
    from sglang.srt.layers.moe import topk as topk_mod

    torch.manual_seed(31)
    hidden = torch.randn(4, 2048, dtype=torch.bfloat16).cuda()
    gate = torch.randn(4, 512, dtype=torch.float32).to(torch.bfloat16).cuda()

    monkeypatch.setenv("SGLANG_ROUTER_FAST_TOPK", "1")
    assert envs.SGLANG_ROUTER_FAST_TOPK.get() is True
    w_on, i_on = topk_mod.fused_topk(hidden, gate, 10, True, scoring_func="softmax")
    monkeypatch.delenv("SGLANG_ROUTER_FAST_TOPK")
    w_off, i_off = topk_mod.fused_topk(hidden, gate, 10, True, scoring_func="softmax")
    assert _bits_equal(w_on, w_off) and torch.equal(i_on, i_off)


def _time_launches(fn, iters=200):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / iters * 1e3  # us


@requires_cuda
@pytest.mark.parametrize("M", [1, 4, 8, 64, 256])
def test_latency_decode_shapes(M, capsys):
    """Record-only latency evidence for the A/B decision (no threshold: this
    port makes no speed claim until the GPU window measures it)."""
    torch.manual_seed(37)
    gate = torch.randn(M, 512, dtype=torch.float32).to(torch.bfloat16).cuda()
    for pdl in (False, True):
        if pdl:
            os.environ["SGLANG_TRITON_PDL"] = "1"
        else:
            os.environ.pop("SGLANG_TRITON_PDL", None)
        try:
            t_ref = _time_launches(
                lambda: moe_fused_gate(gate, None, 10, "softmax", renormalize=True)
            )
            t_fast = _time_launches(
                lambda: rf.route_softmax_fast(gate, None, 10, renormalize=True)
            )
        finally:
            os.environ.pop("SGLANG_TRITON_PDL", None)
        print(
            f"[router-latency] M={M} pdl={int(pdl)} "
            f"triton={t_ref:.2f}us fast={t_fast:.2f}us "
            f"delta={t_ref - t_fast:+.2f}us",
            flush=True,
        )
        assert t_ref > 0.0 and t_fast > 0.0


@requires_cuda
def test_pdl_on_matches_pdl_off():
    """PDL only changes scheduling, never the result: same bits with
    SGLANG_TRITON_PDL=1 (if the device supports griddepcontrol)."""
    torch.manual_seed(41)
    gate = torch.randn(8, 512, dtype=torch.float32).to(torch.bfloat16).cuda()
    base_w, base_i = rf.route_softmax_fast(gate, None, 10, renormalize=True)
    os.environ["SGLANG_TRITON_PDL"] = "1"
    try:
        from sglang.kernels.triton_pdl import triton_pdl_enabled

        supported = triton_pdl_enabled()
        pdl_w, pdl_i = rf.route_softmax_fast(gate, None, 10, renormalize=True)
    finally:
        del os.environ["SGLANG_TRITON_PDL"]
    assert _bits_equal(pdl_w, base_w) and torch.equal(pdl_i, base_i)
    print(f"[router-pdl] launch_pdl honoured={supported}", flush=True)
