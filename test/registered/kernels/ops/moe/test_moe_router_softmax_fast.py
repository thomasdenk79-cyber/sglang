"""CPU tests for the packed-key softmax router (SGLANG_ROUTER_FAST_TOPK).

The kernel cases run under ``TRITON_INTERPRET=1`` (the CPU CI lane sets it);
they are skipped otherwise because a direct CPU launch has no CUDA backend.
The guard, cache, flag and dispatch cases need no kernel launch and run
everywhere. The GPU gates (bit parity vs the Triton router on CUDA, graph
capture, latency, C1/C4/C6 A/B) are prepared in
``reports/report-2026-11-23-hb-kernel-port.md`` and are not claimed here.
"""

import os

import pytest
import torch
import triton
from sglang.kernels.ops.moe import moe_router_softmax_fast as rf
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
needs_interpret = pytest.mark.skipif(
    not INTERPRET, reason="direct CPU kernel launch needs TRITON_INTERPRET=1"
)


def _equal_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-level equality that also accepts NaN == NaN (both kernels must
    propagate a NaN row the same way)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    an, bn = a.isnan(), b.isnan()
    if not torch.equal(an, bn):
        return False
    return torch.equal(a.masked_fill(an, 0.0), b.masked_fill(bn, 0.0))


# --------------------------------------------------------------------------
# Module surface and flag registration (no launch)
# --------------------------------------------------------------------------


def test_module_surface():
    for name in ("covered", "route_softmax_fast", "_router_softmax_fast32_kernel"):
        assert hasattr(rf, name), name
    assert rf.MAX_EXPERTS == 512
    assert rf.MIN_EXPERTS == 129


def test_flag_registered_default_off(monkeypatch):
    """``SGLANG_ROUTER_FAST_TOPK`` is a registered bool, default off."""
    monkeypatch.delenv("SGLANG_ROUTER_FAST_TOPK", raising=False)
    assert envs.SGLANG_ROUTER_FAST_TOPK.get() is False
    for value, want in (("1", True), ("true", True), ("yes", True), ("0", False)):
        monkeypatch.setenv("SGLANG_ROUTER_FAST_TOPK", value)
        assert envs.SGLANG_ROUTER_FAST_TOPK.get() is want


def test_zero_bias_cache():
    """One cached zeros buffer per (N, device); reused, never per call, and
    the launch-time None bias resolves to it."""
    device = torch.device("cpu")
    z = rf._get_zero_bias(512, device)
    assert z.dtype == torch.float32 and z.shape == (512,) and torch.all(z == 0)
    assert rf._get_zero_bias(512, device) is z
    assert rf._get_zero_bias(256, device) is not z


def test_covered_guards():
    logits = torch.zeros(4, 512, dtype=torch.bfloat16)
    topk = 8
    # The exact contract of the fused_topk softmax call.
    assert rf.covered(logits, None, topk)
    assert rf.covered(logits, torch.zeros(512, dtype=torch.float32), topk)
    # Outside the mirrored one-warp layout: reference tiles 4 rows per program.
    assert not rf.covered(torch.zeros(4, 128, dtype=torch.bfloat16), None, 8)
    assert not rf.covered(torch.zeros(4, 513, dtype=torch.bfloat16), None, 8)
    # Wrong dtype / rank / bias.
    assert not rf.covered(logits.float(), None, topk)
    assert not rf.covered(logits.unsqueeze(0), None, topk)
    assert not rf.covered(logits, torch.zeros(512, dtype=torch.bfloat16), topk)
    assert not rf.covered(logits, torch.zeros(4, 512, dtype=torch.float32), topk)
    assert not rf.covered(logits, torch.zeros(256, dtype=torch.float32), topk)
    # topk out of range.
    assert not rf.covered(logits, None, 0)
    assert not rf.covered(logits, None, 513)
    assert rf.covered(logits, None, 512)
    assert rf.covered(logits, None, 1)


def test_route_softmax_fast_m0_no_launch():
    """M == 0 returns the freshly sized empties without a launch, so it is
    safe on a CPU-only host and keeps graph capture free of a sync."""
    scores = torch.empty(0, 512, dtype=torch.bfloat16)
    weights, ids = rf.route_softmax_fast(scores, None, 8, renormalize=True)
    assert weights.shape == (0, 8) and weights.dtype == torch.float32
    assert ids.shape == (0, 8) and ids.dtype == torch.int32


# --------------------------------------------------------------------------
# Kernel parity against the reference Triton router (interpret mode)
# --------------------------------------------------------------------------


def _rows_extra():
    """Adversarial bf16 logits for (M=8, N=512, K=8):
    0: ordinary; 1: constant row (all ties); 2: six-way tie for the last
    slot; 3: NaN outside the top-8; 4: NaN inside the top-8; 5: -1e30 lane
    sharing the NaN floor slot with a NaN; 6: +/-0.0 mixture; 7: extreme
    spread (exp underflow rows)."""
    torch.manual_seed(7)
    r = {}
    r[0] = torch.randn(512, dtype=torch.float32)
    r[1] = torch.full((512,), 0.25)
    base = torch.randn(512, dtype=torch.float32)
    base[100:106] = 3.5  # six identical values straddling the K=8 cut
    r[2] = base
    r[3] = torch.randn(512, dtype=torch.float32)
    r[3][400] = float("nan")  # below the 8 largest
    r[4] = torch.randn(512, dtype=torch.float32)
    r[4][3] = float("nan")  # would rank first without the floor
    r[5] = torch.randn(512, dtype=torch.float32)
    r[5][7] = float("nan")
    r[5][9] = -1e30  # same ranking slot as NaN: tie broken by lane
    r[6] = torch.randn(512, dtype=torch.float32)
    r[6][0:3] = 5.0
    r[6][0] = 0.0
    r[6][1] = -0.0
    r[6][2] = 0.0
    r[7] = torch.randn(512, dtype=torch.float32)
    r[7][500] = 88.0  # row_max so large that every other exp() flushes to 0
    return r


def _case(N, K, rows=None, renormalize=True, M=None):
    """Run both routers on identical bf16 logits (CPU tensors, interpret
    mode) and require bit-identical weights and ids."""
    if rows is None:
        torch.manual_seed(N * 31 + K)
        data = torch.randn(64, N, dtype=torch.float32)
    else:
        keys = sorted(rows)
        assert all(rows[k].numel() == N for k in keys)
        data = torch.stack([rows[k] for k in keys[: M if M is not None else len(keys)]])
    scores = data.to(torch.bfloat16)
    ref_w, ref_i = moe_fused_gate(scores, None, K, "softmax", renormalize=renormalize)
    fast_w, fast_i = rf.route_softmax_fast(scores, None, K, renormalize=renormalize)
    assert _equal_bits(fast_w, ref_w), (
        f"N={N} K={K} renorm={renormalize}: weights differ\n"
        f"ref={ref_w[:4]}\nfast={fast_w[:4]}"
    )
    assert torch.equal(fast_i, ref_i), f"N={N} K={K} renorm={renormalize}: ids differ"


# Every power-of-two row width the reference router maps to BLOCK_N = 256/512,
# i.e. the one-warp layout the packed key mirrors, at both K layouts.
SHAPES = [
    (129, 1),
    (129, 8),
    (200, 6),
    (256, 8),
    (257, 8),
    (384, 8),
    (512, 1),
    (512, 8),
    (512, 16),
    (512, 32),
    (512, 512),
]


@needs_interpret
@pytest.mark.parametrize("N,K", SHAPES)
def test_kernel_parity_shapes(N, K):
    _case(N, K)


@needs_interpret
@pytest.mark.parametrize("renormalize", [True, False])
def test_kernel_parity_adversarial_rows(renormalize):
    _case(512, 8, rows=_rows_extra(), renormalize=renormalize, M=8)


@needs_interpret
def test_kernel_parity_repeated_calls():
    """Two launches on the same buffers (the zero-bias cache is shared):
    results are stable, so capture/replay has no hidden state."""
    torch.manual_seed(3)
    scores = torch.randn(16, 512, dtype=torch.float32).to(torch.bfloat16)
    a = rf.route_softmax_fast(scores, None, 8, renormalize=True)
    b = rf.route_softmax_fast(scores, None, 8, renormalize=True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@needs_interpret
def test_pdl_off_by_default(monkeypatch):
    """Without SGLANG_TRITON_PDL the wrapper must not pass launch_pdl, so the
    launch config equals the plain kernel's (parity gate replays both)."""
    monkeypatch.delenv("SGLANG_TRITON_PDL", raising=False)
    from sglang.kernels import triton_pdl

    assert triton_pdl.triton_pdl_enabled() is False
    seen = {}
    real = rf._router_softmax_fast32_kernel

    class _Spy:
        def __getitem__(self, grid):
            def call(*args, **kwargs):
                seen.update(kwargs)
                return real[grid](*args, **kwargs)

            return call

    monkeypatch.setattr(rf, "_router_softmax_fast32_kernel", _Spy())
    torch.manual_seed(5)
    scores = torch.randn(4, 512, dtype=torch.float32).to(torch.bfloat16)
    rf.route_softmax_fast(scores, None, 8, renormalize=True)
    assert "launch_pdl" not in seen
    assert seen["USE_PDL"] is False
    assert seen["num_warps"] == 1
    assert seen["BLOCK_N"] == triton.next_power_of_2(512)


# --------------------------------------------------------------------------
# fused_topk dispatch: the switch, its guards and the fallback (no launch)
# --------------------------------------------------------------------------


def _dispatch_probe(monkeypatch, *, is_cuda):
    """Route ``fused_topk``'s softmax branch onto recorders and return
    ``(calls, fused_topk)``. Only the dispatch decision is exercised: every
    router is a stub, so no kernel launch happens on this host."""
    from sglang.kernels.ops.moe import moe_fused_gate as mfg_mod
    from sglang.srt.layers.moe import topk as topk_mod

    calls = []
    monkeypatch.setattr(topk_mod, "_is_cuda", is_cuda)
    monkeypatch.setattr(topk_mod, "_use_aiter", False)

    def ref(scores, bias, topk, **kw):
        calls.append(("triton", tuple(scores.shape), topk, kw.get("renormalize")))
        return "REF_W", "REF_I"

    def fast(scores, bias, topk, renormalize):
        calls.append(("fast", tuple(scores.shape), topk, renormalize))
        return "FAST_W", "FAST_I"

    monkeypatch.setattr(mfg_mod, "moe_fused_gate", ref)
    monkeypatch.setattr(rf, "route_softmax_fast", fast)
    # topk_softmax is only imported on CUDA/HIP/XPU hosts; on a CPU-only
    # runner the attribute does not exist, hence raising=False.
    monkeypatch.setattr(
        topk_mod, "topk_softmax", lambda *a: calls.append(("aot",)), raising=False
    )
    return calls, topk_mod.fused_topk


def _run_fused_topk(fused_topk, N, topk=8, renormalize=True):
    hidden_states = torch.zeros(4, 2048, dtype=torch.bfloat16)
    gating_output = torch.zeros(4, N, dtype=torch.bfloat16)
    weights, ids = fused_topk(
        hidden_states, gating_output, topk, renormalize, scoring_func="softmax"
    )
    return weights, ids


def test_dispatch_default_off_keeps_triton_router(monkeypatch):
    """Flag unset (the default): the Triton router runs, the fast module is
    not even imported by the branch."""
    monkeypatch.delenv("SGLANG_ROUTER_FAST_TOPK", raising=False)
    calls, fused_topk = _dispatch_probe(monkeypatch, is_cuda=True)
    weights, ids = _run_fused_topk(fused_topk, 512)
    assert calls == [("triton", (4, 512), 8, True)]
    assert (weights, ids) == ("REF_W", "REF_I")


def test_dispatch_flag_on_takes_fast_router(monkeypatch):
    monkeypatch.setenv("SGLANG_ROUTER_FAST_TOPK", "1")
    calls, fused_topk = _dispatch_probe(monkeypatch, is_cuda=True)
    weights, ids = _run_fused_topk(fused_topk, 512)
    assert calls == [("fast", (4, 512), 8, True)]
    assert (weights, ids) == ("FAST_W", "FAST_I")


def test_dispatch_falls_back_outside_covered(monkeypatch):
    """N outside the mirrored one-warp window (and a fp32 row) must leave the
    Triton router in place even with the flag on."""
    monkeypatch.setenv("SGLANG_ROUTER_FAST_TOPK", "1")
    for n in (128, 513):
        calls, fused_topk = _dispatch_probe(monkeypatch, is_cuda=True)
        _run_fused_topk(fused_topk, n)
        assert calls == [("triton", (4, n), 8, True)], n
    # Non-bf16 logits: covered() rejects, Triton router stays.
    calls, fused_topk = _dispatch_probe(monkeypatch, is_cuda=True)
    hidden_states = torch.zeros(4, 2048, dtype=torch.bfloat16)
    fused_topk(
        hidden_states,
        torch.zeros(4, 512, dtype=torch.float32),
        8,
        True,
        scoring_func="softmax",
    )
    assert calls == [("triton", (4, 512), 8, True)]


def test_dispatch_needs_cuda(monkeypatch):
    """With the flag on but no CUDA, the branch keeps the AOT fallback and
    never consults the fast router (it launches Triton kernels only)."""
    monkeypatch.setenv("SGLANG_ROUTER_FAST_TOPK", "1")
    calls, fused_topk = _dispatch_probe(monkeypatch, is_cuda=False)
    _run_fused_topk(fused_topk, 512)
    assert calls == [("aot",)]
