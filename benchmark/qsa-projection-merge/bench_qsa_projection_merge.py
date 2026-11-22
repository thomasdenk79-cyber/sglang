# SPDX-License-Identifier: Apache-2.0
"""Decision gate: merge the QSA indexer QK projection into the QKV GEMM?

Campaign ``speedy-perf-2026-11-21`` evaluates the two landed vLLM QSA fusions
(vllm-project/vllm#57097, vllm-project/vllm#59533). Only the projection merge
of #59533 lacks an equivalent here: ``index_qk_proj`` is still a separate
``ReplicatedLinear`` next to ``qkv_proj``
(``python/sglang/srt/layers/attention/qsa/qsa_indexer.py``). The donor reported
1.45-1.68x, but that was a bf16 skinny-GEMM tuning table for SM103/H200 at TP=4
-- not this model, kernel or GPU. Nothing is adopted before this script says so.

Arms, per token count M (both get the identical bf16 activation):

* ``separate`` -- ``qkv_proj`` GEMM then ``index_qk_proj`` GEMM (today).
* ``merged``   -- one GEMM over ``cat([qkv_weight, index_qk_weight])``; rows
  ``[0:qkv_n)`` then ``[qkv_n:qkv_n+indexer_n)``.

Modes:

* ``bf16``  -- unquantised arms, upper bound for the gain.
* ``mxfp8`` -- production path: F8_E4M3 codes plus ue8m0 1x32 scales from the
  real checkpoint, put through the same load-time layout work the engine does
  (:func:`_mxfp8_preparers` mirrors ``Fp8LinearMethod._process_mxfp8_linear_
  weight_scale``), then handed to ``dispatch_w8a8_mxfp8_linear()``. On SM120
  that resolves to FlashInfer cute-dsl or cutlass, so the merged N=13952 is
  measured on the kernel that would really run.

Extra check, independent of timing: does the backend's scale layout commute
with concatenation? If ``interleave(cat(a, b)) != cat(interleave(a),
interleave(b))``, a port may only merge *before* load-time preparation.

Weight concat cost is a one-off at load and is excluded, as is everything the
port does not remove (QK-norm, RoPE, gate, KV writes stay separate launches).

This script only reads the checkpoint and allocates GPU memory; it changes no
engine state. Run it inside an owner GPU window, and never against ``qwen38-rc2``
without a COMM lock.

Usage -- production shapes from the live checkpoint::

    python3 benchmark/qsa-projection-merge/bench_qsa_projection_merge.py \
        --checkpoint /models/qwen38 --layer 3 \
        --modes bf16,mxfp8 --m 1,2,4,8,16 --prefill-m 512,2048,8192 \
        --profile-launches --json-out qsa-merge.json

Synthetic shapes, no checkpoint::

    python3 benchmark/qsa-projection-merge/bench_qsa_projection_merge.py \
        --hidden-size 2560 --qkv-output-size 13312 --indexer-output-size 640

Exit codes: 0 = measured, 1 = every comparison raised, 2 = nothing measured.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

# The MXFP8 dense kernels only run from n >= 128 (fp8.py dequantizes smaller
# MXFP8 layers to bf16 at load). N=640 clears that bar but is far below the
# GEMM's tile width, which is the donor's skinny regime.
SKINNY_N_MAX = 1024
MXFP8_K_GROUP = 32

# Qwen3.8-Flash-Next-FP4-Local, layer 3 (12 QSA layers of 48). Defaults are the
# live shapes so a checkpoint-less run still measures what the port would hit.
DEFAULT_HIDDEN_SIZE = 2560
DEFAULT_QKV_OUTPUT_SIZE = 13312  # 24*2*256 q(+gate) | 2*256 k | 2*256 v
DEFAULT_INDEXER_OUTPUT_SIZE = 640  # 4 query + 1 key head, head_dim 128
DECODE_MAX_M = 16
PREFILL_TOLERANCE = 0.97


@dataclass
class ArmResult:
    mode: str
    fused: bool
    m: int
    n: int
    k: int
    kernel_us: float
    wall_us: float
    iters: int
    timed_with: str = "graph"
    launches: Optional[int] = None
    launch_kernels: list[str] = field(default_factory=list)


@dataclass
class Comparison:
    mode: str
    m: int
    merged_n: int
    k: int
    separate_kernel_us: float
    merged_kernel_us: float
    speedup: float
    separate_wall_us: float
    merged_wall_us: float
    wall_speedup: float
    separate_launches: Optional[int] = None
    merged_launches: Optional[int] = None


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", default=None,
                   help="model dir with model.safetensors.index.json")
    p.add_argument("--layer", type=int, default=3,
                   help="QSA layer to read weights from (default 3)")
    p.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    p.add_argument("--qkv-output-size", type=int, default=DEFAULT_QKV_OUTPUT_SIZE)
    p.add_argument("--indexer-output-size", type=int, default=DEFAULT_INDEXER_OUTPUT_SIZE)
    p.add_argument("--m", default="1,2,4,8,16", help="decode token counts")
    p.add_argument("--prefill-m", default="512,2048,8192",
                   help="prefill token counts (empty string to skip)")
    p.add_argument("--modes", default="bf16,mxfp8", help="comma list: bf16,mxfp8")
    p.add_argument("--iters", type=int, default=200, help="reps per timed window")
    p.add_argument("--repeats", type=int, default=5, help="max doubling of windows")
    p.add_argument("--budget-ms", type=float, default=300.0,
                   help="stop extending windows once one exceeds this")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--profile-launches", action="store_true",
                   help="count device launches per call with torch.profiler")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--self-check", action="store_true",
                   help="only check arm equivalence and scale-layout commutativity")
    p.add_argument("--json-out", default=None, help="write full results to this path")
    return p.parse_args(argv)


def _ints(spec: str) -> list[int]:
    return [int(x) for x in spec.split(",") if x.strip()]


def _publish_topology() -> None:
    """Publish the TP=1 build topology the linear layers read at construction."""
    from sglang.test.test_utils import publish_build_topology

    publish_build_topology()


def _linear_class():
    from sglang.srt.layers.linear import (
        MergedColumnParallelLinear,
        ReplicatedLinear,
    )

    return MergedColumnParallelLinear, ReplicatedLinear


def _dequant_mxfp8(weight_u8, scale_u8, torch):
    """F8_E4M3 [N,K] plus ue8m0 [N,K//32] -> bf16, as the kernel sees it.

    Same arithmetic as ``mxfp8_block_convert.dequant_mxfp8_2d_to_bf16``.
    """
    codes = weight_u8.view(torch.float8_e4m3fn).to(torch.float32)
    descale = (scale_u8.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
    n, k = codes.shape
    deq = codes.view(n, k // MXFP8_K_GROUP, MXFP8_K_GROUP) * descale
    return deq.view(n, k).to(torch.bfloat16)


# Checkpoint keys, verified against model.safetensors.index.json of
# Qwen3.8-Flash-Next-FP4-Local (prefix model.language_model.layers.<n>.).
_KEY = "{p}self_attn.{n}.weight"
_KEY_SCALE = "{p}self_attn.{n}.weight_scale"


def _weights_checkpoint(args, torch, layer: int):
    """Load one QSA layer's weights: F8_E4M3 codes, ue8m0 scales, bf16 dequant."""
    import os

    from safetensors import safe_open

    index_path = os.path.join(args.checkpoint, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        raise FileNotFoundError(index_path)
    with open(index_path) as fh:
        weight_map = json.load(fh)["weight_map"]

    prefix = f"model.language_model.layers.{layer}."
    if not any(k.startswith(prefix) for k in weight_map):
        raise RuntimeError(f"{prefix} has no tensors; choose a full-attention layer")

    def load(name: str):
        key = _KEY.format(p=prefix, n=name)
        if key not in weight_map:
            raise KeyError(key)
        with safe_open(os.path.join(args.checkpoint, weight_map[key]),
                       framework="pt", device="cpu") as fh:
            return fh.get_tensor(key).cuda()

    def load_scale(name: str):
        key = _KEY_SCALE.format(p=prefix, n=name)
        if key not in weight_map:
            raise KeyError(key)
        with safe_open(os.path.join(args.checkpoint, weight_map[key]),
                       framework="pt", device="cpu") as fh:
            return fh.get_tensor(key).cuda()

    qkv_codes = torch.cat(
        [load("q_proj"), load("k_proj"), load("v_proj")], dim=0).contiguous()
    idx_codes = load("indexer.index_qk_proj")
    out = {"fp8": None, "bf16": (qkv_codes.bfloat16(), idx_codes.bfloat16())}
    try:
        qkv_scale = torch.cat([load_scale("q_proj"), load_scale("k_proj"),
                               load_scale("v_proj")], dim=0).contiguous()
        idx_scale = load_scale("indexer.index_qk_proj")
    except KeyError as exc:
        print(f"no MXFP8 scales for layer {layer} ({exc}); bf16 arm only",
              file=sys.stderr)
        return out
    out["fp8"] = (qkv_codes, qkv_scale, idx_codes, idx_scale)
    out["bf16"] = (
        _dequant_mxfp8(qkv_codes, qkv_scale, torch),
        _dequant_mxfp8(idx_codes, idx_scale, torch),
    )
    return out


def _mxfp8_preparers(torch):
    """(backend, prep_weight, prep_scale) mirroring the engine's load-time work.

    Measuring with checkpoint-layout scales would measure a kernel the engine
    never runs, so the per-backend layout prep is reproduced here.
    """
    from sglang.srt.layers.quantization.fp8_utils import (
        resolve_mxfp8_dense_gemm_backend,
    )

    backend = resolve_mxfp8_dense_gemm_backend()

    def identity(t):
        return t.contiguous()

    if backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl():
        from flashinfer import block_scale_interleave

        return backend, identity, lambda s: block_scale_interleave(
            s.contiguous()).contiguous()

    if backend.is_flashinfer_trtllm():
        from flashinfer import shuffle_matrix_a, shuffle_matrix_sf_a

        tile = 128

        def prep_weight(w):
            return shuffle_matrix_a(w.contiguous().view(torch.uint8), tile).view(
                torch.float8_e4m3fn)

        def prep_scale(s):
            n, cols = s.shape
            pad = (-n) % tile
            if pad:
                s = torch.nn.functional.pad(s, (0, 0, 0, pad), value=0)
            return shuffle_matrix_sf_a(s.contiguous(), tile,
                                       num_elts_per_sf=MXFP8_K_GROUP).contiguous()

        return backend, prep_weight, prep_scale

    return backend, identity, identity


def _build_arms(args, torch, weights, mode: str, k: int):
    """Return (separate_fn, merged_fn, separate_n, merged_n, notes)."""
    MergedColumnParallelLinear, ReplicatedLinear = _linear_class()
    torch.manual_seed(args.seed)
    notes: dict[str, object] = {}

    if weights is None:
        randn = lambda n: (torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
                           * 0.02)
        qkv_w, idx_w = randn(args.qkv_output_size), randn(args.indexer_output_size)
        fp8 = None
    else:
        qkv_w, idx_w = weights["bf16"]
        fp8 = weights.get("fp8")

    if mode == "bf16":
        qkv_layer = MergedColumnParallelLinear(
            k, [args.qkv_output_size], bias=False, input_is_parallel=False,
            params_dtype=torch.bfloat16)
        idx_layer = ReplicatedLinear(
            k, args.indexer_output_size, bias=False, params_dtype=torch.bfloat16)
        merged_layer = ReplicatedLinear(
            k, args.qkv_output_size + args.indexer_output_size, bias=False,
            params_dtype=torch.bfloat16)
        qkv_layer.weight.data.copy_(qkv_w)
        idx_layer.weight.data.copy_(idx_w)
        merged_layer.weight.data.copy_(torch.cat([qkv_w, idx_w], dim=0))

        def separate(x):
            return qkv_layer(x)[0], idx_layer(x)[0]

        def merged(x):
            y = merged_layer(x)[0]
            return y[:, : args.qkv_output_size], y[:, args.qkv_output_size:]

        return separate, merged, qkv_w.shape[0], merged_layer.weight.shape[0], notes

    # ---- production MXFP8 path -------------------------------------------
    from sglang.srt.layers.quantization.fp8_utils import dispatch_w8a8_mxfp8_linear

    if fp8 is None:
        raise RuntimeError(
            "the mxfp8 arm needs the checkpoint's F8_E4M3 codes and ue8m0 "
            "scales; pass --checkpoint (synthetic MXFP8 is not measured)")
    qkv_codes, qkv_scale, idx_codes, idx_scale = fp8
    if qkv_codes.dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"expected F8_E4M3 codes, got {qkv_codes.dtype}")

    backend, prep_weight, prep_scale = _mxfp8_preparers(torch)
    notes["backend"] = backend.value
    gemm = dispatch_w8a8_mxfp8_linear()

    w_qkv = prep_weight(qkv_codes).contiguous()
    w_idx = prep_weight(idx_codes).contiguous()
    s_qkv = prep_scale(qkv_scale)
    s_idx = prep_scale(idx_scale)
    # Merged arm is prepared the way a port would prepare it: concat first,
    # then the one layout pass over the merged tensor.
    w_merged = prep_weight(torch.cat([qkv_codes, idx_codes], dim=0)).contiguous()
    s_merged = prep_scale(torch.cat([qkv_scale, idx_scale], dim=0))
    notes["merged_scale_shape"] = list(s_merged.shape)

    # Does the layout commute with concatenation? If not, only a pre-prep
    # merge (module level, before process_weights_after_loading) is valid.
    try:
        post = torch.cat([s_qkv, s_idx], dim=0)
        same = (post.shape == s_merged.shape
                and torch.equal(post.view(torch.uint8), s_merged.view(torch.uint8)))
        notes["scale_layout_commutative"] = bool(same)
    except Exception as exc:  # different padded shapes -> not commutative
        notes["scale_layout_commutative"] = False
        notes["scale_layout_note"] = f"{type(exc).__name__}: {exc}"

    del qkv_codes, idx_codes, qkv_scale, idx_scale
    torch.cuda.empty_cache()

    def call(weight, scale):
        def inner(x_bf16):
            return gemm(x_bf16, weight, scale, None, None)

        return inner

    def separate(x):
        return (call(w_qkv, s_qkv)(x), call(w_idx, s_idx)(x))

    def merged(x):
        y = call(w_merged, s_merged)(x)
        return y[:, : args.qkv_output_size], y[:, args.qkv_output_size:]

    return separate, merged, w_qkv.shape[0], w_merged.shape[0], notes


def _make_inputs(m: int, k: int, torch):
    return torch.randn(m, k, dtype=torch.bfloat16, device="cuda")


def _time(call: Callable, m: int, k: int, torch, args) -> tuple:
    """(kernel_us, wall_us, iters, timed_with); graph replay where possible."""
    x = _make_inputs(m, k, torch)
    for _ in range(args.warmup):
        call(x)
    torch.cuda.synchronize()

    timed_with, graph = "graph", None
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call(x)
    except Exception as exc:
        timed_with = "eager"
        graph = None
        print(f"  graph capture unavailable ({type(exc).__name__}: {exc})",
              file=sys.stderr)

    def once():
        graph.replay() if graph is not None else call(x)

    once()
    torch.cuda.synchronize()

    iters, windows = max(args.iters, 5), 0
    while True:
        windows += 1
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            once()
        end.record()
        torch.cuda.synchronize()
        kernel_us = start.elapsed_time(end) * 1000.0 / iters
        t0 = time.perf_counter()
        for _ in range(iters):
            once()
            torch.cuda.synchronize()
        wall_us = (time.perf_counter() - t0) * 1e6 / iters
        if windows >= 2 ** (args.repeats - 1) or kernel_us * iters / 1000.0 > args.budget_ms:
            break
        iters *= 2
    del x
    return kernel_us, wall_us, iters, timed_with


def _count_launches(call: Callable, m: int, k: int, torch) -> tuple:
    from torch.profiler import ProfilerActivity, profile

    x = _make_inputs(m, k, torch)
    for _ in range(3):
        call(x)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            call(x)
        torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_time_total > 0]
    kernels = sorted({e.key for e in events})
    del x
    return len(events) // 10, kernels[:12]


def _equivalence(args, torch, weights) -> int:
    """Merged rows must equal separate rows; layout must survive concat."""
    rc = 0
    for mode in ("bf16", "mxfp8"):
        try:
            separate, merged, _sn, _mn, notes = _build_arms(
                args, torch, weights, mode, args.hidden_size)
        except Exception as exc:
            print(f"equivalence {mode}: skipped ({type(exc).__name__}: {exc})")
            continue
        x = _make_inputs(1, args.hidden_size, torch)
        a_q, a_i = separate(x)
        b_q, b_i = merged(x)
        tol = 1e-2 if mode == "bf16" else 5e-2
        ok_q = torch.allclose(a_q, b_q, atol=tol, rtol=tol)
        ok_i = torch.allclose(a_i, b_i, atol=tol, rtol=tol)
        print(f"equivalence {mode}: qkv={ok_q} indexer={ok_i} "
              f"max|d| qkv={(a_q.float() - b_q.float()).abs().max():.3e} "
              f"indexer={(a_i.float() - b_i.float()).abs().max():.3e} "
              f"backend={notes.get('backend', 'n/a')}")
        if "scale_layout_commutative" in notes:
            print(f"  scale layout commutes with concat: "
                  f"{notes['scale_layout_commutative']} "
                  f"(merged scale shape {notes.get('merged_scale_shape')}"
                  f"{'; ' + str(notes['scale_layout_note']) if 'scale_layout_note' in notes else ''})")
        rc |= 0 if (ok_q and ok_i) else 1
    return rc


def _report_gate(comparisons: list[Comparison], args) -> tuple:
    """Checks G1..G6 (microbench gate), deliberately NOT named C1..: the campaign
    already uses C1/C2/C4/C6 for concurrency levels in
    `docs/perf-2026-11-21/20-BENCH-PLAN.md`, and reusing those tokens for kernel
    conditions would mix two registers. Full-model acceptance afterwards reads the
    campaign fields (C1 decode, C2/C4 totals, prefill @D)."""
    print("\n== Abnahme-Kriterien ==")
    decode = [c for c in comparisons if c.m <= DECODE_MAX_M]
    if not decode:
        print("G1..G6: KEINE Messung im Decode-Bereich -- Gate nicht erfuellt")
        return False
    worst_kernel = min(c.speedup for c in decode)
    worst_wall = min(c.wall_speedup for c in decode)
    tiny = [c for c in decode if c.m <= 2]
    prefill = [c for c in comparisons if c.m > DECODE_MAX_M]
    g1 = worst_kernel >= 1.0
    g2 = worst_wall >= 1.0
    g3 = all(c.speedup >= 1.0 for c in tiny)
    g4 = all(c.speedup >= PREFILL_TOLERANCE for c in prefill)
    print(f"G1 Kernzeit-Beschleunigung >= 1.00 fuer alle M<=16: "
          f"{worst_kernel:.3f}x -> {'ok' if g1 else 'VERLETZT'}")
    print(f"G2 Wandzeit (Launch-Overhead enthalten) >= 1.00: {worst_wall:.3f}x -> "
          f"{'ok' if g2 else 'VERLETZT'}")
    print(f"G3 M<=2 ohne Regression: {'ok' if g3 else 'VERLETZT'}")
    print(f"G4 Prefill nicht unter {PREFILL_TOLERANCE}x: "
          f"{'ok' if g4 else 'VERLETZT'}{'' if prefill else ' (keine Messung)'}")
    with_launch = [c for c in comparisons if c.separate_launches is not None]
    if with_launch:
        g5 = all(c.merged_launches <= c.separate_launches for c in with_launch)
        print(f"G5 Geraetelaunches sinken: "
              f"{with_launch[0].separate_launches} -> {with_launch[0].merged_launches} "
              f"-> {'ok' if g5 else 'VERLETZT'}")
    else:
        g5 = None
        print("G5 nicht gemessen (--profile-launches fehlt)")
    g6 = args.json_out is not None
    print(f"G6 Zahlen aus diesem Lauf als JSON: {'ok' if g6 else 'FEHLT (--json-out)'}")
    checks = [g1, g2, g3, g4] + ([g5] if g5 is not None else []) + [g6]
    gate = all(checks)
    print(f"ERGEBNIS: {'bestanden' if gate else 'nicht bestanden'} -- "
          f"portiert wird nur bei bestandenem Gate, dann hinter default-off Flag")
    return gate


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        import torch
    except Exception as exc:
        print(f"ERROR: torch unavailable: {exc}", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("ERROR: no CUDA device; the launch-level gain is not measurable here",
              file=sys.stderr)
        return 2

    _publish_topology()
    torch.manual_seed(args.seed)

    weights = None
    if args.checkpoint:
        weights = _weights_checkpoint(args, torch, args.layer)
        source = weights["fp8"][0] if weights.get("fp8") else weights["bf16"][0]
        source_idx = (weights["fp8"][2] if weights.get("fp8")
                      else weights["bf16"][1])
        got = (source.shape[1], source.shape[0], source_idx.shape[0])
        if (args.hidden_size, args.qkv_output_size, args.indexer_output_size) != got:
            print(f"NOTE: checkpoint shapes {got} override CLI defaults",
                  file=sys.stderr)
        args.hidden_size, args.qkv_output_size, args.indexer_output_size = got
        print(f"weights: layer {args.layer} of {args.checkpoint}: hidden="
              f"{args.hidden_size} qkv_n={args.qkv_output_size} "
              f"indexer_n={args.indexer_output_size} "
              f"merged_n={args.qkv_output_size + args.indexer_output_size}")

    if args.self_check:
        return _equivalence(args, torch, weights)

    cap = torch.cuda.get_device_capability(0)
    print(f"device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})")
    try:
        from sglang.srt.layers.quantization.fp8_utils import (
            resolve_mxfp8_dense_gemm_backend,
        )

        print(f"mxfp8 dense backend (production): "
              f"{resolve_mxfp8_dense_gemm_backend().value}")
    except Exception as exc:
        print(f"mxfp8 dense backend: unresolved ({exc})")

    ms = _ints(args.m)
    if args.prefill_m:
        ms = list(dict.fromkeys(ms + _ints(args.prefill_m)))
    comparisons: list[Comparison] = []
    arms: list[ArmResult] = []
    failures = 0

    for mode in [x.strip() for x in args.modes.split(",") if x.strip()]:
        try:
            separate, merged, sep_n, merged_n, notes = _build_arms(
                args, torch, weights, mode, args.hidden_size)
        except Exception as exc:
            print(f"[{mode}] arms unavailable: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            failures += 1
            continue
        print(f"\n[{mode}] k={args.hidden_size} qkv_n={sep_n} "
              f"indexer_n={args.indexer_output_size} merged_n={merged_n} "
              f"backend={notes.get('backend', 'bf16 linear')}")
        print(f"{'m':>6} {'sep_us':>9} {'mrg_us':>9} {'kernel_x':>9} "
              f"{'sep_wall':>9} {'mrg_wall':>9} {'wall_x':>8} {'launch':>9} "
              f"{'timed':>6}")
        for m in ms:
            try:
                s_k, s_w, it, tw = _time(separate, m, args.hidden_size, torch, args)
                m_k, m_w, _it, tw2 = _time(merged, m, args.hidden_size, torch, args)
            except Exception as exc:
                print(f"{m:>6} FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
                failures += 1
                continue
            sep_l, mrg_l, sep_k, mrg_k = None, None, [], []
            if args.profile_launches and m == 1:
                sep_l, sep_k = _count_launches(separate, m, args.hidden_size, torch)
                mrg_l, mrg_k = _count_launches(merged, m, args.hidden_size, torch)
            arms.append(ArmResult(mode, False, m, sep_n, args.hidden_size, s_k, s_w,
                                  it, tw, sep_l, sep_k))
            arms.append(ArmResult(mode, True, m, merged_n, args.hidden_size, m_k, m_w,
                                  it, tw2, mrg_l, mrg_k))
            comparisons.append(Comparison(
                mode, m, merged_n, args.hidden_size, s_k, m_k,
                s_k / m_k if m_k else 0.0, s_w, m_w, s_w / m_w if m_w else 0.0,
                sep_l, mrg_l))
            print(f"{m:>6} {s_k:>9.2f} {m_k:>9.2f} "
                  f"{(s_k / m_k if m_k else 0):>9.3f} {s_w:>9.2f} {m_w:>9.2f} "
                  f"{(s_w / m_w if m_w else 0):>8.3f} "
                  f"{(str(sep_l) + '->' + str(mrg_l)) if sep_l else '-':>9} {tw:>6}")

    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    print(f"\npeak device memory this run: {peak_gib:.2f} GiB")

    if not comparisons:
        print("ERROR: keine Vergleichsmessung zustande gekommen", file=sys.stderr)
        return 1
    gate = _report_gate(comparisons, args)

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump({
                "device": torch.cuda.get_device_name(0),
                "capability": list(cap),
                "checkpoint": args.checkpoint,
                "layer": args.layer,
                "hidden_size": args.hidden_size,
                "qkv_output_size": args.qkv_output_size,
                "indexer_output_size": args.indexer_output_size,
                "arms": [asdict(a) for a in arms],
                "comparisons": [asdict(c) for c in comparisons],
                "gate_passed": bool(gate),
            }, fh, indent=2)
        print(f"json: {args.json_out}")
    return 0 if failures == 0 or comparisons else 1


if __name__ == "__main__":
    sys.exit(main())
