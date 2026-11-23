# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Softmax top-k router on 32-bit packed keys (SGLANG_ROUTER_FAST_TOPK=1).

Port of the donor path (aiueo52/sglang-rtxpro6000 @ flash-next-fast,
``python/sglang/kernels/ops/moe/moe_router_softmax_fast.py``, Apache-2.0),
aggregate diff ``patches/sglang/perf-1027-core.diff``. The kernel body is
unchanged; four ports of this tree's conventions are recorded here:

* PDL follows this tree's fork-kernel convention: ``USE_PDL`` and
  ``launch_pdl`` come from :func:`sglang.kernels.triton_pdl.triton_pdl_enabled`
  (``SGLANG_TRITON_PDL``, default off) and the body uses the shared
  :func:`pdl_wait` / :func:`pdl_trigger` helpers, instead of the donor's
  import-time ``is_arch_support_pdl()``. Off, the PTX and launch config are
  identical to the un-instrumented kernel.
* ``bias=None`` (what this tree's ``fused_topk`` softmax path hands the Triton
  router) is accepted by both entry points and resolved to a cached all-zero
  fp32 buffer here; the donor's zero-bias cache lived in ``topk.py``, which
  this tree does not need to touch because the softmax path already passes
  ``None`` rather than allocating ``torch.zeros`` per call.
* :func:`covered` additionally requires ``128 < N <= 512``: only for
  ``256 <= BLOCK_N <= 512`` does this tree's ``_router_triton_kernel`` run the
  same one-warp-per-row layout (``BLOCK_M == 1``, ``num_warps == 1``) that the
  packed-key selection mirrors. Outside that window the reference tiles four
  rows per program and the fp32 row-sum order is not guaranteed, so those
  shapes stay on the Triton router.
* The flag is read through the ``sglang.srt.environ`` registry by the caller.

Same weights and ids as the Triton router (``moe_fused_gate(..., scoring_func="softmax")``), bit for
bit, for the call ``fused_topk`` makes on CUDA: bf16 logits, the fp32 zero bias, no shared experts /
groups / softcap / scaling, ``129 <= num_experts <= 512``, one warp per row.

``_router_triton_kernel`` picks each expert with three dependent warp reductions: the max of the
biased logits, the lowest lane among the maxima and a masked sum that fetches the winner's weight.
With bf16 logits and a zero bias, ``biased = float(logit) + 0.0`` is a bf16 value (-0.0 becomes
+0.0), so the order of the logits is the order of the high halves of their fp32 bits, and each logit
packs with its inverted lane into one int32,

    key = v << 9 | (511 - lane),  v = 2 * (order-preserving int16 of the high half)

One int32 max per pick (15 in-thread max.s32 and one redux.sync.max.s32) gives the winner and the
tie-break, and the winner's weight is recomputed from the float decoded out of the key with the
instructions the Triton router uses for every lane (fsub, fmul by log2e + ex2.approx, div.full).

Why the results are identical:
  * the row max, the row sum and the routed sum are the Triton router's code on the same layout,
    so they reduce in the same order;
  * key order is float order with ties broken by the lower lane; NaN, which the Triton router
    floors to -1e30 for the ranking, gets the odd v between bf16 0xF14A and 0xF149, the two
    neighbours of -1e30;
  * a NaN logit makes the row sum, so every weight of the row, NaN in both kernels.
Checked bit for bit against the Triton router (donor record; this tree's GPU
parity gate re-checks it against this tree's reference kernel).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.triton_pdl import pdl_trigger, pdl_wait, triton_pdl_enabled

#: Widest row the packed key can encode: lo occupies the low 9 bits
#: (511 - lane), as the Triton router's single-warp limit.
MAX_EXPERTS = 512
#: Narrowest row that keeps this tree's reference router on the mirrored
#: one-warp-per-row layout (BLOCK_N = next_power_of_2(N) >= 256). See module
#: docstring; outside (MIN_EXPERTS, MAX_EXPERTS] the Triton router is used.
MIN_EXPERTS = 129

# Cached all-zero fp32 bias per (num_experts, device). The reference softmax
# router zeroes the bias in registers (HAS_BIAS=False); loading zeros here is
# the same value per lane, so the two kernels still see identical biased
# logits. Filled during warmup, so capture never allocates.
_ZERO_BIAS_CACHE: dict[Tuple[int, torch.device], torch.Tensor] = {}


def _get_zero_bias(num_experts: int, device: torch.device) -> torch.Tensor:
    key = (num_experts, device)
    zero_bias = _ZERO_BIAS_CACHE.get(key)
    if zero_bias is None:
        zero_bias = torch.zeros(num_experts, dtype=torch.float32, device=device)
        _ZERO_BIAS_CACHE[key] = zero_bias
    return zero_bias


@triton.jit
def _router_softmax_fast32_kernel(
    scores_ptr,  # [M, N] bf16 router logits
    bias_ptr,  # [N] fp32 zeros
    out_weights_ptr,  # [M, K] fp32
    out_indices_ptr,  # [M, K] int32
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    USE_PDL: tl.constexpr,
    stride_sm,
    stride_sn,
    stride_wm,
    stride_wk,
    stride_im,
    stride_ik,
):
    # ---- _router_triton_kernel, SCORING_FUNC == 2 (softmax), BLOCK_M == 1 ----
    pid = tl.program_id(0)
    offs_m = pid * 1 + tl.arange(0, 1)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)

    pdl_wait(USE_PDL)

    row_ptr = scores_ptr + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn
    mask2d = mask_m[:, None] & mask_n[None, :]
    scores = tl.load(row_ptr, mask=mask2d, other=0.0).to(tl.float32)

    logit = scores
    biased = logit + bias[None, :]
    biased = tl.where(mask_n[None, :], biased, -float("inf"))
    row_max = tl.max(biased, axis=1)[:, None]  # [1, 1]
    exp_row = tl.where(mask_n[None, :], tl.exp(biased - row_max), 0.0)
    row_sum = tl.sum(exp_row, axis=1)[:, None]  # [1, 1]

    biased = tl.where(mask_n[None, :], biased, -float("inf"))

    # ---- 32-bit keys ----
    bits = biased.to(tl.int32, bitcast=True)
    h = bits >> 16  # sign-extended high half (the bf16 pattern)
    s = h ^ ((h >> 15) & 0x7FFF)  # order-preserving int16
    # NaN -> the slot of the Triton router's -1e30 floor: 2 * int16order(0xF149) - 1
    v = tl.where(biased == biased, s * 2, -58005)
    lo = (BLOCK_N - 1) - offs_n  # lower lane -> larger key on ties
    keys = (v << 9) | lo[None, :]
    gone = tl.full([1, BLOCK_N], -2147483648, tl.int32)

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    selected_vals = tl.zeros([1, BLOCK_K], dtype=tl.float32)
    selected_idx = tl.zeros([1, BLOCK_K], dtype=tl.int32)
    cur = keys
    for k in tl.static_range(K):
        kmax = tl.max(cur, axis=1)[:, None]  # [1, 1] int32
        cur = tl.where(cur == kmax, gone, cur)
        win_lane = (BLOCK_N - 1) - (kmax & 511)
        wv = kmax >> 9
        ws = wv >> 1
        wh = ws ^ ((ws >> 15) & 0x7FFF)
        wb = (wh << 16).to(tl.float32, bitcast=True)
        wb = tl.where((wv & 1) != 0, -1e30, wb)
        win_activated = (
            tl.exp(wb - row_max) / row_sum
        )  # the Triton router's activated[win]
        slot = offs_k[None, :] == k
        selected_vals = tl.where(slot, win_activated, selected_vals)
        selected_idx = tl.where(slot, win_lane, selected_idx)

    routed_sum = tl.sum(tl.where(mask_k[None, :], selected_vals, 0.0), axis=1)[:, None]

    pdl_trigger(USE_PDL)

    if RENORMALIZE:
        norm = tl.where(routed_sum > 0.0, routed_sum, 1.0)
        selected_vals = selected_vals / norm

    out_w_ptr = (
        out_weights_ptr + offs_m[:, None] * stride_wm + offs_k[None, :] * stride_wk
    )
    out_i_ptr = (
        out_indices_ptr + offs_m[:, None] * stride_im + offs_k[None, :] * stride_ik
    )
    store_mask = mask_m[:, None] & mask_k[None, :]
    tl.store(out_w_ptr, selected_vals, mask=store_mask)
    tl.store(out_i_ptr, selected_idx, mask=store_mask)


def covered(scores: torch.Tensor, bias: Optional[torch.Tensor], topk: int) -> bool:
    """bf16 logits, fp32 zero bias (or None), one warp per row.

    Mirrors the donor predicate, plus this tree's layout window: the reference
    ``_router_triton_kernel`` only runs the same one-warp-per-row shape the
    packed key mirrors when ``256 <= next_power_of_2(N) <= 512``, i.e.
    ``MIN_EXPERTS <= N <= MAX_EXPERTS``. ``bias=None`` is the softmax path's
    spelling of an all-zero bias.
    """
    if bias is not None and (
        bias.dim() != 1
        or bias.dtype != torch.float32
        or scores.dim() != 2
        or scores.size(1) != bias.size(0)
    ):
        return False
    return (
        scores.dim() == 2
        and scores.dtype == torch.bfloat16
        and MIN_EXPERTS <= scores.size(1) <= MAX_EXPERTS
        and 0 < int(topk) <= scores.size(1)
    )


def route_softmax_fast(
    scores: torch.Tensor,
    zero_bias: Optional[torch.Tensor],
    topk: int,
    renormalize: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """moe_fused_gate(scores, None, topk, "softmax", renormalize=renormalize) for the
    softmax call fused_topk makes on CUDA. The caller checks covered()."""
    M, N = scores.shape
    weights = torch.empty((M, topk), dtype=torch.float32, device=scores.device)
    indices = torch.empty((M, topk), dtype=torch.int32, device=scores.device)
    if M == 0:
        # The Triton router returns the freshly sized empties here too.
        return weights, indices
    bias = zero_bias if zero_bias is not None else _get_zero_bias(N, scores.device)
    use_pdl = triton_pdl_enabled()
    extra = {"launch_pdl": True} if use_pdl else {}
    _router_softmax_fast32_kernel[(M,)](
        scores,
        bias,
        weights,
        indices,
        M,
        N=N,
        K=topk,
        BLOCK_N=triton.next_power_of_2(N),
        BLOCK_K=triton.next_power_of_2(topk),
        RENORMALIZE=bool(renormalize),
        USE_PDL=use_pdl,
        stride_sm=scores.stride(0),
        stride_sn=scores.stride(1),
        stride_wm=weights.stride(0),
        stride_wk=weights.stride(1),
        stride_im=indices.stride(0),
        stride_ik=indices.stride(1),
        num_warps=1,
        **extra,
    )
    return weights, indices
