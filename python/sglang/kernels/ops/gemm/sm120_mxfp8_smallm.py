from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# SM120 small-M MXFP8 dense GEMM (see csrc/gemm/sm120_mxfp8_smallm.cuh).
#
# FlashInfer serves MXFP8 dense layers on SM120 with 128x128 CUTLASS tiles,
# which waste most of each tile at decode M (4-64 rows) and launch too few
# CTAs for N=2560 projections. This kernel uses swap-AB block-scaled MMA with
# 16 weight rows per warp and an 8..64 token tile.
#
# kWK == 1 accumulates every output over K in one sequential k32 chain
# (bit-identical to the CUTLASS path). kWK > 1 splits K inside a CTA and adds
# the partial sums in fixed order: deterministic, but not bit-identical.

_KT = 128
_MAX_M = 64


def _token_tile(m: int) -> int:
    for t in (8, 16, 32, 64):
        if m <= t:
            return t
    raise ValueError(m)


def _config(m: int, n: int, k: int, allow_splitk: bool) -> Tuple[int, int, int, int]:
    """(warps_n, warps_k, token_tile, stages); tuned on RTX PRO 6000 for the
    Qwen3.8-Flash-Next MXFP8 projections."""
    mt = _token_tile(m)
    stages = 6 if mt <= 16 else 4
    if allow_splitk and n < 8192:
        kc = k // _KT
        wk = 4 if kc % 4 == 0 and k >= 2048 else (2 if kc % 2 == 0 and k >= 2048 else 1)
        if wk > 1:
            return 1, wk, mt, stages if mt <= 16 else 3
    if n >= 8192:
        return 4, 1, mt, stages if mt <= 16 else 3
    wn = 1 if mt == 8 else 4
    if n % (16 * wn):
        wn = 1
    return wn, 1, mt, stages


def max_m(n: int, k: int, allow_splitk: bool) -> int:
    """Largest M where the small-M kernel beats FlashInfer CUTLASS (microbench)."""
    if n >= 8192:
        return 32
    if k <= 1024:
        return 64
    return 32 if allow_splitk else 16


def use_mxfp8_smallm(m: int, n: int, k: int, mode: int) -> bool:
    return mxfp8_smallm_supported(m, n, k) and m <= max_m(n, k, mode == 2)


@cache_once
def _jit_module(wn: int, wk: int, mt: int, stages: int) -> Module:
    args = make_cpp_args(wn, wk, mt, stages)
    return load_jit(
        "sm120_mxfp8_smallm",
        *args,
        cuda_files=["gemm/sm120_mxfp8_smallm.cuh"],
        cuda_wrappers=[("run", f"sglang::Sm120Mxfp8SmallMKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def mxfp8_smallm_supported(m: int, n: int, k: int) -> bool:
    return 1 <= m <= _MAX_M and n % 64 == 0 and k % _KT == 0 and (k // 32) % 4 == 0


def sm120_mxfp8_smallm_gemm(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    allow_splitk: bool = False,
    config: Optional[Tuple[int, int, int, int]] = None,
) -> torch.Tensor:
    """y[M, N] bf16 from x[M, K] e4m3 + linear ue8m0 x_scale[M, K/32] and
    w[N, K] e4m3 + linear ue8m0 w_scale[N, K/32]."""
    m, k = x_fp8.shape
    n = w_fp8.shape[0]
    cfg = config or _config(m, n, k, allow_splitk)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_fp8.device)
    _jit_module(*cfg).run(x_fp8, x_scale, w_fp8, w_scale, out)
    return out


def smallm_mode() -> int:
    """0 = off, 1 = exact (no split-K), 2 = split-K allowed (not bit-exact)."""
    return int(os.environ.get("SGLANG_MXFP8_SMALLM", "0") or 0)
