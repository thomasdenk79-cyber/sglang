# SPDX-License-Identifier: Apache-2.0
"""qfuse decode-size NVFP4 W4A4 MoE kernels for SM120 (Qwen3.8-Flash-Next shapes).

Ported from Lesilva/qwen38-flashnext-nvfp4-kv ``extras/qfuse`` (Apache-2.0); see
``kernels/jit/csrc/moe/qfuse/NOTICE``. Two kernels replace FlashInfer CUTLASS for
small row counts:

- ``qf_moe`` (``nvfp4_moe_decode``): 2-kernel dp4a path for 1..16 rows; same W4A4
  recipe as CUTLASS but different rounding (rel. L2 ~5e-3).
- ``qf_moe_tc`` (``nvfp4_moe_tc_decode``): SM120 block-scaled FP4 tensor-core path
  for 1..64 rows, bitwise equal to ``cutlass_fused_moe(use_fused_finalize=False)``.

Both consume the operands CUTLASS gets: ``[up; gate]`` packed FP4 weights, the
128x4-swizzled E4M3 block scales the ModelOpt loader produces (CSF-decoded scales
are byte-identical before the swizzle), per-expert alphas and the scalar or
per-expert activation global scales.

Environment (read once at import; everything is off unless ``QFUSE=on``):

  QFUSE                    on | off (default)
  QFUSE_MOE_MAX_T          rows handled by qf_moe, 0..16 (default 8; 0 disables it)
  QFUSE_MOE_TC             1 (default) enables qf_moe_tc
  QFUSE_MOE_TC_MIN_T/MAX_T row range of qf_moe_tc (default 9..64)
  QFUSE_VERIFY             1 (default): compare each layer once against CUTLASS
                           outside graph capture before taking the fast path
  SGLANG_QFUSE_BUILD_DIR   JIT build directory (default: torch extensions dir)
  SGLANG_QFUSE_TRACE       1: log each distinct (rows, capture, route/skip reason)
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Optional

import torch

logger = logging.getLogger(__name__)

H, I, TOPK, NUM_EXPERTS = 2560, 640, 10, 512
QF_TOL = 0.05


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(os.environ.get(name, str(default)))))


ENABLED = os.environ.get("QFUSE", "off").strip().lower() in ("1", "on", "true")
MAX_T = _env_int("QFUSE_MOE_MAX_T", 8, 0, 16)
TC_ON = os.environ.get("QFUSE_MOE_TC", "1").strip().lower() in ("1", "on", "true")
TC_MIN_T = _env_int("QFUSE_MOE_TC_MIN_T", 9, 1, 64)
TC_MAX_T = _env_int("QFUSE_MOE_TC_MAX_T", 64, TC_MIN_T, 64)
VERIFY = os.environ.get("QFUSE_VERIFY", "1") != "0"

_verified: dict[tuple[str, int], bool] = {}
_prealloc_device: list = [None]


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load

    from sglang.kernels.jit.utils import KERNEL_PATH

    src = KERNEL_PATH / "csrc" / "moe" / "qfuse"
    build_dir = os.environ.get("SGLANG_QFUSE_BUILD_DIR")
    if build_dir:
        os.makedirs(build_dir, exist_ok=True)
    return load(
        name="sglang_qfuse_moe",
        sources=[str(src / f) for f in ("bind.cpp", "qf_moe.cu", "qf_moe_tc.cu")],
        build_directory=build_dir,
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_120a,code=sm_120a",
            "--use_fast_math",
            "-lineinfo",
        ],
        verbose=os.environ.get("SGLANG_QFUSE_BUILD_VERBOSE", "0") == "1",
    )


def prealloc(like: torch.Tensor, max_t: Optional[int] = None) -> None:
    """Allocate the persistent scratch of both kernels (must run outside capture)."""
    if _prealloc_device[0] == like.device and max_t is None:
        return
    ext = _extension()
    ext.nvfp4_moe_prealloc(like, max(max_t or MAX_T, 8))
    ext.nvfp4_moe_tc_prealloc(like)
    _prealloc_device[0] = like.device


def nvfp4_moe_decode(x, ids, weights, w13, w2, scales) -> torch.Tensor:
    """qf_moe: ``scales`` is the 6-entry CUTLASS ``quant_scales`` list."""
    return _extension().nvfp4_moe_decode(
        x.contiguous(),
        ids.to(torch.int32).contiguous(),
        weights.to(torch.float32).contiguous(),
        w13.view(torch.uint8),
        scales[1].view(torch.uint8),
        scales[2],
        scales[0],
        w2.view(torch.uint8),
        scales[4].view(torch.uint8),
        scales[5],
        scales[3],
    )


def nvfp4_moe_tc_decode(x, ids, weights, w13, w2, scales) -> torch.Tensor:
    """qf_moe_tc: bitwise equal to CUTLASS with the unfused finalize."""
    return _extension().nvfp4_moe_tc_decode(
        x.contiguous(),
        ids.to(torch.int32).contiguous(),
        weights.to(torch.float32).contiguous(),
        w13.view(torch.uint8),
        scales[1].view(torch.uint8),
        scales[2],
        scales[0],
        w2.view(torch.uint8),
        scales[4].view(torch.uint8),
        scales[5],
        scales[3],
    )


def select(num_tokens: int) -> Optional[str]:
    if TC_ON and TC_MIN_T <= num_tokens <= TC_MAX_T:
        return "tc"
    if 1 <= num_tokens <= MAX_T:
        return "qf"
    return None


def shape_mismatch(x, w13, w2, scales, ids, weights, output_dtype) -> Optional[str]:
    """Name of the first unsupported operand property, or None when qfuse fits."""
    w13, w2 = w13.view(torch.uint8), w2.view(torch.uint8)
    num_experts = w13.shape[0]
    checks = (
        ("x", x.ndim == 2 and x.is_cuda and x.shape[1] == H),
        ("dtype", x.dtype == output_dtype == torch.bfloat16),
        ("w13", tuple(w13.shape) == (NUM_EXPERTS, 2 * I, H // 2)),
        ("w2", tuple(w2.shape) == (NUM_EXPERTS, H, I // 2)),
        ("topk", ids.ndim == 2 and tuple(ids.shape) == (x.shape[0], TOPK)),
        ("weights", tuple(weights.shape) == tuple(ids.shape)),
        ("w13_sf", scales[1].view(torch.uint8).numel() == num_experts * 2 * I * H // 16),
        ("w2_sf", scales[4].view(torch.uint8).numel() == num_experts * H * I // 16),
        ("alpha", scales[2].numel() == num_experts and scales[5].numel() == num_experts),
        ("gs", scales[0].numel() in (1, num_experts) and scales[3].numel() in (1, num_experts)),
        ("gs_dtype", scales[0].dtype == scales[3].dtype == torch.float32),
    )
    for name, ok in checks:
        if not ok:
            return name
    return None


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    ref_f, got_f = ref.float(), got.float()
    return float((got_f - ref_f).norm() / ref_f.norm().clamp_min(1e-30))


def try_qfuse_moe(
    x, w13, w2, scales, ids, weights, *, output_dtype, stock, before_launch=None
):
    """Run qfuse for eligible decode-size calls.

    Returns ``(result, reason)``; ``result`` is None when the caller must fall back.
    ``stock`` is a zero-argument callable producing the CUTLASS result; it is used
    for the one-time per-layer verification, which must happen on an eager call
    before CUDA-graph capture of that row count. ``before_launch`` runs right
    before any kernel launch (e.g. routing masks CUTLASS applies in its prologue).
    """
    path = select(x.shape[0])
    if path is None:
        return None, "skip:rows"
    bad = shape_mismatch(x, w13, w2, scales, ids, weights, output_dtype)
    if bad is not None:
        return None, "skip:" + bad
    capturing = torch.cuda.is_current_stream_capturing()
    if _prealloc_device[0] != x.device:
        if capturing:
            return None, "skip:capture_before_prealloc"
        prealloc(x)
    run = nvfp4_moe_tc_decode if path == "tc" else nvfp4_moe_decode
    key = (path, w13.data_ptr())
    ok = _verified.get(key) if VERIFY else True
    if ok is None:
        if capturing:
            return None, "skip:capture_unverified"
        if before_launch is not None:
            before_launch()
        ref = stock()
        got = run(x, ids, weights, w13, w2, scales)
        if path == "tc":
            ok = torch.equal(got, ref)
            err = 0.0 if ok else _rel_l2(got, ref)
        else:
            err = _rel_l2(got, ref)
            ok = bool(err <= QF_TOL)
        _verified[key] = ok
        logger.info(
            "qfuse %s layer %#x rows=%d verified=%s rel_l2=%.3g",
            path, key[1], x.shape[0], ok, err,
        )
        return ref, "verify:" + path
    if not ok:
        return None, "skip:rejected"
    if before_launch is not None:
        before_launch()
    return run(x, ids, weights, w13, w2, scales), path
