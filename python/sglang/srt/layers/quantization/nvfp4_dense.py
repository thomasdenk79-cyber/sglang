# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
#
# Semantic port for R01/G-DENSE onto U01 pin 0fde0356cc44bca9a7727a3a2e2c2d10cd5bd30f.
# Source: sglang-donor-nvfp4-clean-run @ cd706a13185ea2fbc46fb78b65ef9d1dbb289a20
# (member commits 6a0b3cc, 0c5c344, e8dfffc, cd706a1; shape guard 64e0fbe;
# stream guard 7b02bf9), Apache-2.0. P0.2 and P0.2b are deliberately NOT ported:
# there is no FP8 prefill branch, no legacy FP8 prefill switch and no FP8 weight cache.
# Defaults are b12x backend and MIN_M=1024 (frozen protocol), not the source's
# auto/0 development defaults.

"""Load-time NVFP4 packing for dense weights, with an on-disk cache.

Used by the N1 stages to move a dense FP8 weight-only path to the NVFP4 format the
experts already use (see `w4a16_nvfp4_gemv`).

Two things this module exists to get right:

**Quantise from BF16, not from FP8.** By the time the EAGLE worker reaches the draft
head, `Fp8LinearMethod.process_weights_after_loading` has already replaced the target's
`lm_head.weight` in place, so the obvious implementation would quantise the *already
FP8* rows and compound two lossy steps. Measured on the real head, that costs ~2 points
of argmax agreement against quantising from BF16 (N1_LOG.md 4). So the rows are re-read
straight from the checkpoint shard instead -- `safetensors` slices lazily, so only the
rows that are wanted are ever materialised and there is no 1.27 GB transient.

**Cache the packed result.** Packing 49152x2560 costs a few seconds and is entirely
deterministic, so it is written next to the token map under a key derived from the
model shard's identity, the tensor name, and the exact row set. Any change to the model
directory, the tensor, or the token map yields a different key, so a stale cache cannot
be picked up silently.

**Format strategy.** Format conversions are the expensive part, so each path fixes
where a conversion happens rather than converting in the hot loop:

* decode (default): BF16 activations x packed FP4 weight + row-major e4m3 block
  scales -> custom FP4 GEMV. Weight stays FP4 in VRAM.
* native G-DENSE prefill (switch-gated, off by default): activations are quantized
  to FP4 per call (`fp4_quantize`); the weight stays the *same* packed FP4 tensor,
  with one extra 128x4-swizzled copy of the (small) block scales made at load time.
  `mm_fp4` then runs a native FP4 GEMM. No dequant, no second weight, no FP8 copy,
  no host sync.

The rejected P0.2/P0.2b FP8-dequant paths are not present in this port.
"""

import hashlib
import json
import logging
import os
from typing import Optional, Sequence

import torch

from sglang.srt.layers.quantization.dequantization import dequantize_nvfp4
from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import (
    FP4_SCALE_BLOCK,
    quantize_nvfp4,
)

logger = logging.getLogger(__name__)

#: Where packed weights are cached. Defaults to the user's application cache.
CACHE_DIR = os.environ.get(
    "SGLANG_NVFP4_CACHE_DIR",
    os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "flash-next-fast", "nvfp4"),
)


def _env_flag(name: str, default: str = "0") -> bool:
    """Parse a boolean switch the same way as the other fork-local flags."""
    return os.environ.get(name, default).lower() in ("1", "true", "yes", "on")


#: G-DENSE: native NVFP4/W4A4 block-scaled GEMM for large-M prefill via
#: FlashInfer `mm_fp4`. Keeps the weight in FP4 end-to-end (no dequant, no FP8
#: copy) and follows `modelopt_quant.py:2147-2175`. Off by default.
#: P0.2 / P0.2b (FP8 dequant/cache) were rejected and are not in this port.
NATIVE_FP4_ENV = "SGLANG_NVFP4_DENSE_PREFILL_NATIVE"

#: The earlier P0.2c spelling is deliberately NOT accepted: that switch named
#: the rejected FP8-heavy variant. Only the canonical `..._NATIVE` flag
#: (off by default) activates this port.
#: Explicit FlashInfer backend for the native path. The frozen G-DENSE protocol
#: names `b12x`; keep it as an env override so Phase A can still compare backends,
#: but never fall back to an implicit `auto` heuristic at this pin.
NATIVE_BACKEND_ENV = "SGLANG_NVFP4_DENSE_PREFILL_NATIVE_BACKEND"

#: Phase A MIN-M gate: minimum M at which the native FP4 GEMM is worth using.
#: The frozen candidate uses the measured GEMV↔GEMM crossover of 1024; do not
#: lower it (0 would ungatedly route short prefills to the native GEMM).
NATIVE_MIN_M_ENV = "SGLANG_NVFP4_DENSE_PREFILL_NATIVE_MIN_M"
#: CUDA sm_120 uses e4m3fn (finite max 448), not ROCm e4m3fnuz (max 224).
_FP8_E4M3 = torch.float8_e4m3fn


def _native_fp4_helpers():
    """FlashInfer's native-NVFP4 primitives, or None. Lazy and fail-closed.

    We call ``mm_fp4`` directly rather than sglang's ``fp4_gemm`` wrapper: the
    wrapper takes its backend from the global FP4 config, which resolves to
    ``flashinfer_cutlass`` on SM120 (``is_sm100_supported()`` is SM100-only, so
    ``cute-dsl`` is never selected here). Calling directly keeps the backend
    explicit and lets Phase A benchmark b12x vs CUTLASS on the same weights.
    Both consume the 128x4 swizzled scale layout that ``fp4_quantize`` /
    ``block_scale_interleave`` produce.
    """
    try:
        from flashinfer import block_scale_interleave, fp4_quantize, mm_fp4
    except Exception as exc:
        logger.debug("NVFP4 dense: native FP4 GEMM unavailable: %s", exc)
        return None
    return fp4_quantize, mm_fp4, block_scale_interleave


#: Frozen G-DENSE candidate values; the source used development defaults auto/0.
_NATIVE_BACKEND_DEFAULT = "b12x"
_NATIVE_MIN_M_DEFAULT = 1024


def _native_fp4_backend() -> str:
    """Explicit FlashInfer backend (b12x by default) for reproducible runs."""
    return os.environ.get(NATIVE_BACKEND_ENV, _NATIVE_BACKEND_DEFAULT).strip().lower()


def _native_min_m() -> int:
    """Measured GEMV↔GEMM crossover gate; never silently lower it to 0.

    A bad value (non-numeric or negative) falls back to the frozen 1024 gate, so
    a misconfiguration cannot silently enable ungated short-prefill native GEMM.
    """
    try:
        value = int(os.environ.get(NATIVE_MIN_M_ENV, str(_NATIVE_MIN_M_DEFAULT)).strip())
    except (TypeError, ValueError):
        return _NATIVE_MIN_M_DEFAULT
    return max(_NATIVE_MIN_M_DEFAULT, value)


def _native_fp4_enabled() -> bool:
    """Canonical flag, with the handover's earlier spelling as an alias."""
    return _env_flag(NATIVE_FP4_ENV)


def _index_path(model_dir: str) -> Optional[str]:
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        p = os.path.join(model_dir, name)
        if os.path.exists(p):
            return p
    return None


def find_shard(model_dir: str, tensor_name: str) -> str:
    """Absolute path of the safetensors shard holding `tensor_name`.

    Prefers the index json; falls back to opening each shard's header, which is cheap
    because `safe_open` reads only the metadata block.
    """
    idx = _index_path(model_dir)
    if idx is not None:
        with open(idx) as f:
            wm = json.load(f).get("weight_map", {})
        if tensor_name in wm:
            return os.path.join(model_dir, wm[tensor_name])
    from safetensors import safe_open

    shards = sorted(
        os.path.join(model_dir, f)
        for f in os.listdir(model_dir)
        if f.endswith(".safetensors")
    )
    for p in shards:
        with safe_open(p, framework="pt", device="cpu") as fh:
            if tensor_name in fh.keys():
                return p
    raise FileNotFoundError(f"{tensor_name} not found in any shard under {model_dir}")


def _shard_sig(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.basename(path)}:{st.st_size}:{int(st.st_mtime)}"


def _rows_sig(rows: Optional[torch.Tensor]) -> str:
    if rows is None:
        return "all"
    r = rows.detach().to("cpu", torch.int64).contiguous()
    h = hashlib.sha256(r.numpy().tobytes()).hexdigest()[:16]
    return f"{r.numel()}-{h}"


def cache_key(model_dir: str, tensor_name: str, rows: Optional[torch.Tensor]) -> str:
    shard = find_shard(model_dir, tensor_name)
    raw = "|".join(
        [os.path.realpath(model_dir), tensor_name, _shard_sig(shard), _rows_sig(rows)]
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def read_bf16_rows(
    model_dir: str, tensor_name: str, rows: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """`tensor_name`'s rows straight from the checkpoint, in its stored dtype.

    `get_slice` keeps this lazy: for a row subset only those rows are read off disk, so
    the peak transient is the subset, not the whole [248320, 2560] tensor.
    """
    from safetensors import safe_open

    path = find_shard(model_dir, tensor_name)
    with safe_open(path, framework="pt", device="cpu") as fh:
        if rows is None:
            return fh.get_tensor(tensor_name)
        sl = fh.get_slice(tensor_name)
        idx = rows.detach().to("cpu", torch.int64)
        # One contiguous read per row; the hot map is ~49k rows of 5 KB, ~250 MB total.
        return torch.cat([sl[int(i) : int(i) + 1, :] for i in idx.tolist()], dim=0)


def build_or_load(
    model_dir: str,
    tensor_name: str,
    rows: Optional[torch.Tensor] = None,
    device: str = "cuda",
    label: str = "",
):
    """-> (wq [N, K/2] uint8, bs [N, K/16] uint8 e4m3, gscale [1] fp32), all on `device`.

    Deterministic: same shard + same row set -> byte-identical output, which is what
    makes the cache safe and the offline acceptance measurement transferable.
    """
    import time

    key = cache_key(model_dir, tensor_name, rows)
    path = os.path.join(CACHE_DIR, f"{tensor_name.replace('/', '_')}.{key}.pt")
    tag = label or tensor_name
    if os.path.exists(path):
        t0 = time.time()
        blob = torch.load(path, map_location=device, weights_only=True)
        logger.info(
            "NVFP4 %s: loaded packed weight from cache in %.2fs (%s)",
            tag, time.time() - t0, os.path.basename(path),
        )
        return blob["wq"], blob["bs"], blob["gscale"]

    t0 = time.time()
    w = read_bf16_rows(model_dir, tensor_name, rows)
    t_read = time.time() - t0
    t0 = time.time()
    # Packed on the CPU, then only the *packed* tensors go to the device. The server
    # runs at mem_fraction 0.935 and reaches this with ~2 GB of VRAM free, while the
    # full target head would need 1.27 GB bf16 + an fp32 working set on top of it.
    # The packed result is 0.5625 B/element, and host RAM is not the constraint here.
    wq, bs, gscale = quantize_nvfp4(w)
    del w
    wq, bs, gscale = wq.to(device), bs.to(device), gscale.to(device)
    t_pack = time.time() - t0
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    torch.save(
        {"wq": wq.cpu(), "bs": bs.cpu(), "gscale": gscale.cpu()}, tmp
    )
    os.replace(tmp, path)  # atomic, so two concurrent starts cannot read a partial file
    logger.info(
        "NVFP4 %s: packed %s from BF16 in %.2fs (read %.2fs) -> %s",
        tag, tuple(wq.shape), t_pack, t_read, os.path.basename(path),
    )
    return wq, bs, gscale


# ---------------------------------------------------------------------------
# Serving-side linear method
# ---------------------------------------------------------------------------

#: Rows dequantised at a time in the non-native large-M fallback, bounding its
#: transient. Kept from the donor's BF16 fallback; no FP8 dequant is performed.
_FALLBACK_ROW_CHUNK = 16384
#: Up to this many rows, the fallback loops the GEMV instead of dequantising; this is
#: the CUDA-graph-captured draft-extend regime, where a dequant is not capture-safe.
_CHUNK_M_MAX = 128


class NVFP4DenseLinearMethod:
    """Weight-only NVFP4 for an lm_head, matching the dispatch in `logits_processor`.

    `_compute_lm_head` needs exactly three things of a quant method: the layer must have
    a `.weight` attribute, `apply(layer, x, bias)` must return logits, and the optional
    `apply_into(layer, x, out, bias)` may write straight into the shared fp32 next-token
    buffer (returning None to decline). The packed tensors live on the *layer*
    (`nvfp4_wq` / `nvfp4_bs` / `nvfp4_gscale`), following the convention the FP8 method
    uses for `weight_scale`, so one method instance can serve several layers.

    `layer.weight` is set to the packed codes. Nothing downstream interprets the draft
    head's `.weight` shape -- the FP8 path already stores it transposed as [K, H] -- but
    the attribute has to exist for `should_apply_lm_head_quant_method` to say yes.
    """

    def __init__(self, name: str = "lm_head"):
        self.name = name

    @staticmethod
    def attach(layer, wq, bs, gscale) -> None:
        layer.nvfp4_wq = wq
        layer.nvfp4_bs = bs
        layer.nvfp4_gscale = gscale

    @staticmethod
    def _ok(layer, x) -> bool:
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import _m_limit

        return (
            getattr(layer, "nvfp4_wq", None) is not None
            and x.dim() == 2
            and x.shape[0] <= _m_limit()
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.stride(1) == 1
        )

    def apply(self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None):
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import w4a16_nvfp4_gemv

        if self._ok(layer, x):
            y = w4a16_nvfp4_gemv(x, layer.nvfp4_wq, layer.nvfp4_bs, layer.nvfp4_gscale)
        else:
            y = self._wide_m(layer, x)
        if bias is not None:
            y = y + bias
        return y

    def apply_into(
        self, layer, x: torch.Tensor, out: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import w4a16_nvfp4_gemv

        if bias is not None or not self._ok(layer, x):
            return None
        N = layer.nvfp4_wq.shape[0]
        if (
            tuple(out.shape) != (x.shape[0], N)
            or out.dtype not in (torch.bfloat16, torch.float32)
            or out.device != x.device
            or out.stride(1) != 1
        ):
            return None
        return w4a16_nvfp4_gemv(
            x, layer.nvfp4_wq, layer.nvfp4_bs, layer.nvfp4_gscale, out=out
        )

    def apply_into_split(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        out: torch.Tensor,
        out2: torch.Tensor,
        split_n: int,
        bias: Optional[torch.Tensor] = None,
    ) -> bool:
        """Two-destination variant of `apply_into`, mirroring Fp8LinearMethod.

        Columns [0, split_n) land in `out`, columns [split_n, N) in `out2`.
        The NVFP4 GEMV has a native SPLIT_N epilogue, so this avoids the
        separate split/reshape/cat kernel the generic fallback needs. Returns
        False when the GEMV path is unavailable (the caller must fall back).
        """
        if bias is not None or not self._ok(layer, x):
            return False
        N = layer.nvfp4_wq.shape[0]
        M = x.shape[0]
        if (
            not (0 < split_n < N)
            or tuple(out.shape) != (M, split_n)
            or tuple(out2.shape) != (M, N - split_n)
            or out.dtype not in (torch.bfloat16, torch.float32)
            or out2.dtype not in (torch.bfloat16, torch.float32)
            or out.device != x.device
            or out2.device != x.device
            or out.stride(1) != 1
            or out2.stride(1) != 1
        ):
            return False
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import w4a16_nvfp4_gemv

        w4a16_nvfp4_gemv(
            x, layer.nvfp4_wq, layer.nvfp4_bs, layer.nvfp4_gscale,
            out=out, out2=out2, split_n=split_n,
        )
        return True

    def _wide_m(self, layer, x: torch.Tensor) -> torch.Tensor:
        """The M > NVFP4_GEMV_MAX_M path the decode GEMV cannot serve.

        Two regimes, because they have different constraints:

        - **Modest M (<= _CHUNK_M_MAX): loop the GEMV over knob-sized slices.** This is the
          draft-extend path, and draft-extend *is* CUDA-graph captured, so it has to be
          capture-safe -- no host->device copies, no syncs, no data-dependent shapes.
          Re-streaming the weight per slice costs bandwidth, but at these M it is a
          handful of slices.
        - **Large M: native FP4 GEMM when enabled, otherwise dequant + BF16 GEMM.**
          Real prefill, never captured. Looping the GEMV here would re-read the whole
          weight ~M/knob times; a GEMM amortises the weight read across all M rows.
          The non-native fallback uses upstream `dequantize_nvfp4` in row chunks and
          `torch.mm` -- there is no FP8 dequant path in this port.
        """
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import (
            _m_limit,
            w4a16_nvfp4_gemv,
        )

        wq, bs, gs = layer.nvfp4_wq, layer.nvfp4_bs, layer.nvfp4_gscale
        M, N = x.shape[0], wq.shape[0]
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        chunk_m = _m_limit()
        if (
            M <= _CHUNK_M_MAX
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and chunk_m > 0
        ):
            for m0 in range(0, M, chunk_m):
                m1 = min(M, m0 + chunk_m)
                w4a16_nvfp4_gemv(x[m0:m1], wq, bs, gs, out=y[m0:m1])
            return y

        # G-DENSE -- native NVFP4 GEMM for large-M prefill. Off by default.
        #
        # Format strategy: the weight stays packed FP4 end-to-end (the very same
        # `wq` the decode GEMV reads) -- no dequant, no FP8 copy. Per call only
        # the activations are quantized to FP4 with FlashInfer's `fp4_quantize`,
        # and the load-time 128x4-swizzled block scales are reused. This is the
        # same `fp4_quantize -> mm_fp4` flow as `modelopt_quant.py:2147-2175`.
        # `alpha = (1 / x_inv) * gs` folds the activation and weight global scales
        # into one fp32 product, computed on device so there is no host sync.
        # The front gate keeps this out of CUDA-graph capture (donor 7b02bf9),
        # and the packed-shape guard rejects a scale layout not matching `wq`.
        if (
            _native_fp4_enabled()
            and M >= _native_min_m()
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.stride(1) == 1
            and wq.dim() == 2
            and wq.shape[1] * 2 % (FP4_SCALE_BLOCK * 4) == 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            helpers = _native_fp4_helpers()
            sf = getattr(layer, "nvfp4_native_sf", None)
            ks = wq.shape[1] * 2 // FP4_SCALE_BLOCK
            if (
                helpers is not None
                and sf is not None
                and tuple(sf.shape) == (N, (ks + 3) // 4 * 4)
            ):
                fp4_quantize, mm_fp4, _ = helpers
                x_inv = (448.0 * 6.0) / x.abs().amax().to(torch.float32).clamp_(
                    min=1e-30
                )
                x_fp4, x_sf = fp4_quantize(x, x_inv)
                return mm_fp4(
                    x_fp4,
                    wq.t(),
                    x_sf.view(_FP8_E4M3),
                    sf.t(),
                    (1.0 / x_inv) * gs,
                    out_dtype=torch.bfloat16,
                    backend=_native_fp4_backend(),
                )

        # Non-native large-M fallback: upstream reference dequant + BF16 GEMM.
        # `bs` is raw e4m3 bit patterns and `gs` is the fp32 global scale, so
        # upstream's signature needs an explicit fp8 view and out_dtype.
        for r0 in range(0, N, _FALLBACK_ROW_CHUNK):
            r1 = min(N, r0 + _FALLBACK_ROW_CHUNK)
            w32 = dequantize_nvfp4(
                wq[r0:r1],
                bs[r0:r1].view(_FP8_E4M3),
                gs,
                out_dtype=torch.float32,
            )
            w = w32.to(torch.bfloat16)
            torch.mm(x.to(torch.bfloat16), w.t(), out=y[:, r0:r1])
            del w, w32
        return y


# ---------------------------------------------------------------------------
# N1 stage C: dense projections
# ---------------------------------------------------------------------------
#
# These are packed inside `Fp8LinearMethod.process_weights_after_loading`, *before* it
# quantises, rather than by a post-load walk. Two reasons, and the first is decisive:
#
# - **The BF16 weight is right there.** A post-load pass would have to re-read the
#   checkpoint, and these layers do not exist in it under their module names --
#   `qkv_proj` is fused from q/k/v_proj and `in_proj_qkvz` from in_proj_qkv + in_proj_z
#   by the loader (`qwen4_exp.py:1923-1932`). Packing at this point gets the true BF16
#   fused tensor for free and skips replicating that mapping.
# - It is the same hook that already preallocates the GEMV scratch, so ordering against
#   CUDA-graph capture is settled.

def _cat_flags():
    cats = []
    if _env_flag("SGLANG_LINEAR_ATTN_NVFP4"):
        cats.append("in_proj_qkvz")
    if _env_flag("SGLANG_ATTN_NVFP4"):
        cats.append("qkv_proj")
    return tuple(cats)


def maybe_pack_dense_nvfp4(layer) -> bool:
    """Pack `layer` to NVFP4 in place and install the GEMV method. True if handled.

    Called at the top of `Fp8LinearMethod.process_weights_after_loading`, where
    `layer.weight` is still the loaded BF16 tensor. Deliberately NOT applied to the GDN
    `out_proj`: measured 1.08-1.13x there for 0.22 % of the W16 step, and it is the one
    shape where the 4-bit GEMV falls to 47-52 % of roof -- below break-even (N1_LOG.md 7).
    """
    cats = _cat_flags()
    if not cats:
        return False
    prefix = getattr(layer, "prefix", "") or ""
    if not prefix:
        # Never silently skip: a layer with no prefix cannot be matched, and that is a
        # bug in the layer class rather than a reason to leave it FP8.
        logger.warning(
            "NVFP4 dense: %s has no .prefix, cannot match it against %s",
            type(layer).__name__, cats,
        )
        return False
    if not any(prefix.endswith(c) or f".{c}" in prefix for c in cats):
        return False
    w = getattr(layer, "weight", None)
    if w is None or w.dim() != 2 or w.dtype not in (torch.bfloat16, torch.float16):
        return False
    if w.shape[1] % FP4_SCALE_BLOCK:
        logger.warning("NVFP4 %s: K=%d not a multiple of 16, leaving FP8", prefix, w.shape[1])
        return False

    from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import prealloc

    wq, bs, gscale = quantize_nvfp4(w.data)
    prealloc(wq.device)
    NVFP4DenseLinearMethod.attach(layer, wq, bs, gscale)
    # G-DENSE: the same packed FP4 weight serves the decode GEMV and the native
    # GEMM; only the 128x4 swizzled block scales need a GEMM-layout copy.
    # Reject a packed shape the 128x4 layout cannot represent (packed-shape guard).
    if _native_fp4_enabled():
        helpers = _native_fp4_helpers()
        if helpers is None:
            logger.warning("NVFP4 dense: native FP4 requested but unavailable; staying on BF16")
        elif wq.shape[1] * 2 % (FP4_SCALE_BLOCK * 4):
            logger.warning("NVFP4 dense: %s packed K=%d not 64-aligned; no native SF", prefix, wq.shape[1] * 2)
        else:
            _, _, block_scale_interleave = helpers
            ks = wq.shape[1] * 2 // FP4_SCALE_BLOCK
            sf = block_scale_interleave(bs)
            layer.nvfp4_native_sf = sf.view(_FP8_E4M3).reshape(
                -1, (ks + 3) // 4 * 4
            )
    try:
        del layer.weight
    except AttributeError:
        pass
    layer.weight = wq
    layer.weight_scale = None
    layer.input_scale = None
    layer.quant_method = NVFP4DenseLinearMethod(prefix)
    logger.info("NVFP4 dense: %s %s packed", prefix, tuple(wq.shape))
    return True
