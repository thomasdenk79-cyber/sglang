# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Optional, target-only NVFP4 copy of the processed GDN input projections."""
import atexit
import hashlib
import json
import logging
from ctypes import c_ubyte
from functools import partial

import torch

LOG = logging.getLogger(__name__)
SHAPE = (16384, 2560)
LAYERS = 36


def emit(event, **fields):
    LOG.info("gdn_qkvz_nvfp4 %s", json.dumps(dict(event=event, **fields), separators=(",", ":")))


def checksum(tensors):
    digest = hashlib.sha256()
    size = 0
    for tensor in tensors:  # wq, block scales, global scale (including scalar storage)
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
        digest.update((c_ubyte * raw.numel()).from_address(raw.data_ptr()))
        size += raw.numel()
    return dict(bytes=size, sha256=digest.hexdigest())


def _projection_mxfp8_scale(proj, n, k):
    """Return the canonical MXFP8 scale for a processed logical [N, K] weight."""
    scale = getattr(proj, "weight_scale_inv", None)
    if scale is None:
        raise ValueError("missing weight_scale_inv (MXFP8 does not use weight_scale)")
    method = getattr(proj, "quant_method", None)
    if not getattr(method, "block_quant", False):
        raise ValueError("expected a block-quant MXFP8 method")
    if not getattr(method, "use_mxfp8", False):
        raise ValueError("quant method is not MXFP8")
    backend = getattr(method, "mxfp8_dense_backend", None)
    if hasattr(proj, "weight_scale_inv_shuffled") or (
        backend is not None and backend.is_flashinfer_trtllm()
    ):
        raise ValueError("MXFP8 TRT-LLM backend stores a shuffled weight, not canonical [N,K]")
    if tuple(scale.shape) != (n, k // 32) or scale.dtype != torch.uint8:
        raise ValueError(
            f"expected MXFP8 weight_scale_inv [{n},{k // 32}] uint8, "
            f"got {tuple(scale.shape)} {scale.dtype}"
        )
    return scale


def dequantize_projection(proj):
    """Dequantize one processed logical [N, K] MXFP8 projection to BF16."""
    from sglang.srt.layers.quantization.mxfp8_block_convert import (
        dequant_mxfp8_2d_to_bf16,
    )

    weight = proj.weight
    n, k = weight.shape
    return dequant_mxfp8_2d_to_bf16(weight, _projection_mxfp8_scale(proj, n, k))


def pack_layers(owners, dequantize, quantize, *, shape=SHAPE, count=LAYERS, device="cuda"):
    """Validate every processed logical [N, K] projection before allocating copies."""
    n, k = shape
    if len(owners) != count or len({owner.layer_id for owner in owners}) != count:
        raise ValueError(f"expected {count} distinct GDN layers, found {len(owners)} entries")
    for owner in owners:
        proj = owner.in_proj_qkvz
        w = getattr(proj, "weight", None)
        if (w is None or tuple(w.shape) != (n, k) or w.dtype != torch.float8_e4m3fn
                or w.device.type != device):
            raise ValueError(f"layer {owner.layer_id}: expected processed FP8 [{n},{k}] on {device}")
        if getattr(w, "is_shuffled", False) or getattr(proj, "aiter_bpreshuffled", False):
            raise ValueError(f"layer {owner.layer_id}: processed FP8 weight is backend-shuffled")
        try:
            scale = _projection_mxfp8_scale(proj, n, k)
        except ValueError as exc:
            method = getattr(proj, "quant_method", None)
            raise ValueError(
                f"layer {owner.layer_id}: {exc}; "
                f"method={type(method).__name__} block_quant={getattr(method, 'block_quant', None)} "
                f"use_mxfp8={getattr(method, 'use_mxfp8', None)} "
                f"weight_block_size={getattr(method, 'weight_block_size', None)}"
            ) from exc
        if scale.device != w.device:
            raise ValueError(f"layer {owner.layer_id}: weight_scale_inv is on a different device")

    pending = []
    with torch.no_grad():
        for owner in owners:
            proj = owner.in_proj_qkvz
            bf = dequantize(proj)
            packed = quantize(bf, row_chunk=128)
            del bf
            if sum(t.numel() * t.element_size() for t in packed) != n * (k // 2 + k // 16) + 4:
                raise ValueError(f"layer {owner.layer_id}: unexpected packed size")
            pending.append(packed)
    return pending


def forward_mode(batch):
    from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context

    mode = get_forward_context().forward_mode if has_forward_context() else None
    if mode is None:
        mode = getattr(batch, "_original_forward_mode", None)
    return getattr(batch, "forward_mode", None) if mode is None else mode


class RouteCounts:
    """Observe the whole forward, including shapes for which direct layout is bypassed."""
    def __init__(self, mode_for=forward_mode, capturing=torch.cuda.is_current_stream_capturing):
        self.mode_for = mode_for
        self.capturing = capturing
        self.key = None
        self.hits = 0
        self.eager = {}
        atexit.register(self.flush)

    def start(self, module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        batch = args[1] if len(args) > 1 else kwargs["forward_batch"]
        mode = self.mode_for(batch)
        m = (x[0] if isinstance(x, tuple) else x).shape[0]
        bs = int(batch.batch_size) if self.capturing() else None
        self.key = (mode.name.lower() if mode is not None else "unknown", m, bs)
        self.hits = 0

    def finish(self, module, args, result):
        if self.key is None:
            emit("incomplete_forward")
            return
        mode, m, bs = self.key
        if bs is not None:
            emit("capture", mode=mode, m=m, bs=bs, count=self.hits)
        else:
            key = (mode, m)
            forwards, total = self.eager.get(key, (0, 0))
            self.eager[key] = (forwards + 1, total + self.hits)
            if forwards % 128 == 0 or (total == 0 and self.hits):
                self.report(key)
        self.key = None

    def report(self, key):
        forwards, count = self.eager[key]
        emit("eager", mode=key[0], m=key[1], forwards=forwards, count=count)

    def flush(self):
        for key in self.eager:
            self.report(key)


def split(method, counts, batch, proj, x, out, out2, split_n):
    if forward_mode(batch) is None:
        return False
    written = method.apply_into_split(
        proj, x, out, out2, split_n, getattr(proj, "bias", None)
    )
    if written and counts is not None:
        counts.hits += 1
    return written


def prepare(runner, enabled, check):
    if not (enabled or check) or runner.is_draft_worker:
        return
    if runner.device != "cuda" or runner.startup_weight_load is not None:
        LOG.warning("GDN qkvz stays FP8: requires CUDA and completed weight loading before KV sizing")
        return
    owners = sorted(
        (m for name, m in runner.model.named_modules()
         if name.endswith(".linear_attn") and hasattr(m, "_nvfp4_split") and hasattr(m, "in_proj_qkvz")
         and hasattr(m, "layer_id")),
        key=lambda m: m.layer_id,
    )
    if not owners:
        LOG.warning("GDN qkvz stays FP8: found no target GDN layers")
        return
    if getattr(owners[0], "_nvfp4_prepared", False):
        return
    counts = RouteCounts() if check else None
    if check:
        owners[0].register_forward_pre_hook(counts.start, with_kwargs=True)
        owners[-1].register_forward_hook(counts.finish)
    owners[0]._nvfp4_prepared = True
    if not enabled:
        return

    from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import quantize_nvfp4

    try:
        packed = pack_layers(owners, dequantize_projection, quantize_nvfp4)
    except (ValueError, torch.OutOfMemoryError) as exc:
        LOG.warning("GDN qkvz stays FP8: %s", exc)
    else:
        from sglang.srt.layers.quantization.nvfp4_dense import NVFP4DenseLinearMethod

        prepared = []
        for owner, tensors in zip(owners, packed):
            if check:
                emit("pack", layer=owner.layer_id, **checksum(tensors))
            method = NVFP4DenseLinearMethod(f"GDN layer {owner.layer_id}")
            prepared.append(
                (
                    owner,
                    tensors,
                    method,
                    partial(split, method, counts),
                    method.apply_into_split,
                )
            )
        # Packing and all Python-side preparation completed for every layer before
        # the first MXFP8 parameter is released. A packing failure therefore keeps
        # the complete original fallback available.
        for owner, tensors, method, nvfp4_split, direct_split in prepared:
            proj = owner.in_proj_qkvz
            NVFP4DenseLinearMethod.attach(proj, *tensors)
            proj.quant_method = method
            owner._nvfp4_split = nvfp4_split
            owner._direct_layout_split = direct_split
            del proj.weight
            del proj.weight_scale_inv
            # Keep the packed codes at the conventional .weight attribute, as a
            # plain tensor rather than a Parameter, for diagnostics/debug tooling.
            proj.weight = tensors[0]
            # Static metadata is shape-only and is cached before the large
            # parameters are released.
            owner._direct_layout_ok_cached = True
    finally:
        torch.cuda.empty_cache()
