"""Pre-load serving-time Triton kernel specializations during engine init.

``triton_load_watch`` reports kernels whose cubin is first device-loaded after
serving started. Many of them (adaptive speculative state switches, long-context
QSA prefill, draft-extend) are eager launches whose specialization depends on the
live batch, so startup graph capture never reaches them.

This module keeps a registry of such kernels. With
``SGLANG_TRITON_PRELOAD_RECORD=1`` every distinct launch specialization of a
registered kernel (dtypes, pointer alignment, scalar and constexpr values) is
appended to the JSONL manifest ``SGLANG_TRITON_PRELOAD_MANIFEST``. At the next
engine init, ``preload()`` replays each manifest entry through Triton's
``warmup`` path (compile + cache, no launch) and device-loads the resulting
module. Nothing executes on the GPU, so numerics are unchanged; later serving
launches hit the in-memory kernel cache instead of ``cuModuleLoadData``.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import threading

logger = logging.getLogger(__name__)

# (kernel name, owning module). Names match triton_load_watch warnings.
PRELOAD_KERNELS = (
    ("assign_draft_cache_locs_contiguous", "sglang.kernels.ops.speculative.cache_locs"),
    ("_build_chain_tree_kernel", "sglang.kernels.ops.speculative.eagle"),
    ("_draft_finalize_kernel", "sglang.kernels.ops.speculative.sparse_rs"),
    ("_draft_partial_topk_kernel", "sglang.kernels.ops.speculative.sparse_rs"),
    ("_fused_commit_glue_scatter_kernel", "sglang.kernels.ops.mamba.mamba_state_scatter_triton"),
    ("_gather_dequant", "sglang.srt.layers.attention.qsa.nvfp4_kv"),
    ("_layer_norm_fwd_1pass_kernel", "sglang.kernels.ops.attention.fla.layernorm_gated"),
    ("_pack_qsa_prefill_kv", "sglang.srt.layers.attention.qsa.sparse_attn"),
    ("_plan_context_vocab_kernel", "sglang.kernels.ops.speculative.context_vocab"),
    ("_prepare_draft_extend_lengths_kernel", "sglang.kernels.ops.speculative.eagle"),
    ("_qsa_draft_graph_metadata_kernel", "sglang.srt.layers.attention.qsa.graph_metadata"),
    ("_qsa_graph_layout_kernel", "sglang.srt.layers.attention.qsa.graph_metadata"),
    ("_qsa_graph_row_metadata_kernel", "sglang.srt.layers.attention.qsa.graph_metadata"),
    ("_small_copy_kernel", "sglang.kernels.ops.memory.small_copy"),
    ("_sparse_gqa_chunk_prefill", "sglang.srt.layers.attention.qsa.sparse_attn"),
    ("_verify_commit_outputs_kernel", "sglang.kernels.ops.speculative.eagle"),
)

_lock = threading.Lock()
_seen: set = set()
_recording = False


def _manifest_path():
    return os.environ.get("SGLANG_TRITON_PRELOAD_MANIFEST") or None


class _Unencodable(Exception):
    pass


def _encode(value):
    import torch

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, torch.Tensor):
        return {"T": str(value.dtype).removeprefix("torch."), "a": value.data_ptr() % 16}
    if isinstance(value, torch.dtype):
        return {"D": str(value).removeprefix("torch.")}
    if isinstance(value, (tuple, list)):
        return {"L": [_encode(v) for v in value]}
    raise _Unencodable(type(value).__name__)


def _decode(value, device, keep):
    import torch

    if isinstance(value, dict):
        if "T" in value:
            dtype = getattr(torch, value["T"])
            itemsize = torch.empty((), dtype=dtype).element_size()
            offset = value["a"] // itemsize if value["a"] % itemsize == 0 else 0
            tensor = torch.empty(16 + offset, dtype=dtype, device=device)[offset:]
            keep.append(tensor)
            return tensor
        if "D" in value:
            return getattr(torch, value["D"])
        if "L" in value:
            return tuple(_decode(v, device, keep) for v in value["L"])
    return value


def _record(name, args, kwargs):
    try:
        entry = json.dumps(
            {
                "name": name,
                "args": [_encode(a) for a in args],
                "kwargs": {k: _encode(v) for k, v in kwargs.items()},
            },
            sort_keys=True,
        )
    except _Unencodable:
        return
    with _lock:
        if entry in _seen:
            return
        _seen.add(entry)
        path = _manifest_path()
        if path is None:
            return
        try:
            with open(path, "a") as f:
                f.write(entry + "\n")
        except OSError:
            logger.debug("Cannot append Triton preload manifest %s", path, exc_info=True)


def _resolve(name, module):
    return getattr(importlib.import_module(module), name)


def install_recorder() -> None:
    """Record launch specializations of registered kernels (lab opt-in)."""
    global _recording
    if _recording or os.environ.get("SGLANG_TRITON_PRELOAD_RECORD", "") != "1":
        return
    _recording = True
    for name, module in PRELOAD_KERNELS:
        try:
            kernel = _resolve(name, module)
        except Exception:
            logger.debug("Triton preload: cannot resolve %s", name, exc_info=True)
            continue
        run = kernel.run

        def recording_run(*args, grid, warmup, _name=name, _run=run, **kwargs):
            if not warmup:
                _record(_name, args, kwargs)
            return _run(*args, grid=grid, warmup=warmup, **kwargs)

        kernel.run = recording_run


def preload() -> int:
    """Compile and device-load every manifest specialization; returns the count."""
    path = _manifest_path()
    if path is None or not os.path.exists(path):
        return 0
    import torch

    if not torch.cuda.is_available():
        return 0
    kernels = dict(PRELOAD_KERNELS)
    device = torch.cuda.current_device()
    loaded = 0
    with open(path) as f:
        lines = [line for line in f if line.strip()]
    for line in lines:
        keep = []
        try:
            entry = json.loads(line)
            name = entry["name"]
            if name not in kernels:
                continue
            kernel = _resolve(name, kernels[name])
            args = [_decode(a, device, keep) for a in entry["args"]]
            kwargs = {k: _decode(v, device, keep) for k, v in entry["kwargs"].items()}
            compiled = kernel.warmup(*args, grid=(1,), **kwargs)
            init_handles = getattr(compiled, "_init_handles", None)
            if init_handles is not None:
                init_handles()
            with _lock:
                _seen.add(line.strip())
            loaded += 1
        except Exception:
            logger.debug("Triton preload failed for %s", line[:120], exc_info=True)
    logger.info("Triton preload: device-loaded %d/%d manifest kernels", loaded, len(lines))
    return loaded
