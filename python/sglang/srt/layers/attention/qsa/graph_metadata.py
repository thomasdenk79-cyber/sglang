# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

"""GPU builders for QSA CUDA-graph replay metadata.

Compressed addressing is pure arithmetic over the page-aligned full-KV cache:
a group's compressed slot is any of its raw slots floor-divided by the compress ratio,
so per-row graph buffers are rebuilt from request lengths and ``req_to_token`` alone;
accept-dependent speculative lengths never need the host.

Decode and target verify build row layout and compressed metadata in one kernel.
Draft extend first builds its variable-length row layout, then derives metadata
from those rows. Multi-step draft builds metadata for all steps in one launch.
The launchers refresh graph buffers on device before replay.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl


# Page-table entries handled by one program (serial path: per loop trip).
_PAGE_BLOCK = 128


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


@functools.lru_cache(maxsize=None)
def _page_parallel_enabled() -> bool:
    """``SGLANG_QSA_META_PAGE_PARALLEL``: spread the page-table build over CTAs.

    The row-metadata kernel is launched one program per row with ``num_warps=1``
    and then walks the whole ``max_pages`` page table in a serial
    ``PAGE_BLOCK``-strided loop (32 iterations at the 262144-token / page-64
    serving config).  One warp cannot hide the latency of that strided gather,
    so the kernel costs ~10 us warm / ~21 us cold *regardless of row count* --
    at W16 it runs 14x per draft phase plus twice more per step in
    verify/draft-extend, i.e. ~0.20 ms of the 20.5 ms decode step (~0.10 ms at
    W4; see specs/DRAFT_GLUE_SPEC.md item DG-1).

    With the flag on, the page dimension becomes ``program_id(1)`` and each
    program writes exactly one ``PAGE_BLOCK`` slice.  Every store is the same
    value at the same address as before, so the flag is bit-exact.
    """
    return _env_flag("SGLANG_QSA_META_PAGE_PARALLEL")


@functools.lru_cache(maxsize=None)
def _page_bound_enabled() -> bool:
    """``SGLANG_QSA_META_PAGE_BOUND``: only refresh the pages the row can read.

    A row's scoring kernel reads page ids below ``cdiv(seq_len, FULL_PAGE)``;
    the entries above that are rebuilt every call for nothing (4096 of them at
    32k context, i.e. 8x the useful work).  Bounding the loop leaves stale
    values in the unread tail, so this is NOT bit-exact on the buffer -- only
    on everything downstream reads.  Keep it off until the indexer's page bound
    has been re-confirmed (DG-1b).
    """
    return _env_flag("SGLANG_QSA_META_PAGE_BOUND")


def qsa_row_metadata_grid(num_rows: int, max_pages: int, page_block: int,
                          page_parallel: bool):
    """Launch grid for ``_qsa_graph_row_metadata_kernel`` (pure python, testable).

    Serial form keeps the historical 1-D ``(num_rows,)`` grid; the parallel form
    adds one program per ``page_block`` slice of the page table.
    """
    if num_rows <= 0:
        raise ValueError(f"num_rows must be positive, got {num_rows}")
    if max_pages <= 0:
        raise ValueError(f"max_pages must be positive, got {max_pages}")
    if page_block <= 0:
        raise ValueError(f"page_block must be positive, got {page_block}")
    if not page_parallel:
        return (num_rows,)
    return (num_rows, triton.cdiv(max_pages, page_block))


@triton.jit
def _qsa_graph_layout_kernel(
    # Request-level inputs.
    seq_lens_ptr,  # [bs] base lengths
    req_pool_ptr,  # [bs] request pool slots
    extend_lens_ptr,  # [bs] per-request extend lengths (draft extend)
    # Row layout buffers (graph persistent state).
    row_seq_lens_ptr,
    row_prefix_lens_ptr,
    row_req_pool_ptr,
    bs,
    num_tokens,
    num_padding,
):
    pid = tl.program_id(0)

    real_reqs = bs - num_padding
    if pid == bs:
        # Tail program: dummy rows for the static capacity past the real layout.
        row_start = 0
        for j in range(real_reqs):
            row_start += tl.load(extend_lens_ptr + j)
        for row in range(row_start, num_tokens):
            tl.store(row_seq_lens_ptr + row, 1)
            tl.store(row_prefix_lens_ptr + row, 0)
            # Request slot 0 is never allocated: inert for ring stores and
            # in-bounds for every row read.
            tl.store(row_req_pool_ptr + row, 0)
        return

    eff = 0
    offset = 0
    for j in range(bs):
        e_j = tl.where(j < real_reqs, tl.load(extend_lens_ptr + j), 0)
        offset += tl.where(j < pid, e_j, 0)
        eff = tl.where(j == pid, e_j, eff)
    base = tl.load(seq_lens_ptr + pid).to(tl.int32)
    req = tl.load(req_pool_ptr + pid).to(tl.int64)
    prefix = tl.maximum(base - eff, 0)
    limit = base
    for j in range(eff):
        row = offset + j
        seq_len = tl.minimum(prefix + 1 + j, limit)
        tl.store(row_seq_lens_ptr + row, seq_len)
        tl.store(row_prefix_lens_ptr + row, prefix)
        tl.store(row_req_pool_ptr + row, req.to(tl.int32))


@triton.jit
def _qsa_graph_row_metadata_kernel(
    # Row layout buffers (filled by the layout kernel).
    row_seq_lens_ptr,
    row_req_pool_ptr,
    # Graph output buffers.
    compressed_lens_ptr,
    write_locs_ptr,
    page_table_ptr,
    logical_positions_ptr,
    state_slots_ptr,
    ring_locs_ptr,
    # Pool state.
    req_to_token_ptr,
    req_to_token_row_stride,
    max_pages,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
    FULL_PAGE: tl.constexpr,  # full-KV tokens per page
    PAGE_BLOCK: tl.constexpr,
    seq_lens_ptr,
    req_pool_ptr,
    row_prefix_lens_ptr,
    bs,
    num_padding,
    extend_len,
    seq_offset,
    MODE: tl.constexpr,
    PAGE_BOUND: tl.constexpr = False,  # SGLANG_QSA_META_PAGE_BOUND
):
    row = tl.program_id(0)
    if MODE == 0 or MODE == 1:
        req_row = row if MODE == 0 else row // extend_len
        real = req_row < bs - num_padding
        base = tl.load(seq_lens_ptr + req_row, real, other=0).to(tl.int32)
        req = tl.load(req_pool_ptr + req_row, real, other=0).to(tl.int64)
        if MODE == 0:
            seq_len = tl.where(real, base + seq_offset, 1)
            prefix = tl.maximum(seq_len - 1, 0)
        else:
            seq_len = tl.where(real, base + row % extend_len + 1, 1)
            prefix = tl.where(real, base, 0)
        if tl.program_id(1) == 0:
            tl.store(row_seq_lens_ptr + row, seq_len)
            tl.store(row_req_pool_ptr + row, req.to(tl.int32))
            tl.store(row_prefix_lens_ptr + row, prefix)
    else:
        seq_len = tl.load(row_seq_lens_ptr + row).to(tl.int32)
        req = tl.load(row_req_pool_ptr + row).to(tl.int64)
    token_row = req * req_to_token_row_stride
    if tl.program_id(1) == 0:
        current = tl.maximum(seq_len - 1, 0)
        last_loc = tl.load(req_to_token_ptr + token_row + current).to(tl.int32)

        compressed = seq_len // RATIO
        tl.store(compressed_lens_ptr + row, compressed)

        # The page-aligned allocator keeps each compression group inside one page,
        # so last_loc // RATIO is the group's compressed slot; slot 0 is the padding slot.
        boundary = (seq_len > 0) & (seq_len % RATIO == 0)
        write_loc = tl.where(boundary, last_loc // RATIO, 0)
        tl.store(write_locs_ptr + row, write_loc)

        tl.store(logical_positions_ptr + row, current)
        tl.store(state_slots_ptr + row, req * RING + (current % RING).to(tl.int64))
        ring_base = row.to(tl.int64) * RATIO
        for k in tl.static_range(RATIO):
            member = tl.maximum(current - (RATIO - 1 - k), 0)
            slot = req * RING + (member % RING).to(tl.int64)
            tl.store(ring_locs_ptr + ring_base + k, slot.to(tl.int32))

    # Page-table entries are the request's FULL-KV page ids, read from the
    # page-aligned req_to_token row; the scoring kernels turn them into
    # compressed slots as page_id * (FULL_PAGE // RATIO) + block_in_page.
    table_row = page_table_ptr + row.to(tl.int64) * max_pages
    offs = tl.arange(0, PAGE_BLOCK)
    # Ceiling: a row whose width is not a full-page multiple still has one
    # real page start in its trailing partial page; the largest load offset
    # stays (page_limit-1)*FULL_PAGE < stride, so the tail stays masked.
    row_width_pages = (req_to_token_row_stride + FULL_PAGE - 1) // FULL_PAGE
    idx = tl.program_id(1) * PAGE_BLOCK + offs
    page_limit = tl.minimum(max_pages, row_width_pages)
    if PAGE_BOUND:
        # The scoring kernel walks pages while page * FULL_PAGE < seq_len, so
        # every entry at or above this bound is dead.  Not bit-exact on the
        # buffer: the tail keeps whatever the previous refresh left there.
        page_limit = tl.minimum(page_limit, (seq_len + FULL_PAGE - 1) // FULL_PAGE)
    valid = idx < page_limit
    loc = tl.load(req_to_token_ptr + token_row + idx * FULL_PAGE, mask=valid, other=0)
    tl.store(table_row + idx, tl.maximum(loc // FULL_PAGE, 0), mask=valid)


def supports_graph_metadata_kernels(pool, device) -> bool:
    """Whether the CUDA fast path can serve this pool/device pair."""

    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    return torch.device(device).type == "cuda" and isinstance(pool, QSATokenToKVPool)


def launch_graph_metadata(
    *,
    mode,
    bs,
    num_rows,
    seq_lens,
    req_pool_indices,
    extend_lens,
    extend_len,
    num_padding,
    metadata,
    req_to_token,
    pool,
    seq_offset=0,
) -> None:

    indexer = metadata.indexer_metadata
    max_pages = indexer.graph_compressed_page_table.shape[1]
    row_seq_lens = metadata.sequence_lengths
    row_req_pool = metadata.row_req_pool_indices
    row_prefix_lens = indexer.graph_prefix_lengths

    if mode == 2:
        _qsa_graph_layout_kernel[(bs + 1,)](
            seq_lens,
            req_pool_indices,
            (
                extend_lens
                if extend_lens is not None
                else row_seq_lens  # unused dummy pointer
            ),
            row_seq_lens,
            row_prefix_lens,
            row_req_pool,
            bs,
            num_rows,
            num_padding,
            num_warps=1,
        )
    _qsa_graph_row_metadata_kernel[(num_rows, triton.cdiv(max_pages, 128))](
        row_seq_lens,
        row_req_pool,
        indexer.graph_compressed_lengths,
        indexer.graph_write_locs,
        indexer.graph_compressed_page_table,
        indexer.decode_logical_positions,
        indexer.pending_ring_slots,
        indexer.graph_ring_group_locs,
        req_to_token,
        req_to_token.stride(0),
        max_pages,
        RATIO=indexer.compress_ratio,
        RING=indexer.ring_size or indexer.compress_ratio,
        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,
        PAGE_BLOCK=128,
        seq_lens_ptr=seq_lens,
        req_pool_ptr=req_pool_indices,
        row_prefix_lens_ptr=row_prefix_lens,
        bs=bs,
        num_padding=num_padding,
        extend_len=extend_len,
        seq_offset=seq_offset,
        MODE=mode,
        PAGE_BOUND=_page_bound_enabled(),
        num_warps=1,
    )


@triton.jit
def _qsa_draft_graph_metadata_kernel(
    buffers,
    seq_lens,
    req_pool,
    req_to_token,
    row_stride,
    bs,
    num_padding,
    MAX_PAGES: tl.constexpr,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
    FULL_PAGE: tl.constexpr,
):
    for step in tl.static_range(len(buffers)):
        if tl.program_id(2) == step:
            buf = buffers[step]
            _qsa_graph_row_metadata_kernel(
                buf[0],
                buf[1],
                buf[2],
                buf[3],
                buf[4],
                buf[5],
                buf[6],
                buf[7],
                req_to_token,
                row_stride,
                MAX_PAGES,
                RATIO,
                RING,
                FULL_PAGE,
                128,
                seq_lens,
                req_pool,
                buf[8],
                bs,
                num_padding,
                extend_len=0,
                seq_offset=step + 1,
                MODE=0,
            )


def prepare_draft_graph_metadata(metadata, req_to_token, pool):
    buffers = tuple(
        (
            m.sequence_lengths,
            m.row_req_pool_indices,
            m.indexer_metadata.graph_compressed_lengths,
            m.indexer_metadata.graph_write_locs,
            m.indexer_metadata.graph_compressed_page_table,
            m.indexer_metadata.decode_logical_positions,
            m.indexer_metadata.pending_ring_slots,
            m.indexer_metadata.graph_ring_group_locs,
            m.indexer_metadata.graph_prefix_lengths,
        )
        for m in metadata
    )
    return (
        buffers,
        req_to_token,
        req_to_token.stride(0),
        metadata[0].indexer_metadata.graph_compressed_page_table.shape[1],
        pool.qsa_compress_ratio,
        pool.qsa_ring_size,
        pool.qsa_compressed_page_size * pool.qsa_compress_ratio,
    )


def launch_draft_graph_metadata(args, seq_lens, req_pool_indices, bs, num_padding):
    buffers, req_to_token, row_stride, max_pages, ratio, ring, full_page = args
    if bs == 0:
        return
    _qsa_draft_graph_metadata_kernel[(bs, triton.cdiv(max_pages, 128), len(buffers))](
        buffers,
        seq_lens,
        req_pool_indices,
        req_to_token,
        row_stride,
        bs,
        max(0, min(int(num_padding or 0), bs)),
        max_pages,
        ratio,
        ring,
        full_page,
        num_warps=1,
    )


# Element dtypes of the per-step address table columns, in kernel order.
_DRAFT_STEP_DTYPES = (torch.int32,) * 7 + (torch.int64, torch.int32)


@triton.jit
def _qsa_draft_steps_metadata_kernel(
    seq_lens_ptr,  # [bs] base lengths; draft step s decodes at seq_lens + s + 1
    req_pool_ptr,  # [bs] request pool slots
    step_outputs_ptr,  # [steps, 9] int64 buffer addresses, see draft_steps_output_table
    req_to_token_ptr,
    req_to_token_row_stride,
    bs,
    num_padding,
    max_pages,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
    FULL_PAGE: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
    PAGE_BOUND: tl.constexpr = False,
):
    # Decode-mode layout + row metadata of every draft step in one launch; same
    # values as _qsa_graph_layout_kernel (MODE 0) then _qsa_graph_row_metadata_kernel.
    row = tl.program_id(0)
    page_pid = tl.program_id(1)
    step = tl.program_id(2)
    outs = step_outputs_ptr + step * 9
    row_seq_lens_ptr = tl.load(outs + 0).to(tl.pointer_type(tl.int32))
    row_prefix_lens_ptr = tl.load(outs + 1).to(tl.pointer_type(tl.int32))
    row_req_pool_ptr = tl.load(outs + 2).to(tl.pointer_type(tl.int32))
    compressed_lens_ptr = tl.load(outs + 3).to(tl.pointer_type(tl.int32))
    write_locs_ptr = tl.load(outs + 4).to(tl.pointer_type(tl.int32))
    page_table_ptr = tl.load(outs + 5).to(tl.pointer_type(tl.int32))
    logical_positions_ptr = tl.load(outs + 6).to(tl.pointer_type(tl.int32))
    state_slots_ptr = tl.load(outs + 7).to(tl.pointer_type(tl.int64))
    ring_locs_ptr = tl.load(outs + 8).to(tl.pointer_type(tl.int32))
    write_scalars = page_pid == 0

    real = row < bs - num_padding
    seq_len = tl.load(seq_lens_ptr + row).to(tl.int32) + (step + 1)
    req = tl.load(req_pool_ptr + row).to(tl.int64)
    # Padding rows alias request slot 0, as in the layout kernel.
    req = tl.where(real, req, 0).to(tl.int32).to(tl.int64)
    seq_len = tl.where(real, seq_len, 1)
    if write_scalars:
        tl.store(row_seq_lens_ptr + row, seq_len)
        tl.store(row_req_pool_ptr + row, req.to(tl.int32))
        tl.store(row_prefix_lens_ptr + row, tl.maximum(seq_len - 1, 0))

    token_row = req * req_to_token_row_stride
    current = tl.maximum(seq_len - 1, 0)
    last_loc = tl.load(req_to_token_ptr + token_row + current).to(tl.int32)
    compressed = seq_len // RATIO
    boundary = (seq_len > 0) & (seq_len % RATIO == 0)
    write_loc = tl.where(boundary, last_loc // RATIO, 0)
    if write_scalars:
        tl.store(compressed_lens_ptr + row, compressed)
        tl.store(write_locs_ptr + row, write_loc)
        tl.store(logical_positions_ptr + row, current)
        tl.store(state_slots_ptr + row, req * RING + (current % RING).to(tl.int64))
        ring_base = row.to(tl.int64) * RATIO
        for k in tl.static_range(RATIO):
            member = tl.maximum(current - (RATIO - 1 - k), 0)
            slot = req * RING + (member % RING).to(tl.int64)
            tl.store(ring_locs_ptr + ring_base + k, slot.to(tl.int32))

    table_row = page_table_ptr + row.to(tl.int64) * max_pages
    offs = tl.arange(0, PAGE_BLOCK)
    # Ceiling: a row whose width is not a full-page multiple still has one
    # real page start in its trailing partial page; the largest load offset
    # stays (page_limit-1)*FULL_PAGE < stride, so the tail stays masked.
    row_width_pages = (req_to_token_row_stride + FULL_PAGE - 1) // FULL_PAGE
    page_limit = tl.minimum(max_pages, row_width_pages)
    if PAGE_BOUND:
        page_limit = tl.minimum(page_limit, (seq_len + FULL_PAGE - 1) // FULL_PAGE)
    idx = page_pid * PAGE_BLOCK + offs
    valid = idx < page_limit
    loc = tl.load(req_to_token_ptr + token_row + idx * FULL_PAGE, mask=valid, other=0)
    tl.store(table_row + idx, tl.maximum(loc // FULL_PAGE, 0), mask=valid)


def draft_steps_output_table(*, metadatas) -> torch.Tensor:
    """[steps, 9] int64 addresses of each draft step's decode graph buffers.

    The buffers are allocated once per backend (init_cuda_graph_state), so the
    table stays valid for the life of the captured graphs.
    """

    rows = []
    for metadata in metadatas:
        indexer = metadata.indexer_metadata
        bufs = (
            metadata.sequence_lengths,
            indexer.graph_prefix_lengths,
            metadata.row_req_pool_indices,
            indexer.graph_compressed_lengths,
            indexer.graph_write_locs,
            indexer.graph_compressed_page_table,
            indexer.decode_logical_positions,
            indexer.pending_ring_slots,
            indexer.graph_ring_group_locs,
        )
        for buf, dtype in zip(bufs, _DRAFT_STEP_DTYPES):
            assert buf.dtype == dtype and buf.is_contiguous()
        rows.append([buf.data_ptr() for buf in bufs])
    device = metadatas[0].sequence_lengths.device
    return torch.tensor(rows, dtype=torch.int64, device=device)


def launch_draft_steps_metadata(
    *,
    bs,
    seq_lens,
    req_pool_indices,
    num_padding,
    step_outputs,
    metadata,
    req_to_token,
    pool,
) -> None:
    """All draft steps' decode metadata in one launch (SGLANG_OPT_QSA_DRAFT_META_BATCH).

    ``metadata`` is any step's decode metadata; the steps share ratio, ring and
    page-table width because every step backend is built from the same runner.
    """

    indexer = metadata.indexer_metadata
    max_pages = indexer.graph_compressed_page_table.shape[1]
    steps = step_outputs.shape[0]
    _qsa_draft_steps_metadata_kernel[(bs, triton.cdiv(max_pages, _PAGE_BLOCK), steps)](
        seq_lens,
        req_pool_indices,
        step_outputs,
        req_to_token,
        req_to_token.stride(0),
        bs,
        num_padding,
        max_pages,
        RATIO=indexer.compress_ratio,
        RING=indexer.ring_size or indexer.compress_ratio,
        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,
        PAGE_BLOCK=_PAGE_BLOCK,
        PAGE_BOUND=_page_bound_enabled(),
        num_warps=1,
    )
