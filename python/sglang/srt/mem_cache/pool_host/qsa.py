# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

from __future__ import annotations

import logging
import threading
from typing import Sequence

import torch

from sglang.srt.mem_cache.pool_host.base import HostKVCache, host_memory_budget_bytes
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    get_allocator_from_storage,
    host_copy_unit,
)
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKVPoolHost,
    is_qsa_nvfp4_kv_pool,
)
from sglang.srt.utils import is_cuda, is_hip

_is_cuda = is_cuda()
_is_hip = is_hip()
if _is_cuda or _is_hip:
    from sgl_kernel.kvcacheio import (
        transfer_kv_all_layer_direct_lf_pf,
        transfer_kv_all_layer_mla,
        transfer_kv_all_layer_mla_lf_pf,
        transfer_kv_direct,
        transfer_kv_per_layer_direct_pf_lf,
        transfer_kv_per_layer_mla,
        transfer_kv_per_layer_mla_pf_lf,
    )

logger = logging.getLogger(__name__)


class QSACompressedPoolHost(HostKVCache):
    """Host mirror for QSA's persistent compressed index-key cache.

    QSA addresses one compressed slot per ``compress_ratio`` full-KV slots. A
    full-KV HiCache page is therefore mirrored as one dense compressed page and
    rides the anchor KV page's indices and lifetime.
    """

    def __init__(
        self,
        device_pool,
        anchor_host,
        layout: str,
        *,
        draft_device_pools: Sequence = (),
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
    ):
        self.device_pool = device_pool
        self.mtp_draft_device_pools = tuple(draft_device_pools)
        self.page_size = anchor_host.page_size
        self.size = anchor_host.size
        self.page_num = anchor_host.page_num
        self.layout = layout
        self.pin_memory = pin_memory
        self.device = device
        self.allocator = get_allocator_from_storage(allocator_type)
        self.dtype = device_pool.index_state_dtype
        self.target_layer_num = len(device_pool.qsa_compressed_k_buffer_pool)
        self.layer_num = self.target_layer_num + sum(
            len(pool.qsa_compressed_k_buffer_pool)
            for pool in self.mtp_draft_device_pools
        )
        self.compress_ratio = int(device_pool.qsa_compress_ratio)
        if self.page_size % self.compress_ratio != 0:
            raise ValueError(
                "QSA HiCache page size must be divisible by the compression "
                f"ratio: page_size={self.page_size}, ratio={self.compress_ratio}"
            )
        self.compressed_page_size = self.page_size // self.compress_ratio
        self.kv_heads = int(device_pool.qsa_index_kv_heads)
        self.head_dim = int(device_pool.qsa_index_head_dim)
        self.page_stride_elements = (
            self.compressed_page_size * self.kv_heads * self.head_dim
        )
        self.page_stride_bytes = self.page_stride_elements * self.dtype.itemsize
        self.page_layout_bytes = self.layer_num * self.page_stride_bytes
        self.size_per_token = self.page_layout_bytes // self.page_size
        self.can_use_jit = False
        self.can_use_write_back_jit = False

        requested_bytes = self.page_num * self.page_layout_bytes
        available_bytes = host_memory_budget_bytes()
        if requested_bytes > available_bytes:
            raise ValueError(
                "Not enough host memory for QSA compressed HiCache. "
                f"Requesting {requested_bytes / 1e9:.2f} GB but only have "
                f"{available_bytes / 1e9:.2f} GB free."
            )
        logger.info(
            "Allocating %.2f GB host memory for QSA compressed index keys "
            "(tokens=%d, layers=%d, ratio=%d, layout=%s).",
            requested_bytes / 1e9,
            self.size,
            self.layer_num,
            self.compress_ratio,
            self.layout,
        )

        self.kv_buffer = self.init_kv_buffer()
        self.fd = getattr(self.allocator, "fd", None)
        self.lock = threading.RLock()
        self.clear()

    @classmethod
    def bytes_per_full_token(cls, pools: Sequence) -> int:
        total = 0
        for pool in pools:
            total += (
                len(pool.qsa_compressed_k_buffer_pool)
                * int(pool.qsa_index_kv_heads)
                * int(pool.qsa_index_head_dim)
                * pool.index_state_dtype.itemsize
                // int(pool.qsa_compress_ratio)
            )
        return total

    def get_size_per_token(self):
        return self.size_per_token

    def get_ksize_per_token(self):
        return self.size_per_token

    def init_kv_buffer(self):
        device_pools = (self.device_pool, *self.mtp_draft_device_pools)
        self.packed_device_buffers = [
            buffer
            for pool in device_pools
            for buffer in pool.qsa_compressed_k_buffer_pool
        ]
        self.device_page_refs = []
        for buffer in self.packed_device_buffers:
            page_count = buffer.shape[0] // self.compressed_page_size
            self.device_page_refs.append(
                buffer[: page_count * self.compressed_page_size].view(
                    page_count, self.page_stride_elements
                )
            )
        self.device_ptrs = torch.tensor(
            [buffer.data_ptr() for buffer in self.device_page_refs],
            dtype=torch.uint64,
            device=self.device_pool.device,
        )

        alloc = ALLOC_MEMORY_FUNCS[self.device_pool.device]
        # Page_first uses UVA kernels, which can cross
        # registration boundaries. Other layouts need a conservative copy unit.
        if self.layout == "layer_first":
            with host_copy_unit(None):
                self.compressed_k_buffer = alloc(
                    (self.layer_num, self.page_num, self.page_stride_elements),
                    dtype=self.dtype,
                    device=self.device,
                    pin_memory=self.pin_memory,
                    allocator=self.allocator,
                )
            self.host_refs = [
                self.compressed_k_buffer[layer] for layer in range(self.layer_num)
            ]
            self.host_ptrs = torch.tensor(
                [buffer.data_ptr() for buffer in self.host_refs],
                dtype=torch.uint64,
                device=self.device_pool.device,
            )
        elif self.layout in ("page_first", "page_first_direct"):
            with host_copy_unit(0 if self.layout == "page_first" else None):
                self.compressed_k_buffer = alloc(
                    (self.page_num, self.layer_num, 1, self.page_stride_elements),
                    dtype=self.dtype,
                    device=self.device,
                    pin_memory=self.pin_memory,
                    allocator=self.allocator,
                )
            self.host_refs = []
            self.host_ptrs = None
        else:
            raise ValueError(f"Unsupported QSA HiCache layout: {self.layout}")
        return [self.compressed_k_buffer]

    def get_hybrid_pool_buffer(self):
        return [self.compressed_k_buffer]

    def _page_indices(self, host_indices, device_indices):
        if host_indices.numel() != device_indices.numel():
            raise ValueError(
                "QSA HiCache transfer index size mismatch: "
                f"host={host_indices.numel()}, device={device_indices.numel()}"
            )
        if host_indices.numel() % self.page_size != 0:
            raise ValueError("QSA HiCache transfers require complete KV pages.")
        host_pages = host_indices.reshape(-1, self.page_size)[:, 0] // self.page_size
        device_pages = (
            device_indices.reshape(-1, self.page_size)[:, 0] // self.page_size
        )
        return host_pages, device_pages

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        # The pool entry's layer mapper has already converted the model layer
        # id to the dense QSA buffer index.  QSATokenToKVPool deliberately does
        # not expose the MHA pool's layer-sharding attributes; its compressed
        # buffers are already local and densely indexed on each rank.
        host_layer = layer_id
        device_layer = 0 if is_draft else layer_id
        host_pages, device_pages = self._page_indices(host_indices, device_indices)
        dst = device_pool.qsa_compressed_k_buffer_pool[device_layer]
        dst_slots = (
            dst.shape[0] // self.compressed_page_size
        ) * self.compressed_page_size
        dst = dst[:dst_slots]
        dst = dst.view(-1, self.page_stride_elements)

        if io_backend == "kernel":
            if self.layout == "layer_first":
                transfer_kv_per_layer_mla(
                    src=self.compressed_k_buffer[host_layer],
                    dst=dst,
                    src_indices=host_pages,
                    dst_indices=device_pages,
                    item_size=self.page_stride_bytes,
                )
            elif self.layout == "page_first":
                transfer_kv_per_layer_mla_pf_lf(
                    src=self.compressed_k_buffer,
                    dst=dst,
                    src_indices=host_pages,
                    dst_indices=device_pages,
                    layer_id=host_layer,
                    item_size=self.page_stride_bytes,
                    src_layout_dim=self.page_layout_bytes,
                )
            else:
                raise ValueError(f"Unsupported QSA HiCache layout: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=[self.compressed_k_buffer[host_layer]],
                    dst_layers=[dst],
                    src_indices=host_pages,
                    dst_indices=device_pages,
                    page_size=1,
                )
            elif self.layout == "page_first_direct":
                transfer_kv_per_layer_direct_pf_lf(
                    src_ptrs=[self.compressed_k_buffer],
                    dst_ptrs=[dst],
                    src_indices=host_pages,
                    dst_indices=device_pages,
                    layer_id=host_layer,
                    page_size=1,
                )
            else:
                raise ValueError(f"Unsupported QSA HiCache layout: {self.layout}")
        else:
            raise ValueError(f"Unsupported QSA HiCache I/O backend: {io_backend}")

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        host_pages, device_pages = self._page_indices(host_indices, device_indices)
        if io_backend == "kernel":
            if self.layout == "layer_first":
                transfer_kv_all_layer_mla(
                    src_layers=self.device_ptrs,
                    dst_layers=self.host_ptrs,
                    src_indices=device_pages,
                    dst_indices=host_pages,
                    item_size=self.page_stride_bytes,
                    num_layers=self.layer_num,
                )
            elif self.layout == "page_first":
                transfer_kv_all_layer_mla_lf_pf(
                    src_layers=self.device_ptrs,
                    dst=self.compressed_k_buffer,
                    src_indices=device_pages,
                    dst_indices=host_pages,
                    item_size=self.page_stride_bytes,
                    dst_layout_dim=self.page_layout_bytes,
                    num_layers=self.layer_num,
                )
            else:
                raise ValueError(f"Unsupported QSA HiCache layout: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=self.device_page_refs,
                    dst_layers=self.host_refs,
                    src_indices=device_pages,
                    dst_indices=host_pages,
                    page_size=1,
                )
            elif self.layout == "page_first_direct":
                transfer_kv_all_layer_direct_lf_pf(
                    src_ptrs=self.device_page_refs,
                    dst_ptrs=[self.compressed_k_buffer],
                    src_indices=device_pages,
                    dst_indices=host_pages,
                    page_size=1,
                )
            else:
                raise ValueError(f"Unsupported QSA HiCache layout: {self.layout}")
        else:
            raise ValueError(f"Unsupported QSA HiCache I/O backend: {io_backend}")

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        page = int(index) // self.page_size
        if self.layout == "layer_first":
            data = self.compressed_k_buffer[:, page : page + 1]
        else:
            data = self.compressed_k_buffer[page : page + 1]
        return data.flatten() if flat else data

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.zeros(
            self.layer_num * self.page_stride_elements,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
        )

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        page = int(index) // self.page_size
        if self.layout == "layer_first":
            self.compressed_k_buffer[:, page : page + 1].copy_(
                data_page.reshape(self.layer_num, 1, self.page_stride_elements)
            )
        else:
            self.compressed_k_buffer[page : page + 1].copy_(
                data_page.reshape(1, self.layer_num, 1, self.page_stride_elements)
            )

    def get_page_buffer_meta(self, indices):
        if self.layout not in ("page_first", "page_first_direct"):
            raise ValueError(f"Unsupported QSA zero-copy layout: {self.layout}")
        if len(indices) % self.page_size != 0:
            raise ValueError("QSA storage transfer requires complete KV pages.")
        base = self.compressed_k_buffer.data_ptr()
        pages = indices.tolist()[:: self.page_size]
        ptrs = [
            base + (int(index) // self.page_size) * self.page_layout_bytes
            for index in pages
        ]
        return ptrs, [self.page_layout_bytes] * len(ptrs)

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        return (
            self.layout in ("page_first", "page_first_direct")
            and self.compressed_k_buffer.data_ptr() % page_size_bytes == 0
            and self.page_layout_bytes % page_size_bytes == 0
        )


# Packed E2M1 KV rows plus E4M3 scales per 16 elements; keeps these pages apart
# from any other uint8-backed page format in L3 storage.
QSA_NVFP4_STORAGE_FORMAT_TAG = "qsa-nvfp4-e4m3b16-v1"


def _row_bytes(buffer: torch.Tensor) -> int:
    return buffer[0].numel() * buffer.element_size()


def _packed_row_shape(pool) -> tuple[tuple[int, ...], tuple[int, ...], torch.dtype]:
    return (
        tuple(pool.k_buffer[0].shape[1:]),
        tuple(pool.v_buffer[0].shape[1:]),
        pool.k_buffer[0].dtype,
    )


def _check_qsa_nvfp4_pools(device_pool, draft_pools: Sequence, label: str) -> None:
    pools = (device_pool, *draft_pools)
    if not all(is_qsa_nvfp4_kv_pool(pool) for pool in pools):
        raise ValueError(
            f"{label}: QSA NVFP4 host rows need NVFP4 target and MTP draft pools; "
            "a mixed KV format cannot share packed host rows."
        )
    for pool in pools:
        if pool.k_scale_buffer is None or pool.v_scale_buffer is None:
            raise ValueError(f"{label}: QSA NVFP4 pool has no block-scale buffers.")
        if pool.head_dim != pool.v_head_dim:
            raise ValueError(
                f"{label}: QSA NVFP4 HiCache requires head_dim == v_head_dim, "
                f"got {pool.head_dim} != {pool.v_head_dim}."
            )
        if _packed_row_shape(pool) != _packed_row_shape(device_pool) or (
            tuple(pool.k_scale_buffer[0].shape[1:])
            != tuple(device_pool.k_scale_buffer[0].shape[1:])
        ):
            raise ValueError(
                f"{label}: packed MTP draft rows must match the target NVFP4 "
                "row and scale geometry."
            )


class QSANVFP4KVPoolHost(MHATokenToKVPoolHost):
    """Host mirror of the packed E2M1 rows of a QSA NVFP4 KV pool.

    Rows are ``head_dim // 2`` uint8 bytes per head, copied verbatim. The
    token-linear E4M3 block scales live in ``QSANVFP4ScalePoolHost``, a sidecar
    indexed by the same host slots. Per-layer global scales are model constants
    and never move; the storage format tag namespaces L3 pages instead.
    """

    carries_qsa_nvfp4_rows = True
    storage_format_tag = QSA_NVFP4_STORAGE_FORMAT_TAG

    def __init__(self, device_pool, *args, mtp_draft_device_pools=(), **kwargs):
        _check_qsa_nvfp4_pools(
            device_pool, mtp_draft_device_pools, kwargs.get("pool_label", "kv")
        )
        super().__init__(
            device_pool, *args, mtp_draft_device_pools=mtp_draft_device_pools, **kwargs
        )

    @staticmethod
    def bytes_per_token(pools: Sequence) -> int:
        return sum(
            2 * len(pool.k_buffer) * _row_bytes(pool.k_buffer[0]) for pool in pools
        )

    def get_size_per_token(self):
        super().get_size_per_token()
        self.head_dim = int(self.device_pool.k_buffer[0].shape[-1])
        return self.head_dim * self.head_num * self.layer_num * self.dtype.itemsize * 2


class QSANVFP4ScaleView:
    """A QSA NVFP4 KV pool seen through its block scales as K/V rows.

    The scale buffers are token-linear (``[slots, heads, head_dim // 16]``), so
    the MHA host kernels move them with the same token indices as the packed
    rows. Every other attribute (layer sharding, size, device) is the pool's.
    """

    quant_method = None

    def __init__(self, pool):
        self._pool = pool
        self.k_buffer = list(pool.k_scale_buffer)
        self.v_buffer = list(pool.v_scale_buffer)
        self.head_dim = self.v_head_dim = int(self.k_buffer[0].shape[-1])
        self.store_dtype = self.k_buffer[0].dtype
        self.k_data_ptrs = torch.tensor(
            [buffer.data_ptr() for buffer in self.k_buffer],
            dtype=torch.uint64,
            device=pool.device,
        )
        self.v_data_ptrs = torch.tensor(
            [buffer.data_ptr() for buffer in self.v_buffer],
            dtype=torch.uint64,
            device=pool.device,
        )

    def __getattr__(self, name):
        return getattr(self._pool, name)


class QSANVFP4ScalePoolHost(MHATokenToKVPoolHost):
    """Host mirror of QSA NVFP4 token-linear K/V block scales.

    Sized to cover every host slot of ``anchor_host`` (the packed-row KV host
    pool) so a scale row always sits at its KV row's host index; packed MTP
    draft scales follow the target layers like their KV rows do.
    """

    def __init__(
        self,
        device_pool,
        anchor_host: QSANVFP4KVPoolHost,
        *,
        mtp_draft_device_pools: Sequence = (),
        allocator_type: str = "default",
        pool_label: str = "kv_scale",
    ):
        _check_qsa_nvfp4_pools(device_pool, mtp_draft_device_pools, pool_label)
        if anchor_host.dcp_size != 1:
            raise ValueError(f"{pool_label}: QSA NVFP4 HiCache does not support DCP.")
        super().__init__(
            QSANVFP4ScaleView(device_pool),
            host_to_device_ratio=anchor_host.size / device_pool.size,
            host_size=0,
            page_size=anchor_host.page_size,
            layout=anchor_host.layout,
            pin_memory=anchor_host.pin_memory,
            device=anchor_host.device,
            allocator_type=allocator_type,
            mtp_draft_device_pools=tuple(
                QSANVFP4ScaleView(pool) for pool in mtp_draft_device_pools
            ),
            pool_label=pool_label,
        )
        if self.size < anchor_host.size or self.layer_num != anchor_host.layer_num:
            raise ValueError(
                f"{pool_label}: scale host ({self.size} tokens, {self.layer_num} "
                f"layers) does not cover the KV host ({anchor_host.size} tokens, "
                f"{anchor_host.layer_num} layers)."
            )

    @staticmethod
    def bytes_per_token(pools: Sequence) -> int:
        return sum(
            2 * len(pool.k_scale_buffer) * _row_bytes(pool.k_scale_buffer[0])
            for pool in pools
        )
