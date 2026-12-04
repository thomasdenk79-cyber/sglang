# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

from __future__ import annotations

import ctypes
import ctypes.util
import json
import logging
import math
import mmap
import os
import re
import resource
import threading
import time
import traceback
import weakref
from bisect import bisect_left, bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache, lru_cache, partial
from typing import Callable, Optional, Union

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mmap import (
    alloc_mmap,
    hugetlb_pool_free_bytes,
    tensor_uses_hugepage,
)
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import hugepage_size_requested
from sglang.srt.runtime_context import get_memory
from sglang.srt.utils import is_hip

logger = logging.getLogger(__name__)

_is_hip = is_hip()

_CUDA_HOST_REGISTERED_RANGES_ATTR = "_sglang_cuda_host_registered_ranges"
_HOST_LOCKED_RANGE_ATTR = "_sglang_host_locked_range"
_PREPIN_ALIGNMENT = 2 * 1024 * 1024
_PREPIN_ROOM_SLACK = 64 * 1024 * 1024
_prepin_lock = threading.Lock()
_prepin_base = None
_prepin_size = 0
_prepin_cursor = 0
_prepin_initialized = False
_prepin_slices = {}
_prepin_hold = None
_prepin_task = None
_prepin_register_device = None
# The registered pieces of the arena (None = one registration of _prepin_base).
_prepin_regions = None
_prepin_pending_regions = None
_host_copy_units = threading.local()


@contextmanager
def host_copy_unit(unit: int | None):
    """Declare the memcpy blocks for host buffers allocated in this scope.

    A positive unit is a block size in bytes from the start of each buffer.
    Zero means no memcpy, and None means the entire buffer is one block.
    """
    # Memcpy across two registrations fails with invalid
    # argument. UVA kernels can use buffers with arbitrary piece edges.
    previous = getattr(_host_copy_units, "unit", None)
    _host_copy_units.unit = unit
    try:
        yield
    finally:
        _host_copy_units.unit = previous


class HostPinTask:
    """Run one host allocation and registration on a single worker."""

    def __init__(self, name: str, allocate: Callable[[], torch.Tensor]):
        def run():
            started = time.perf_counter()
            try:
                buffer = allocate()
            except BaseException as exc:
                # A failed registration can leave the mmap in a traceback frame.
                traceback.clear_frames(exc.__traceback__)
                raise
            return buffer, time.perf_counter() - started

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        try:
            self._future = self._executor.submit(run)
        finally:
            self._executor.shutdown(wait=False)

    def join(self) -> tuple[torch.Tensor, float, float]:
        started = time.perf_counter()
        self._executor.shutdown()
        buffer, duration = self._future.result()
        return buffer, time.perf_counter() - started, duration


def prepin_host_arena() -> None:
    """Start populating and registering the process-wide host arena."""
    global _prepin_task, _prepin_register_device, _prepin_pending_regions
    with _prepin_lock:
        if _prepin_initialized or _prepin_task is not None:
            return
        value = os.environ.get("SGLANG_HICACHE_PREPIN_BYTES", "")
        if not value:
            return
        if re.fullmatch(r"[+-]?[0-9]+", value) is None or int(value, 10) < 0:
            raise ValueError(
                "SGLANG_HICACHE_PREPIN_BYTES must be a non-negative decimal "
                f"integer (bytes); got {value!r}"
            )
        n = int(value, 10)
        if n == 0:
            return
        if os.environ.get("SGLANG_HICACHE_PREPIN_ASYNC") == "1":
            device = torch.cuda.current_device()
            # With SGLANG_HICACHE_PREPIN_LATE=1 the prepin starts after the
            # load and can still run during the CUDA graph captures. A cudaHostRegister
            # from another thread during a capture invalidates it, so the
            # worker only populates and wait_for_prepin() registers on the joining thread
            # (the pool init, after the captures).
            late = os.environ.get("SGLANG_HICACHE_PREPIN_LATE", "0") == "1"
            # With SGLANG_HICACHE_PREPIN_REGISTER_EARLY=1 the worker
            # registers right after the populate, with its own thread's stream capture mode
            # set to relaxed (the way PyTorch's allocator calls cudaMalloc during a capture),
            # so the register no longer waits for the pool init on the main path. Without the
            # runtime call it stays on the joining thread as above.
            early = (
                late
                and os.environ.get("SGLANG_HICACHE_PREPIN_REGISTER_EARLY", "0") == "1"
                and _capture_mode_exchange() is not None
            )
            _prepin_register_device = device if late and not early else None
            # With SGLANG_HICACHE_PREPIN_REGISTER_PIECE_MB=<MiB> > 0 the
            # early (EJ) register goes in page-aligned pieces, each in relaxed mode. One 32 GB
            # cudaHostRegister holds this process's mmap lock for ~1 s, so the main thread's
            # brk/mmap waited the whole time even with the call on the worker (EJ, 1130x); with
            # pieces it waits at most about one piece. Default 0 = one register (EJ as is);
            # ignored without EJ.
            piece = (
                _ple_chunk_bytes("SGLANG_HICACHE_PREPIN_REGISTER_PIECE_MB", 0, mmap.PAGESIZE)
                if early
                else 0
            )
            # Put page-aligned piece edges on a copy-unit
            # grid so matching memcpy blocks can stay within one registration.
            if piece > 0:
                value = os.environ.get("SGLANG_HICACHE_PREPIN_REGISTER_UNIT") or "0"
                try:
                    unit = int(value, 10)
                    if unit < 0 or re.fullmatch(r"[+-]?[0-9]+", value) is None:
                        raise ValueError
                except ValueError:
                    logger.warning(
                        "hicache prepin: SGLANG_HICACHE_PREPIN_REGISTER_UNIT must "
                        "be a non-negative decimal integer; ignoring it"
                    )
                    unit = 0
                if unit > 0:
                    grid = math.lcm(unit, mmap.PAGESIZE)
                    piece = max(1, piece // grid) * grid
            _prepin_pending_regions = [] if 0 < piece < n else None
            _prepin_task = HostPinTask(
                "hicache-prepin",
                partial(
                    _register_prepin_arena, n, device=device,
                    register=not late or early, relaxed=early,
                    piece=piece, regions_out=_prepin_pending_regions,
                ),
            )
        else:
            _publish_prepin(_register_prepin_arena(n), n)


def _register_prepin_arena(
    n: int,
    *,
    device: int | None = None,
    register: bool = True,
    relaxed: bool = False,
    piece: int = 0,
    regions_out: list | None = None,
) -> torch.Tensor:
    logger.info("hicache prepin: start bytes=%d", n)
    start = time.perf_counter()
    base = (
        alloc_mmap((n,), torch.uint8)
        if device is None
        else alloc_mmap((n,), torch.uint8, release_gil=True)
    )
    populated = time.perf_counter()
    logger.info("hicache prepin: populated bytes=%d in %.2f s", n, populated - start)
    if not register:
        logger.info("hicache prepin: register left to the joining thread")
        return base
    if device is None:
        _cuda_host_register(base)
    else:
        torch.cuda.set_device(device)
        if relaxed and regions_out is not None and 0 < piece < n:
            _register_pieces_relaxed(base, n, piece, regions_out)
        elif relaxed:
            _cuda_host_register_relaxed(base)
        else:
            _cuda_host_register(base, release_gil=True)
    registered = time.perf_counter()
    if regions_out:
        how = " (worker thread, relaxed capture mode, %d pieces of %g MiB, piece bytes=%d)" % (
            len(regions_out), piece / (1 << 20), piece,
        )
    else:
        how = " (EJ: worker thread, relaxed capture mode)" if relaxed else ""
    logger.info(
        "hicache prepin: registered bytes=%d in %.2f s (total %.2f s)%s",
        n, registered - populated, registered - start, how,
    )
    return base


def _register_pieces_relaxed(base: torch.Tensor, n: int, piece: int, regions_out: list) -> None:
    """Register the arena piece by piece, each call in relaxed capture mode (see SGLANG_HICACHE_PREPIN_REGISTER_EARLY).

    Appends each registered piece to regions_out. On a failure, unregisters the pieces already
    done (also in relaxed mode), empties regions_out and raises. The GPU reaches the arena
    through the host pointer (UVA), so the pieces cover the same range as one registration.
    """
    flat = base.view(-1).view(torch.uint8)
    assert flat.numel() == n, (flat.numel(), n)
    try:
        for offset in range(0, n, piece):
            region = flat[offset : min(offset + piece, n)]
            _cuda_host_register_relaxed(region)
            regions_out.append(region)
    except BaseException:
        done = list(regions_out)
        regions_out.clear()
        _unregister_pieces(done, relaxed=True)
        raise


def _unregister_pieces(regions, *, relaxed: bool = False) -> None:
    """Unregister every piece once; a failing piece is logged and the rest still go."""
    exchange = _capture_mode_exchange() if relaxed else None
    for region in regions:  # in order (the driver does not care; the CPU test checks the order)
        mode = ctypes.c_int(_CAPTURE_MODE_RELAXED)
        swapped = exchange is not None and exchange(ctypes.byref(mode)) == 0
        try:
            _unregister_host_buffer(region)
        except Exception:  # noqa: BLE001 - one piece must not keep the others registered
            logger.exception("hicache prepin: unregister of a piece failed ptr=%#x", region.data_ptr())
        finally:
            if swapped:
                exchange(ctypes.byref(mode))


_CAPTURE_MODE_RELAXED = 2  # cudaStreamCaptureModeRelaxed


@cache
def _capture_mode_exchange():
    # cudaThreadExchangeStreamCaptureMode from the runtime PyTorch already loaded (the
    # same lookup as _host_register_without_gil). The mode is per calling thread.
    major = (torch.version.cuda or "").split(".")[0]
    soname = f"libcudart.so.{major if major != '11' else '11.0'}"
    try:
        exchange = ctypes.CDLL(soname).cudaThreadExchangeStreamCaptureMode
    except (OSError, AttributeError):
        logger.warning("Could not resolve cudaThreadExchangeStreamCaptureMode in %s", soname)
        return None
    exchange.argtypes = [ctypes.POINTER(ctypes.c_int)]
    exchange.restype = ctypes.c_int
    return exchange


def _cuda_host_register_relaxed(buffer: torch.Tensor) -> None:
    """cudaHostRegister from a worker thread that must not invalidate a capture elsewhere.

    In the default (global) mode, an unsafe call such as cudaHostRegister from any thread
    while another thread captures invalidates that capture. Relaxed mode on
    this thread only lets the call through; the thread's previous mode comes back after.
    """
    exchange = _capture_mode_exchange()
    mode = ctypes.c_int(_CAPTURE_MODE_RELAXED)
    rc = exchange(ctypes.byref(mode))
    if rc != 0:
        raise RuntimeError(f"cudaThreadExchangeStreamCaptureMode failed (rc={rc})")
    try:
        _cuda_host_register(buffer, release_gil=True)
    finally:
        exchange(ctypes.byref(mode))  # mode holds the previous value: put it back


def _publish_prepin(base: torch.Tensor, size: int, regions: list | None = None) -> None:
    global _prepin_base, _prepin_size, _prepin_initialized, _prepin_hold, _prepin_regions
    # Publish only after successful registration; retain the owning mapping.
    _prepin_base = base
    _prepin_hold = base
    _prepin_size = size
    _prepin_regions = list(regions) if regions else None
    _prepin_initialized = True


def wait_for_prepin() -> None:
    global _prepin_task, _prepin_register_device, _prepin_pending_regions
    with _prepin_lock:
        if _prepin_task is None:
            return
        regions, _prepin_pending_regions = _prepin_pending_regions, None
        base, waited, duration = _prepin_task.join()
        _prepin_task = None
        logger.info("hicache prepin: join wait=%.3f s background=%.3f s", waited, duration)
        device, _prepin_register_device = _prepin_register_device, None
        if device is not None:
            started = time.perf_counter()
            with torch.cuda.device(device):
                _cuda_host_register(base, release_gil=True)
            logger.info(
                "hicache prepin: registered bytes=%d on the joining thread in %.2f s",
                base.numel(), time.perf_counter() - started,
            )
        _publish_prepin(base, base.numel(), regions)


def prepin_room_bytes() -> int:
    """Conservative pool capacity remaining in the already registered arena."""
    wait_for_prepin()
    with _prepin_lock:
        if _prepin_base is None:
            return 0
        off = (
            (_prepin_cursor + _PREPIN_ALIGNMENT - 1)
            // _PREPIN_ALIGNMENT * _PREPIN_ALIGNMENT
        )
        return max(0, _prepin_size - off - _PREPIN_ROOM_SLACK)


class HostTensorAllocator:
    def __init__(self):
        """Initialize the HostTensorAllocator."""
        self.dtype = None
        self.dims = None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu", (
            f"HostTensorAllocator only supports CPU allocations; got device={device!r}"
        )
        self.dtype = dtype
        self.dims = dims
        return alloc_mmap(dims, dtype)

    @classmethod
    def free_hugetlb_bytes(cls) -> int:
        """Free hugetlb-pool bytes allocate() could map from, else 0.

        Only the base allocate() maps MAP_HUGETLB (alloc_mmap honors
        SGLANG_HUGEPAGE_SIZE). A subclass that overrides allocate() gets its
        memory elsewhere and is credited nothing unless it overrides this too.
        """
        if not cls.supports_hugetlb():
            return 0
        return hugetlb_pool_free_bytes()

    @classmethod
    def supports_hugetlb(cls) -> bool:
        """Whether allocate() can honor the SGLANG hugepage policy."""
        return cls.allocate is HostTensorAllocator.allocate


class ShmHostTensorAllocator(HostTensorAllocator):
    def __init__(self):
        super().__init__()
        self.fds = []
        self.mms = []

    @property
    def fd(self):
        return self.fds[0] if self.fds else None

    @property
    def mm(self):
        return self.mms[0] if self.mms else None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu", (
            f"ShmHostTensorAllocator only supports CPU allocations; got device={device!r}"
        )
        self.dtype = dtype
        self.dims = dims
        from sglang.srt.mem_cache.storage.mmap import alloc_shm

        tensor, fd, mm = alloc_shm(dims, dtype)
        self.fds.append(fd)
        self.mms.append(mm)
        return tensor

    def __del__(self):
        for fd in getattr(self, "fds", []):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.fds = []


def _get_allocator_class_from_storage(
    allocator_type: str,
) -> type[HostTensorAllocator]:
    """The allocator class a storage backend resolves to, without instantiation.

    Each backend probe performs the third-party import the allocator's own
    construction performs, so an unimportable backend raises here exactly as
    get_allocator_from_storage() sees at instantiation (and falls back to the
    default allocator); tensorcast's SCRATCH transfer mode resolves there too.
    """
    if allocator_type == "mooncake":
        # MooncakeHostTensorAllocator.__init__ imports this.
        from mooncake.store import MooncakeHostMemAllocator  # noqa: F401

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeHostTensorAllocator,
        )

        return MooncakeHostTensorAllocator
    if allocator_type == "mori":
        from sglang.srt.mem_cache.storage.umbp.umbp_host_allocator import (
            UMBPHostTensorAllocator,
            _import_umbp,
        )

        _import_umbp()
        return UMBPHostTensorAllocator
    if allocator_type == "shm":
        return ShmHostTensorAllocator
    if allocator_type == "tensorcast":
        from sglang.srt.mem_cache.storage.tensorcast_store.host_allocator import (
            tensorcast_host_allocator_class_from_runtime,
        )

        return tensorcast_host_allocator_class_from_runtime()
    return HostTensorAllocator


def get_allocator_from_storage(allocator_type):
    if allocator_type == "mooncake":
        try:
            return _get_allocator_class_from_storage(allocator_type)()
        except ImportError:
            logger.warning(
                "Mooncake's tensor allocator requires mooncake >= 0.3.8.post1. "
                "Please upgrade Mooncake by 'pip install mooncake-transfer-engine --upgrade'. "
                "Fallback to use default allocator."
            )
            return HostTensorAllocator()
    if allocator_type == "mori":
        try:
            return _get_allocator_class_from_storage(allocator_type)()
        except (ImportError, RuntimeError) as exc:
            logger.warning(
                "UMBPHostTensorAllocator unavailable (%s). "
                "Falling back to torch.empty-based allocator.",
                exc,
            )
            return HostTensorAllocator()
    if allocator_type == "tensorcast":
        try:
            from sglang.srt.mem_cache.storage.tensorcast_store.host_allocator import (
                get_tensorcast_host_allocator_from_runtime,
            )

            return get_tensorcast_host_allocator_from_runtime()
        except ImportError:
            logger.warning(
                "TensorCast's tensor allocator requires tensorcast >= 0.1.1. Please install TensorCast by 'pip install tensorcast' or build from source by following https://tensorcast.ai/development/build-from-source/. Fallback to use default allocator"
            )
            return HostTensorAllocator()
    return _get_allocator_class_from_storage(allocator_type)()


def get_allocator_type() -> str:
    """The host-allocator kind the published HiCache configuration asks for."""

    backend = get_memory().hicache_storage_backend
    if backend == "shm":
        return "shm"
    if backend == "dynamic":
        extra_config_str = get_memory().hicache_storage_backend_extra_config
        if extra_config_str:
            try:
                config = json.loads(extra_config_str)
                if config.get("allocator") == "shm":
                    return "shm"
            except Exception:
                pass
    return backend or "default"


@cache
def _host_register_without_gil():
    # CDLL releases the GIL for the runtime call. The NVIDIA runtime is already
    # loaded by PyTorch, which also sets the device on the calling thread.
    major = (torch.version.cuda or "").split(".")[0]
    soname = f"libcudart.so.{major if major != '11' else '11.0'}"
    try:
        register = ctypes.CDLL(soname).cudaHostRegister
    except (OSError, AttributeError):
        logger.warning("Could not resolve cudaHostRegister in %s; using PyTorch", soname)
        return None
    register.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    register.restype = ctypes.c_int
    return register


def get_storage_page_align(layout: str, allocator_type: str) -> int:
    """Bytes each host page's stride is rounded up to; 1 keeps pages packed.

    The storage backend asks for it: NIXL under O_DIRECT moves a
    ``page_first_direct`` page in place only if it starts on a block and spans
    whole blocks.
    """
    if layout != "page_first_direct" or allocator_type != "nixl":
        return 1
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
    )
    from sglang.srt.mem_cache.storage.nixl.nixl_utils import host_page_align

    extra_config = HybridCacheController.parse_storage_backend_extra_config(
        get_memory().hicache_storage_backend_extra_config
    )[0]
    return host_page_align(extra_config)


def get_allocator_class_from_storage(
    allocator_type: str,
) -> type[HostTensorAllocator]:
    """Best-effort allocator class for preflight budget checks."""
    try:
        return _get_allocator_class_from_storage(allocator_type)
    except (ImportError, RuntimeError):
        return HostTensorAllocator


def _cuda_host_register(
    buffer: torch.Tensor,
    registration_granularity_bytes: int | None = None,
    *,
    release_gil: bool = False,
) -> None:
    # Avoid oversized cudaHostRegister calls on large host pools.
    cudart = torch.cuda.cudart()
    # A worker thread registering a large arena must not hold the GIL.
    register = _host_register_without_gil() if release_gil else None
    base = buffer.data_ptr()
    total = buffer.numel() * buffer.element_size()
    # cudaHostRegister requires hugetlb-backed ranges whose base or size are
    # hugepage-aligned, so round the size up to the hugepage size.
    hugepage_size = hugepage_size_requested() if tensor_uses_hugepage(buffer) else 0
    if hugepage_size:
        total = -(-total // hugepage_size) * hugepage_size
    chunk_limit_bytes = (
        max(envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB.get(), 1) * 1024**3
    )
    # Preserve the legacy single-call behavior unless the caller provides a
    # copy granularity. Splitting an unknown page-first layout at an arbitrary
    # byte offset can make one cudaMemcpyBatchAsync span two registrations.
    chunk_bytes = total
    if registration_granularity_bytes is not None:
        if registration_granularity_bytes <= 0:
            raise ValueError(
                "registration_granularity_bytes must be positive, got "
                f"{registration_granularity_bytes}"
            )
        # Every internal boundary must align to both a complete copy unit and
        # a hugepage. Rounding to either grid separately can break the other.
        alignment_bytes = math.lcm(registration_granularity_bytes, hugepage_size or 1)
        if alignment_bytes > chunk_limit_bytes:
            raise ValueError(
                "Host registration alignment exceeds the configured chunk limit: "
                f"granularity={registration_granularity_bytes}, "
                f"hugepage={hugepage_size}, alignment={alignment_bytes}, "
                f"chunk_limit={chunk_limit_bytes}"
            )
        chunk_bytes = (chunk_limit_bytes // alignment_bytes) * alignment_bytes
    registered_ranges: list[tuple[int, int]] = []
    try:
        offset = 0
        while offset < total:
            size = min(chunk_bytes, total - offset)
            ptr = base + offset
            if register is None:
                err = cudart.cudaHostRegister(ptr, size, 0)
            else:
                err = cudart.cudaError(register(ptr, size, 0))
            rc = int(err)
            if rc != 0:
                raise RuntimeError(
                    f"cudaHostRegister failed (rc={rc}, "
                    f"{cudart.cudaGetErrorString(err)}) at offset={offset} size={size} "
                    f"(total={total}, chunk_limit={chunk_bytes}); host buffer is not "
                    f"pinned and device transfers may silently return stale data."
                )
            registered_ranges.append((ptr, size))
            offset += size

        # Keep the exact registration bases alive with the tensor. CUDA requires
        # cudaHostUnregister to receive each base pointer, not just the tensor's
        # original base once after several independent registrations.
        setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, registered_ranges)
    except Exception:
        remaining_ranges = _cuda_host_unregister_ranges(
            cudart, registered_ranges, operation="registration rollback"
        )
        if remaining_ranges:
            setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)
        raise
    if total > 0:
        _mlock_host_buffer(buffer)


def _cuda_host_unregister_ranges(
    cudart, registered_ranges: list[tuple[int, int]], *, operation: str
) -> list[tuple[int, int]]:
    failed_ranges = []
    for ptr, size in reversed(registered_ranges):
        err = cudart.cudaHostUnregister(ptr)
        rc = int(err)
        if rc != 0:
            failed_ranges.append((ptr, size))
            logger.warning(
                "cudaHostUnregister failed during %s (rc=%d, %s) for ptr=%#x size=%d",
                operation,
                rc,
                cudart.cudaGetErrorString(err),
                ptr,
                size,
            )
    failed_ranges.reverse()
    return failed_ranges


def _cuda_host_unregister(buffer: torch.Tensor) -> None:
    global _prepin_base, _prepin_regions
    with _prepin_lock:
        if buffer.data_ptr() in _prepin_slices:
            del _prepin_slices[buffer.data_ptr()]
            if _prepin_slices:
                return
            # The last live slice releases the registration of the whole arena; the mapping itself stays alive in _prepin_hold so remaining views never dangle.
            base, regions = _prepin_base, _prepin_regions
            try:
                if regions is not None:
                    _unregister_pieces(regions)  # A failed merge can leave no pieces
                else:
                    _unregister_host_buffer(base)
            finally:
                _prepin_base = None
                _prepin_regions = None
                _prepin_slices.clear()
            return
    _unregister_host_buffer(buffer)


def _unregister_host_buffer(buffer: torch.Tensor) -> None:
    cudart = torch.cuda.cudart()
    registered_ranges = getattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, None)
    if registered_ranges is None:
        # Compatibility for buffers registered before range metadata was added.
        registered_ranges = [
            (buffer.data_ptr(), buffer.numel() * buffer.element_size())
        ]
    if not registered_ranges:
        return

    remaining_ranges = _cuda_host_unregister_ranges(
        cudart, registered_ranges, operation="host-pool destroy"
    )
    setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)
    if not remaining_ranges:
        _munlock_host_buffer(buffer)


@lru_cache(maxsize=1)
def _libc() -> ctypes.CDLL:
    lib = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    lib.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.mlock.restype = ctypes.c_int
    lib.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.munlock.restype = ctypes.c_int
    return lib


def _memlock_state() -> str:
    """This process's memlock limits, CAP_IPC_LOCK and locked memory, for logs."""
    status = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, value = line.partition(":")
            status[key] = value.strip()
    cap_eff = status.get("CapEff")
    cap_ipc_lock = None if cap_eff is None else bool((int(cap_eff, 16) >> 14) & 1)
    soft, hard = (
        "unlimited" if limit == resource.RLIM_INFINITY else limit
        for limit in resource.getrlimit(resource.RLIMIT_MEMLOCK)
    )
    return (
        f"RLIMIT_MEMLOCK soft={soft} hard={hard}, CAP_IPC_LOCK={cap_ipc_lock}, "
        f"VmLck {status.get('VmLck')}"
    )


def _mlock_host_buffer(buffer: torch.Tensor) -> None:
    """mlock a pinned host buffer so that page aging never scans its pages.

    Pinning keeps the pages resident but leaves them on the evictable LRU, and
    aging clears the accessed flag of every page it scans there. Where the GPU
    reads host memory through the CPU page tables (ATS), its next access to such
    a page takes a page fault, which slows copies out of the buffer. Locked pages
    sit on the unevictable LRU and are not scanned.

    The lock only keeps device reads fast; the buffer is pinned either way. So a
    refused lock (a memlock limit below the buffer size without CAP_IPC_LOCK, as
    in many containers) logs a warning with the limits instead of failing.
    """
    ptr = buffer.data_ptr()
    size = buffer.numel() * buffer.element_size()
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY and (
        hard == resource.RLIM_INFINITY or soft < hard
    ):
        # Raising the soft limit up to the hard limit needs no privilege.
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
    start = time.perf_counter()
    rc = _libc().mlock(ctypes.c_void_p(ptr), ctypes.c_size_t(size))
    err = ctypes.get_errno()
    elapsed = time.perf_counter() - start
    if rc != 0:
        logger.warning(
            "mlock of a %.2f GiB pinned host buffer at %#x failed: errno %d (%s); "
            "%s. The buffer stays pinned but unlocked, so where the GPU reads host "
            "memory through the CPU page tables, page aging can make its reads of "
            "the buffer fault. Raise the memlock limit or grant CAP_IPC_LOCK.",
            size / 2**30,
            ptr,
            err,
            os.strerror(err),
            _memlock_state(),
        )
        return
    setattr(buffer, _HOST_LOCKED_RANGE_ATTR, (ptr, size))
    logger.info(
        "Host buffer mlock: %.2f GiB at [%#x, %#x) locked in %.2f s; %s",
        size / 2**30,
        ptr,
        ptr + size,
        elapsed,
        _memlock_state(),
    )


def _munlock_host_buffer(buffer: torch.Tensor) -> None:
    locked_range = getattr(buffer, _HOST_LOCKED_RANGE_ATTR, None)
    if locked_range is None:
        return
    ptr, size = locked_range
    if _libc().munlock(ctypes.c_void_p(ptr), ctypes.c_size_t(size)) != 0:
        err = ctypes.get_errno()
        logger.warning(
            "munlock failed during host-pool destroy (errno %d, %s) for ptr=%#x size=%d",
            err,
            os.strerror(err),
            ptr,
            size,
        )
        return
    setattr(buffer, _HOST_LOCKED_RANGE_ATTR, None)


@lru_cache(maxsize=1)
def _hip_runtime() -> ctypes.CDLL:
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        find_loaded_library,
    )

    # Bind the copy torch loaded; dlopen by soname could load a second HIP runtime.
    path = find_loaded_library("libamdhip64")
    if path is None:
        raise RuntimeError("libamdhip64 is not loaded in this process")
    lib = ctypes.CDLL(path)
    lib.hipHostMalloc.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    lib.hipHostMalloc.restype = ctypes.c_int
    lib.hipHostFree.argtypes = [ctypes.c_void_p]
    lib.hipHostFree.restype = ctypes.c_int
    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    return lib


def _hip_host_malloc(nbytes: int) -> int:
    lib = _hip_runtime()
    ptr = ctypes.c_void_p()
    # hipHostMallocDefault, the flags torch's pinned allocator uses.
    rc = lib.hipHostMalloc(ctypes.byref(ptr), nbytes, 0)
    if rc != 0:
        raise RuntimeError(
            f"hipHostMalloc of {nbytes / 1e9:.2f} GB for a HiCache host pool failed "
            f"(rc={rc}, {lib.hipGetErrorString(rc).decode()}). With "
            "HSA_USERPTR_FOR_PAGED_MEM=0 host pools are GTT memory, which all ranks "
            "on a node share up to /sys/class/drm/card*/device/mem_info_gtt_total. "
            "Reduce --hicache-size or unset HSA_USERPTR_FOR_PAGED_MEM."
        )
    return ptr.value


def _hip_host_free(ptr: int) -> None:
    rc = _hip_runtime().hipHostFree(ptr)
    if rc != 0:
        logger.warning("hipHostFree failed (rc=%d) for ptr=%#x", rc, ptr)


@lru_cache(maxsize=1)
def _log_hip_owned_host_pool() -> None:
    logger.info(
        "HSA_USERPTR_FOR_PAGED_MEM=0: allocating HiCache host pools with "
        "hipHostMalloc (GTT) instead of hipHostRegister (USERPTR)."
    )
    if envs.SGLANG_HUGEPAGE_SIZE.get():
        logger.warning(
            "SGLANG_HUGEPAGE_SIZE is ignored for hipHostMalloc HiCache host pools."
        )


def hip_host_memory_is_gtt(
    allocator: Optional[Union[HostTensorAllocator, type[HostTensorAllocator]]],
) -> bool:
    """Whether host memory pinned through ``allocator`` (an instance or its class)
    is hipHostMalloc'd GTT memory, which HSA_USERPTR_FOR_PAGED_MEM=0 selects on ROCm."""
    allocator_cls = allocator if isinstance(allocator, type) else type(allocator)
    return (
        _is_hip
        and os.environ.get("HSA_USERPTR_FOR_PAGED_MEM") == "0"
        # Any other caller owns its backing (shm fds, registered buffers): USERPTR.
        and allocator_cls is HostTensorAllocator
    )


def _uses_hip_owned_host_memory(
    pin_memory: bool, allocator: HostTensorAllocator
) -> bool:
    # hipHostRegister memory is USERPTR even with HSA_USERPTR_FOR_PAGED_MEM=0; any page
    # migration in it stalls every GPU queue while KFD revalidates. GTT never migrates.
    return pin_memory and hip_host_memory_is_gtt(allocator)


def alloc_owned_host_tensor(
    dims: tuple,
    dtype: torch.dtype,
    alloc: Callable[[int], int],
    free: Callable[[int], None],
) -> torch.Tensor:
    """A host tensor over ``alloc(nbytes)`` memory, released by ``free(ptr)``.

    Unlike torch pin_memory, whose host allocator rounds each block up to a
    power of two, the allocation has exactly the tensor's size.
    """
    numel = math.prod(dims)
    nbytes = numel * dtype.itemsize
    ptr = alloc(nbytes)
    try:
        array = (ctypes.c_uint8 * nbytes).from_address(ptr)
        buffer = torch.frombuffer(array, dtype=dtype, count=numel).reshape(dims)
    except BaseException:
        free(ptr)
        raise
    # Freed with the tensor's last view; at interpreter exit the driver reclaims it.
    weakref.finalize(array, free, ptr).atexit = False
    return buffer


def _alloc_hip_host_tensor(dims: tuple, dtype: torch.dtype) -> torch.Tensor:
    # Not torch pin_memory: a 180 GB pool would pin 256 GiB of GTT.
    buffer = alloc_owned_host_tensor(
        dims=dims, dtype=dtype, alloc=_hip_host_malloc, free=_hip_host_free
    )
    # Not host-registered, so HostKVCache.destroy() must not cudaHostUnregister it.
    setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, [])
    return buffer


def _release_registered_mmap(buffer: torch.Tensor, cuda_device: torch.device) -> None:
    with torch.cuda.device(cuda_device):
        _unregister_host_buffer(buffer)


def alloc_registered_mmap(
    dims: tuple,
    dtype: torch.dtype,
    *,
    thp: bool,
    cuda_device: torch.device,
    private: bool = False,
    release_gil: bool = False,
) -> torch.Tensor:
    """Allocate a standalone UVA tensor and unregister it when its storage dies."""
    started = time.perf_counter()
    buffer = alloc_mmap(
        dims, dtype, thp=thp, private=private, release_gil=release_gil, label="PLE"
    )
    populated = time.perf_counter()
    # frombuffer ties the registration lifetime to the storage shared by
    # Parameters and views. The finalizer holds the mapping until unregister.
    n_bytes = buffer.numel() * buffer.element_size()
    owner = (ctypes.c_uint8 * n_bytes).from_address(buffer.data_ptr())
    tensor = torch.frombuffer(owner, dtype=dtype).view(dims)
    with torch.cuda.device(cuda_device):
        _cuda_host_register(buffer, release_gil=release_gil)
    cleanup = weakref.finalize(owner, _release_registered_mmap, buffer, cuda_device)
    cleanup.atexit = False  # The driver releases registrations at process exit.
    logger.info(
        "Registered host mmap: bytes=%d thp=%s populate=%.3fs register=%.3fs",
        n_bytes, thp, populated - started, time.perf_counter() - populated,
    )
    return tensor


def alloc_registered_memfd(
    fd: int,
    dims: tuple,
    dtype: torch.dtype,
    *,
    cuda_device: torch.device,
    release_gil: bool = False,
) -> torch.Tensor:
    """Map a filled PLE memfd, taking ownership of its descriptor."""
    import mmap

    from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
        _MADV_POPULATE_WRITE,
        _madvise_without_gil,
    )

    started = time.perf_counter()
    n_bytes = math.prod(dims) * dtype.itemsize
    alloc_bytes = -(-n_bytes // mmap.PAGESIZE) * mmap.PAGESIZE
    try:
        mm = mmap.mmap(
            fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE
        )
    finally:
        os.close(fd)

    # Both the populate and cudaHostRegister hold this process's mmap_lock while they walk the
    # table, so the main thread's mmap/munmap/brk (Python arenas, malloc, safetensors maps) wait behind them. With the
    # 1 GiB populate chunks and one 51 GB register the target load's main thread stood still ~4 s. Smaller pieces let
    # it in between. SGLANG_PLE_EARLY_POPULATE_CHUNK_MB (default 1024 = as before), SGLANG_PLE_EARLY_REGISTER_CHUNK_MB
    # (default 0 = one register for the whole table, as before).
    populate_chunk = _ple_chunk_bytes("SGLANG_PLE_EARLY_POPULATE_CHUNK_MB", 1024, mmap.PAGESIZE)
    register_chunk = _ple_chunk_bytes("SGLANG_PLE_EARLY_REGISTER_CHUNK_MB", 0, mmap.PAGESIZE)
    if os.environ.get("SGLANG_PLE_EARLY_POPULATE", "write") == "write":
        advise = partial(_madvise_without_gil, mm) if release_gil else mm.madvise
        chunk = populate_chunk
        try:
            for offset in range(0, alloc_bytes, chunk):
                advise(_MADV_POPULATE_WRITE, offset, min(chunk, alloc_bytes - offset))
        except OSError:
            pass  # Registration will fault in any pages that are still missing.
    populated = time.perf_counter()

    buffer = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    owner = (ctypes.c_uint8 * n_bytes).from_address(buffer.data_ptr())
    tensor = torch.frombuffer(owner, dtype=dtype).view(dims)
    if register_chunk <= 0 or register_chunk >= n_bytes:
        with torch.cuda.device(cuda_device):
            _cuda_host_register(buffer, release_gil=release_gil)
        cleanup = weakref.finalize(owner, _release_registered_mmap, buffer, cuda_device)
        pieces = 1
    else:
        regions = _register_in_pieces(buffer, n_bytes, register_chunk, cuda_device, release_gil)
        cleanup = weakref.finalize(owner, _release_registered_pieces, regions, cuda_device)
        pieces = len(regions)
    cleanup.atexit = False
    if pieces == 1 and populate_chunk == 1 << 30:
        logger.info(
            "Registered host memfd: bytes=%d populate=%.3fs register=%.3fs",
            n_bytes, populated - started, time.perf_counter() - populated,
        )
    else:
        logger.info(
            "Registered host memfd: bytes=%d populate=%.3fs register=%.3fs "
            "(populate chunk %d MiB, register pieces %d)",
            n_bytes, populated - started, time.perf_counter() - populated,
            populate_chunk >> 20, pieces,
        )
    return tensor


def _ple_chunk_bytes(name: str, default_mb: int, page: int) -> int:
    """Page-multiple bytes from a MiB setting; a bad or negative value means the default."""
    try:
        mb = int(os.environ.get(name, default_mb))
    except ValueError:
        mb = default_mb
    if mb < 0:
        mb = default_mb
    return (mb << 20) // page * page


def _register_in_pieces(buffer, n_bytes, piece, cuda_device, release_gil):
    """cudaHostRegister one mapping in page-aligned pieces; on a failure, unregister the done ones and raise.

    The GPU reads the table through the host pointer (UVA), and each piece is mapped at its own host address, so the
    pieces together cover the same range as one registration would.
    """
    flat = buffer.view(-1).view(torch.uint8)
    assert flat.numel() == n_bytes
    regions = []
    with torch.cuda.device(cuda_device):
        try:
            for offset in range(0, n_bytes, piece):
                region = flat[offset : min(offset + piece, n_bytes)]
                _cuda_host_register(region, release_gil=release_gil)
                regions.append(region)
        except BaseException:
            for region in regions:  # in order (the driver does not care; the CPU test mock pops in order)
                _unregister_host_buffer(region)
            raise
    return regions


def _release_registered_pieces(regions, cuda_device: torch.device) -> None:
    with torch.cuda.device(cuda_device):
        for region in regions:  # in order (the driver does not care; the CPU test mock pops in order)
            _unregister_host_buffer(region)


def _prepin_copy_offset(off: int, n_bytes: int, block: int) -> int:
    """Fit the copy blocks of an in-bounds slice while holding _prepin_lock."""
    global _prepin_base, _prepin_regions
    # Move the slice or merge its overlapping registrations
    # if a piece edge would otherwise sit inside a CUDA memcpy block.
    base, regions = _prepin_base, _prepin_regions
    base_ptr = base.data_ptr()
    edges = [region.data_ptr() - base_ptr for region in regions[1:]]
    first = bisect_right(edges, off)
    last = bisect_left(edges, off + n_bytes)
    if all((edge - off) % block == 0 for edge in edges[first:last]):
        return off

    moved = edges[first]
    moved_end = moved + n_bytes
    if moved_end <= _prepin_size and all(
        (edge - moved) % block == 0
        for edge in edges[first + 1 : bisect_left(edges, moved_end)]
    ):
        logger.info(
            "hicache prepin: slice moved to a piece edge offset=%d skipped=%d bytes",
            moved, moved - off,
        )
        return moved

    start = regions[first].data_ptr() - base_ptr
    end = regions[last].data_ptr() - base_ptr + regions[last].numel()
    merged = base[start:end]
    started = time.perf_counter()
    _unregister_pieces(regions[first : last + 1], relaxed=True)
    try:
        _cuda_host_register_relaxed(merged)
    except BaseException:
        # Disable further carving and retain only live registrations for release.
        del regions[first : last + 1]
        _prepin_base = None
        if not _prepin_slices:
            _unregister_pieces(regions, relaxed=True)
            _prepin_regions = None
        raise
    regions[first : last + 1] = [merged]
    logger.warning(
        "hicache prepin: merged pieces %d..%d bytes=%d for a slice whose copies "
        "would cross a piece edge in %.2f s",
        first, last, end - start, time.perf_counter() - started,
    )
    return off


def alloc_with_host_register(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: HostTensorAllocator,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate tensor and pin host memory: register it with cudaHostRegister, then
    mlock it. Pinning only applies when pin_memory=True. On ROCm with
    HSA_USERPTR_FOR_PAGED_MEM=0, default-allocator pools come from hipHostMalloc.
    """
    if _uses_hip_owned_host_memory(pin_memory=pin_memory, allocator=allocator):
        assert device == "cpu", f"HiCache host pools are CPU memory; got {device!r}"
        _log_hip_owned_host_pool()
        return _alloc_hip_host_tensor(dims=dims, dtype=dtype)
    no_room = None
    if pin_memory:
        wait_for_prepin()
    if pin_memory and type(allocator) is HostTensorAllocator:
        with _prepin_lock:
            if _prepin_base is not None:
                n_bytes = math.prod(dims) * dtype.itemsize
                if n_bytes > 0:
                    assert (
                        device == "cpu"
                    ), f"HostTensorAllocator only supports CPU allocations; got device={device!r}"
                    global _prepin_cursor
                    off = (
                        (_prepin_cursor + _PREPIN_ALIGNMENT - 1)
                        // _PREPIN_ALIGNMENT * _PREPIN_ALIGNMENT
                    )
                    left = max(0, _prepin_size - off)
                    if off + n_bytes <= _prepin_size:
                        if _prepin_regions is not None and len(_prepin_regions) > 1:
                            unit = getattr(_host_copy_units, "unit", None)
                            if unit != 0:
                                off = _prepin_copy_offset(
                                    off, n_bytes, n_bytes if unit is None else unit
                                )
                        ptr = _prepin_base.data_ptr() + off
                        array = (ctypes.c_uint8 * n_bytes).from_address(ptr)
                        buffer = torch.frombuffer(array, dtype=dtype).reshape(dims)
                        allocator.dtype = dtype
                        allocator.dims = dims
                        _prepin_slices[ptr] = array
                        _prepin_cursor = off + n_bytes
                        logger.info(
                            "hicache prepin: slice bytes=%d offset=%d left=%d",
                            n_bytes, off, _prepin_size - _prepin_cursor,
                        )
                        return buffer
                    no_room = (n_bytes, left)
    if pin_memory and _prepin_base is not None:
        n_bytes = math.prod(dims) * dtype.itemsize
        if n_bytes > 0:
            # Import lazily: base imports common while defining its pool classes.
            from sglang.srt.mem_cache.pool_host.base import host_free_budget_bytes

            free = host_free_budget_bytes()
            if n_bytes > free:
                raise ValueError(
                    "Not enough host memory available. Requesting "
                    f"{n_bytes / 1e9:.2f} GB but only have {free / 1e9:.2f} GB free "
                    "(the HiCache prepin arena could not hold this buffer). "
                    "Please reduce the size of the hierarchical cache or set "
                    "SGLANG_HICACHE_PREPIN_BYTES=0."
                )
    if no_room is not None:
        logger.warning(
            "hicache prepin: no room for bytes=%d (left=%d); "
            "using the normal path",
            *no_room,
        )
    buffer = allocator.allocate(dims, dtype=dtype, device=device)
    if pin_memory:
        _cuda_host_register(buffer, registration_granularity_bytes)
    return buffer


def alloc_with_pin_memory(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate tensor using PyTorch's built-in pin_memory flag.
    """
    buffer = torch.empty(dims, dtype=dtype, device=device, pin_memory=pin_memory)
    return buffer


def alloc_with_pin_memory_npu(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate an NPU host tensor using the configured host-memory backend.
    """
    from sglang.srt.mem_cache.pool_host.npu_host_memory import get_host_memory_backend

    backend = get_host_memory_backend()
    if backend is not None:
        return backend.alloc(dims, dtype, device, pin_memory, allocator)
    return alloc_with_pin_memory(dims, dtype, device, pin_memory, allocator)


def alloc_with_pin_memory_xpu(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """`alloc_with_pin_memory`, failing on a null pinned buffer.

    torch-xpu returns `data_ptr() == 0` from a failed pinned allocation instead of
    raising; an empty tensor has a null pointer on every backend and is fine.
    """
    buffer = alloc_with_pin_memory(
        dims=dims,
        dtype=dtype,
        device=device,
        pin_memory=pin_memory,
        allocator=allocator,
    )
    if pin_memory and buffer.numel() > 0 and buffer.data_ptr() == 0:
        n_bytes = buffer.numel() * buffer.element_size()
        raise RuntimeError(
            f"Pinned host memory allocation of {n_bytes / (1024**3):.1f} GiB "
            f"({n_bytes} bytes) returned a null pointer"
        )
    return buffer


def alloc_padded_pages(
    alloc_func,
    page_dims: tuple,
    page_num: int,
    page_stride_bytes: int,
    dtype: torch.dtype,
    **kwargs,
) -> torch.Tensor:
    """Allocate a ``(page_num, *page_dims)`` view whose pages start
    ``page_stride_bytes`` apart in one allocation (see get_storage_page_align)."""
    assert page_stride_bytes % dtype.itemsize == 0
    raw = alloc_func(
        (page_num, page_stride_bytes // dtype.itemsize),
        dtype=dtype,
        registration_granularity_bytes=page_stride_bytes,
        **kwargs,
    )
    pages = raw[:, : math.prod(page_dims)].unflatten(1, page_dims)
    # destroy() unregisters the view it holds, so it needs the allocation's ranges.
    registered_ranges = getattr(raw, _CUDA_HOST_REGISTERED_RANGES_ATTR, None)
    if registered_ranges is not None:
        setattr(pages, _CUDA_HOST_REGISTERED_RANGES_ATTR, registered_ranges)
    return pages


@lru_cache(maxsize=1)
def _resolve_device_accessible_ptr_fn():
    try:
        from sgl_kernel.kvcacheio import get_device_accessible_ptr
    except ImportError:
        get_device_accessible_ptr = None
    else:
        if not hasattr(torch.ops.sgl_kernel, "get_device_accessible_ptr"):
            get_device_accessible_ptr = None

    if get_device_accessible_ptr is None:
        # CUDA's UVA makes host and device addresses equal; on HIP they differ.
        if _is_hip:
            raise ImportError(
                "sgl_kernel.kvcacheio.get_device_accessible_ptr is missing from the "
                "installed sglang-kernel. It is required on ROCm, where registered "
                "host memory carries a distinct device address. Rebuild sglang-kernel "
                "from python/sglang/kernels/aot (setup_rocm.py)."
            )
        logger.warning(
            "sgl_kernel.kvcacheio.get_device_accessible_ptr is missing from the "
            "installed sglang-kernel; using raw host addresses for kernel pointer "
            "tables. Build sglang-kernel from python/sglang/kernels/aot to enable it."
        )
    return get_device_accessible_ptr


def make_kernel_ptr_table(
    tensors: list[torch.Tensor],
    target_device: torch.device | str,
    *,
    host_memory_registered: bool,
) -> torch.Tensor:
    device = torch.device(target_device)
    get_device_accessible_ptr = (
        _resolve_device_accessible_ptr_fn()
        if host_memory_registered and device.type == "cuda"
        else None
    )
    if get_device_accessible_ptr is not None:
        if device.index is None:
            device_index = torch.cuda.current_device()
        else:
            device_index = device.index
        pointers = [
            get_device_accessible_ptr(tensor, device_index) for tensor in tensors
        ]
    else:
        pointers = [tensor.data_ptr() for tensor in tensors]
    return torch.tensor(
        pointers,
        dtype=torch.uint64,
        device=device,
    )


ALLOC_MEMORY_FUNCS = defaultdict(
    lambda: alloc_with_host_register,
    {
        "npu": alloc_with_pin_memory_npu,
        "musa": alloc_with_pin_memory,
        "xpu": alloc_with_pin_memory_xpu,
    },
)


def device_uses_allocator(device: Union[str, torch.device]) -> bool:
    """Whether allocations for ``device`` go through the HostTensorAllocator.

    npu/musa allocate with torch.empty(pin_memory=True) and never see it.
    """
    # ALLOC_MEMORY_FUNCS is keyed by device *type* string ("npu"/"musa"/...);
    # an indexed "npu:0" string or a torch.device must collapse to the type
    # first, or the defaultdict silently reports the host-register default.
    if isinstance(device, torch.device):
        key = device.type
    else:
        key = str(device).partition(":")[0]
    return ALLOC_MEMORY_FUNCS[key] is alloc_with_host_register
