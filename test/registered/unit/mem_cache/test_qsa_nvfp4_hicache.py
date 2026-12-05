"""HiCache for QSA NVFP4 KV (cf. rc2 a22a95b12b, 071b8d4460).

Packed E2M1 rows live in ``QSANVFP4KVPoolHost``; token-linear E4M3 block
scales ride a ``QSANVFP4ScalePoolHost`` sidecar on the same host slots. Every
other host path refuses NVFP4 device pools.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQSANVFP4HiCacheFailClosed(CustomTestCase):
    def _nvfp4_pool(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            QSANVFP4KVCacheMethod,
        )

        return SimpleNamespace(
            quant_method=QSANVFP4KVCacheMethod(num_layers=1, device="cpu")
        )

    def _build(self, **kwargs):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            build_kv_host_pool,
        )

        return build_kv_host_pool(
            page_size=16, server_args=None, use_mla=False, **kwargs
        )

    def test_rejects_nvfp4_target_pool(self):
        with self.assertRaisesRegex(ValueError, "QSA NVFP4"):
            self._build(kv_pool=self._nvfp4_pool())

    def test_rejects_nvfp4_draft_pool_behind_wrapper(self):
        plain = SimpleNamespace(quant_method=None)
        draft = SimpleNamespace(full_kv_pool=self._nvfp4_pool())
        with self.assertRaisesRegex(ValueError, "QSA NVFP4"):
            self._build(kv_pool=plain, mtp_draft_device_pools=(draft,))


def _nvfp4_device_pool(layer_num=2, size=64, head_num=2, head_dim=32):
    from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
        QSANVFP4KVCacheMethod,
    )
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    return MHATokenToKVPool(
        size=size,
        page_size=16,
        dtype=torch.bfloat16,
        head_num=head_num,
        head_dim=head_dim,
        layer_num=layer_num,
        device="cpu",
        enable_memory_saver=False,
        quant_method=QSANVFP4KVCacheMethod(num_layers=layer_num, device="cpu"),
    )


def _fill(pool, seed):
    gen = torch.Generator().manual_seed(seed)
    for buffers in (pool.k_buffer, pool.v_buffer):
        for buffer in buffers:
            buffer.copy_(torch.randint(0, 256, buffer.shape, generator=gen))


class TestQSANVFP4HostPools(CustomTestCase):
    def _hosts(self, layout, drafts=()):
        from sglang.srt.mem_cache.pool_host.qsa import (
            QSANVFP4KVPoolHost,
            QSANVFP4ScalePoolHost,
        )

        device = _nvfp4_device_pool()
        drafts = tuple(_nvfp4_device_pool(layer_num=1) for _ in range(drafts))
        kv_host = QSANVFP4KVPoolHost(
            device,
            2.0,
            0,
            16,
            layout,
            pin_memory=False,
            mtp_draft_device_pools=drafts,
        )
        scale_host = QSANVFP4ScalePoolHost(
            device, kv_host, mtp_draft_device_pools=drafts
        )
        return device, kv_host, scale_host

    def test_packed_row_and_scale_geometry(self):
        device, kv_host, scale_host = self._hosts("layer_first", drafts=1)
        self.assertEqual(kv_host.head_dim, 16)  # head_dim // 2 packed bytes
        self.assertEqual(kv_host.dtype, torch.uint8)
        self.assertEqual(kv_host.layer_num, 3)
        self.assertEqual(kv_host.size_per_token, 2 * 3 * 2 * 16)
        self.assertEqual(kv_host.element_dim, 2 * 16)
        self.assertEqual(kv_host.storage_format_tag, "qsa-nvfp4-e4m3b16-v1")
        self.assertEqual(scale_host.head_dim, 2)  # head_dim // 16 scales
        self.assertEqual(scale_host.layer_num, kv_host.layer_num)
        self.assertGreaterEqual(scale_host.size, kv_host.size)
        self.assertIs(scale_host.device_pool.k_buffer[0], device.k_scale_buffer[0])
        self.assertIs(
            scale_host.mtp_draft_device_pools[0].v_buffer[0],
            scale_host.mtp_draft_device_pools[0]._pool.v_scale_buffer[0],
        )

    def test_flat_pages_roundtrip_bytes(self):
        # The L3 (file) path moves pages through these two calls.
        for layout in ("layer_first", "page_first", "page_first_direct"):
            with self.subTest(layout=layout):
                _, src_kv, src_scale = self._hosts(layout, drafts=1)
                _, dst_kv, dst_scale = self._hosts(layout, drafts=1)
                for host, seed in ((src_kv, 1), (src_scale, 2)):
                    gen = torch.Generator().manual_seed(seed)
                    host.kv_buffer.copy_(
                        torch.randint(0, 256, host.kv_buffer.shape, generator=gen)
                    )
                for src, dst in ((src_kv, dst_kv), (src_scale, dst_scale)):
                    page = src.get_data_page(16, flat=True).clone()
                    self.assertEqual(
                        page.numel(), dst.get_dummy_flat_data_page().numel()
                    )
                    dst.set_from_flat_data_page(16, page)
                    self.assertTrue(torch.equal(dst.get_data_page(16, flat=True), page))

    def test_mixed_draft_geometry_refused(self):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.pool_host.qsa import QSANVFP4KVPoolHost

        plain = MHATokenToKVPool(
            size=64,
            page_size=16,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=32,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        for draft in (plain, _nvfp4_device_pool(layer_num=1, head_num=1)):
            with self.subTest(draft=type(draft).__name__):
                with self.assertRaisesRegex(ValueError, "QSA NVFP4|geometry"):
                    QSANVFP4KVPoolHost(
                        _nvfp4_device_pool(),
                        2.0,
                        0,
                        16,
                        "layer_first",
                        pin_memory=False,
                        mtp_draft_device_pools=(draft,),
                    )

    def test_storage_backend_without_sidecar_pages_refused(self):
        from sglang.srt.mem_cache.hicache_storage import PoolName
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )

        fake = SimpleNamespace(
            mem_pool_host=SimpleNamespace(entry_map={PoolName.KV_SCALE: None})
        )
        for backend in ("nixl", "mooncake", "hf3fs"):
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(ValueError, "block-scale sidecars"):
                    HybridCacheController.attach_storage_backend(fake, backend)


class TestQSANVFP4HiCacheDraftPlan(CustomTestCase):
    """Packed MTP needs NVFP4 drafts; other drafts get an exact sidecar or fail."""

    def _decide(self, target, drafts):
        from sglang.srt.speculative.base_spec_worker import (
            _needs_hicache_draft_sidecar,
        )

        return _needs_hicache_draft_sidecar(target, tuple(drafts))

    def _nvfp4(self):
        return SimpleNamespace(full_kv_pool=_nvfp4_device_pool(layer_num=1))

    def test_nvfp4_drafts_stay_packed(self):
        self.assertFalse(self._decide(self._nvfp4(), [self._nvfp4()]))
        plain = SimpleNamespace(quant_method=None)
        self.assertFalse(self._decide(plain, [plain]))

    def test_plain_draft_of_nvfp4_target_uses_sidecar(self):
        draft = SimpleNamespace(quant_method=None)
        self.assertTrue(self._decide(self._nvfp4(), [draft]))

    def test_inexact_draft_layouts_fail_closed(self):
        plain = SimpleNamespace(quant_method=None)
        with self.assertRaisesRegex(NotImplementedError, "mixed pools"):
            self._decide(self._nvfp4(), [plain, self._nvfp4()])
        qsa_draft = SimpleNamespace(quant_method=None, qsa_compressed_k_buffer_pool=[])
        with self.assertRaisesRegex(NotImplementedError, "compressed index keys"):
            self._decide(self._nvfp4(), [qsa_draft])


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA HiCache kernels")
class TestQSANVFP4HiCacheRoundtripGPU(CustomTestCase):
    """Device -> host -> device restores packed rows and scales byte-exactly."""

    def test_roundtrip(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            QSANVFP4KVCacheMethod,
        )
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.pool_host.qsa import (
            QSANVFP4KVPoolHost,
            QSANVFP4ScalePoolHost,
        )

        def pool(layers):
            return MHATokenToKVPool(
                size=128,
                page_size=16,
                dtype=torch.bfloat16,
                head_num=2,
                head_dim=128,
                layer_num=layers,
                device="cuda",
                enable_memory_saver=False,
                quant_method=QSANVFP4KVCacheMethod(num_layers=layers, device="cuda"),
            )

        cases = (
            ("layer_first", "kernel"),
            ("page_first", "kernel"),
            ("layer_first", "direct"),
            ("page_first_direct", "direct"),
        )
        for layout, io_backend in cases:
            with self.subTest(layout=layout, io_backend=io_backend):
                target, draft = pool(2), pool(1)
                for device_pool, seed in ((target, 3), (draft, 4)):
                    gen = torch.Generator().manual_seed(seed)
                    for buffers in (
                        device_pool.k_buffer,
                        device_pool.v_buffer,
                        device_pool.k_scale_buffer,
                        device_pool.v_scale_buffer,
                    ):
                        for buffer in buffers:
                            buffer.copy_(
                                torch.randint(0, 256, buffer.shape, generator=gen)
                            )
                kv_host = QSANVFP4KVPoolHost(
                    target, 2.0, 0, 16, layout, mtp_draft_device_pools=(draft,)
                )
                scale_host = QSANVFP4ScalePoolHost(
                    target, kv_host, mtp_draft_device_pools=(draft,)
                )
                src = torch.arange(16, 48, device="cuda")
                dst = torch.arange(64, 96, device="cuda")
                host = kv_host.alloc(32).cuda()
                expected = {
                    name: [b[src].clone() for b in getattr(p, name)]
                    for p in (target,)
                    for name in (
                        "k_buffer",
                        "v_buffer",
                        "k_scale_buffer",
                        "v_scale_buffer",
                    )
                }
                kv_host.backup_from_device_all_layer(target, host, src, io_backend)
                scale_host.backup_from_device_all_layer(
                    scale_host.device_pool, host, src, io_backend
                )
                for layer in range(2):
                    kv_host.load_to_device_per_layer(
                        target, host, dst, layer, io_backend
                    )
                    scale_host.load_to_device_per_layer(
                        scale_host.device_pool, host, dst, layer, io_backend
                    )
                kv_host.load_to_device_per_layer(
                    draft, host, dst, 2, io_backend, is_draft=True
                )
                torch.cuda.synchronize()
                for name, rows in expected.items():
                    for layer, row in enumerate(rows):
                        self.assertTrue(
                            torch.equal(getattr(target, name)[layer][dst], row), name
                        )


if __name__ == "__main__":
    unittest.main()
