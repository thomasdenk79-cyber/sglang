"""CPU tests for the optional GDN qkvz NVFP4 copy."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.quantization.gdn_qkvz_nvfp4 import (
    dequantize_projection,
    pack_layers,
    prepare,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGdnQkvzNvfp4(unittest.TestCase):
    @staticmethod
    def _owner(layer_id, *, shape=(8, 64), scale_shape=None):
        n, k = shape
        scale_shape = scale_shape or (n, k // 32)
        scale = torch.full(scale_shape, 127, dtype=torch.uint8)
        method = SimpleNamespace(
            block_quant=True,
            use_mxfp8=True,
            weight_block_size=[1, 32],
        )
        proj = SimpleNamespace(
            weight=torch.ones(shape, dtype=torch.float8_e4m3fn),
            weight_scale_inv=scale,
            quant_method=method,
        )
        return SimpleNamespace(layer_id=layer_id, in_proj_qkvz=proj)

    @staticmethod
    def _packed_size(n, k):
        # uint8 NVFP4 codes + uint8 scales + one fp32 global scale.
        return (
            torch.empty(n, k // 2, dtype=torch.uint8),
            torch.empty(n, k // 16, dtype=torch.uint8),
            torch.empty(1, dtype=torch.float32),
        )

    def test_pack_passes_logical_n_k_mxfp8_weight_to_quantize(self):
        owner = self._owner(0)
        calls = []

        def dequantize(proj):
            calls.append((proj, dequantize_projection(proj)))
            return calls[-1][1]

        quantize = Mock(side_effect=lambda bf, row_chunk: (
            calls.append((tuple(bf.shape), bf.dtype, bf.is_contiguous(), row_chunk))
            or self._packed_size(*bf.shape)
        ))
        packed = pack_layers(
            [owner], dequantize, quantize, shape=(8, 64), count=1, device="cpu"
        )

        self.assertIs(calls[0][0], owner.in_proj_qkvz)
        self.assertEqual(calls[1], ((8, 64), torch.bfloat16, True, 128))
        self.assertEqual(len(packed), 1)
        quantize.assert_called_once()
        self.assertTrue(torch.equal(calls[0][1], torch.ones(8, 64, dtype=torch.bfloat16)))

    def test_pack_rejects_transposed_runtime_weight(self):
        owner = self._owner(0)
        owner.in_proj_qkvz.weight = torch.ones(64, 8, dtype=torch.float8_e4m3fn)

        with self.assertRaisesRegex(ValueError, r"processed FP8 \[8,64\]"):
            pack_layers(
                [owner], dequantize_projection, Mock(), shape=(8, 64), count=1, device="cpu"
            )

    def test_pack_rejects_weight_scale_per_tensor_attribute(self):
        owner = self._owner(0)
        owner.in_proj_qkvz.weight_scale = owner.in_proj_qkvz.weight_scale_inv
        del owner.in_proj_qkvz.weight_scale_inv

        with self.assertRaisesRegex(ValueError, "missing weight_scale_inv"):
            pack_layers(
                [owner], dequantize_projection, Mock(), shape=(8, 64), count=1, device="cpu"
            )

    def test_pack_rejects_trtllm_shuffled_runtime_weight(self):
        owner = self._owner(0)
        owner.in_proj_qkvz.weight_scale_inv_shuffled = owner.in_proj_qkvz.weight_scale_inv

        with self.assertRaisesRegex(ValueError, "shuffled weight"):
            pack_layers(
                [owner], dequantize_projection, Mock(), shape=(8, 64), count=1, device="cpu"
            )

    def test_live_mxfp8_scale_shape_is_n_by_k_div_32(self):
        owner = self._owner(0)
        owner.in_proj_qkvz.weight_scale_inv = torch.empty(16384, 80, dtype=torch.uint8)
        method = owner.in_proj_qkvz.quant_method

        from sglang.srt.layers.quantization.gdn_qkvz_nvfp4 import _projection_mxfp8_scale

        self.assertIs(
            _projection_mxfp8_scale(owner.in_proj_qkvz, 16384, 2560),
            owner.in_proj_qkvz.weight_scale_inv,
        )
        self.assertTrue(method.block_quant)
        self.assertTrue(method.use_mxfp8)

    def test_pack_rejects_noncanonical_mxfp8_scale_shape(self):
        owner = self._owner(0, scale_shape=(4, 4))

        with self.assertRaisesRegex(ValueError, r"MXFP8 weight_scale_inv \[8,2\] uint8"):
            pack_layers(
                [owner], dequantize_projection, Mock(), shape=(8, 64), count=1, device="cpu"
            )

    def test_prepare_uses_projection_aware_dequantizer_and_installs_split(self):
        owner = self._owner(0)
        owner._nvfp4_split = None
        model = SimpleNamespace(
            named_modules=Mock(return_value=[("model.layers.0.linear_attn", owner)])
        )
        runner = SimpleNamespace(
            is_draft_worker=False,
            device="cuda",
            startup_weight_load=None,
            model=model,
        )
        packed = [(torch.empty(1), torch.empty(1), torch.empty(1))]
        gemv = Mock()

        with (
            patch(
                "sglang.srt.layers.quantization.gdn_qkvz_nvfp4.pack_layers",
                return_value=packed,
            ) as pack,
            patch(
                "sglang.srt.layers.quantization.gdn_qkvz_nvfp4.torch.cuda.empty_cache"
            ),
            patch.dict(
                "sys.modules",
                {
                    "sglang.srt.layers.quantization.w4a16_nvfp4_gemv": SimpleNamespace(
                        NVFP4_GEMV_MAX_M=16,
                        FP4_SCALE_BLOCK=16,
                        quantize_nvfp4=Mock(),
                        w4a16_nvfp4_gemv=gemv,
                    )
                },
            ),
        ):
            prepare(runner, enabled=True, check=False)

        self.assertIs(pack.call_args.args[1], dequantize_projection)
        self.assertIsNotNone(owner._nvfp4_split)
        self.assertTrue(owner._nvfp4_prepared)
        self.assertIs(owner.in_proj_qkvz.weight, packed[0][0])
        self.assertFalse(hasattr(owner.in_proj_qkvz, "weight_scale_inv"))
        self.assertIs(owner.in_proj_qkvz.nvfp4_wq, packed[0][0])
        self.assertTrue(owner._direct_layout_ok_cached)
        self.assertIsNotNone(owner._direct_layout_split)


if __name__ == "__main__":
    unittest.main()
