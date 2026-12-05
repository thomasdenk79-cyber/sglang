import logging
import os
import subprocess
import sys
import unittest
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as m

KERNEL = "sglang.kernels.ops.gemm.sm120_nvfp4_moe"


def _probe(env):
    code = (
        "import sys; from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as m; "
        f"print(m._DONOR_SM120_SWIGLU, m._DONOR_SM120_TRACE, {KERNEL!r} in sys.modules)"
    )
    full = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_DONOR_SM120_")}
    full.update(env, CUDA_VISIBLE_DEVICES="")
    out = subprocess.run([sys.executable, "-c", code], env=full, capture_output=True, text=True, check=True)
    return out.stdout.split()[-3:]


class DonorSm120GateTest(unittest.TestCase):
    def test_switch_off_keeps_original_path(self):
        self.assertEqual(_probe({}), ["False", "False", "False"])

    def test_switch_on_parses_without_eager_import(self):
        env = {"SGLANG_DONOR_SM120_SWIGLU": "1", "SGLANG_DONOR_SM120_TRACE": "1"}
        self.assertEqual(_probe(env), ["True", "True", "False"])

    def test_unavailable_kernel_falls_back_and_warns_once(self):
        with mock.patch.object(m, "_DONOR_SM120_SWIGLU", True), mock.patch.dict(
            sys.modules, {KERNEL: None}
        ):
            with self.assertLogs(m.logger, logging.WARNING) as logs:
                self.assertIsNone(m._try_donor_sm120(output_dtype=torch.bfloat16))
            self.assertFalse(m._DONOR_SM120_SWIGLU)
        self.assertEqual(len(logs.records), 1)

    def test_unsupported_shape_returns_none_without_jit(self):
        from sglang.kernels.ops.gemm import sm120_nvfp4_moe as k

        with mock.patch.object(k, "nvfp4_moe_swiglu") as run:
            x = torch.zeros(4, 100, dtype=torch.bfloat16)
            self.assertIsNone(
                k.try_nvfp4_moe_swiglu(
                    x, torch.zeros(1), torch.zeros(1), [None] * 6, None, None,
                    output_dtype=torch.bfloat16,
                )
            )
            run.assert_not_called()

    def test_dispatch_chunks_rows_and_preserves_output(self):
        from sglang.kernels.ops.gemm import sm120_nvfp4_moe as k

        for num_tokens, expected in ((513, [512, 1]), (1025, [512, 512, 1])):
            with self.subTest(num_tokens=num_tokens):
                x = torch.arange(num_tokens * 256, dtype=torch.float32).reshape(num_tokens, 256)
                x = x.to(torch.bfloat16)
                w13 = torch.zeros((32, 256, 128), dtype=torch.uint8).view(torch.long)
                w2 = torch.zeros((32, 256, 64), dtype=torch.uint8).view(torch.long)
                ids = torch.arange(num_tokens * 2, dtype=torch.int64).reshape(num_tokens, 2)
                routing = torch.ones_like(ids, dtype=torch.float32)
                out = torch.empty_like(x)
                scales = [torch.ones(1), torch.zeros(1), torch.ones(1)] * 2
                before_launch = mock.Mock()
                calls = []

                def launch(*args):
                    chunk_x, chunk_ids, chunk_routing, chunk_out = args[0], args[9], args[10], args[11]
                    self.assertIs(chunk_x.untyped_storage(), x.untyped_storage())
                    self.assertIs(chunk_out.untyped_storage(), out.untyped_storage())
                    calls.append(
                        (
                            chunk_x.shape[0],
                            chunk_x.data_ptr() - x.data_ptr(),
                            chunk_ids.data_ptr() - ids.data_ptr(),
                            chunk_routing.data_ptr() - routing.data_ptr(),
                            chunk_out.data_ptr() - out.data_ptr(),
                        )
                    )
                    chunk_out.copy_(chunk_x)
                    return chunk_out

                with mock.patch.object(k, "_nvfp4_moe_swiglu_chunk", side_effect=launch):
                    result = k.try_nvfp4_moe_swiglu(
                        x,
                        w13,
                        w2,
                        scales,
                        ids,
                        routing,
                        output_dtype=torch.bfloat16,
                        out=out,
                        before_launch=before_launch,
                    )

                self.assertIs(result, out)
                self.assertEqual(result.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(result, x))
                self.assertEqual([call[0] for call in calls], expected)
                self.assertEqual(
                    [call[1] for call in calls],
                    [start * x.shape[1] * x.element_size() for start in (0, 512, 1024)][: len(expected)],
                )
                for index, start in enumerate(range(0, num_tokens, k.SWIGLU_MAX_TOKENS)):
                    self.assertEqual(calls[index][2], start * ids.shape[1] * ids.element_size())
                    self.assertEqual(calls[index][3], start * routing.shape[1] * routing.element_size())
                    self.assertEqual(calls[index][4], calls[index][1])
                before_launch.assert_called_once_with()

    def test_runtime_kernel_normalizes_topk_layout(self):
        from sglang.kernels.ops.gemm import sm120_nvfp4_moe as k

        module = mock.Mock()
        with mock.patch.object(k, "_swiglu_module", return_value=module):
            x = torch.zeros((1, 256), dtype=torch.bfloat16)
            weight = torch.zeros((32, 256, 128), dtype=torch.uint8)
            scales = [torch.zeros(1)] * 4
            k.nvfp4_moe_swiglu(
                x,
                weight,
                scales[0],
                weight,
                scales[1],
                scales[2],
                scales[3],
                scales[0],
                scales[1],
                torch.zeros((1, 1), dtype=torch.int64).t(),
                torch.zeros((1, 1), dtype=torch.float64).t(),
            )

        run_args = module.run.call_args.args
        self.assertEqual(run_args[9].dtype, torch.int32)
        self.assertTrue(run_args[9].is_contiguous())
        self.assertEqual(run_args[10].dtype, torch.float32)
        self.assertTrue(run_args[10].is_contiguous())


if __name__ == "__main__":
    unittest.main()
