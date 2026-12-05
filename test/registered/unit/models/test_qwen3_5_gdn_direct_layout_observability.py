"""CPU guard and accounting tests for Qwen3.5 GDN direct layout."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from sglang.srt.models import qwen3_5
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet


class TestGdnDirectLayoutObservability(unittest.TestCase):
    def setUp(self):
        self.stats = {
            "static_ok": 0,
            "static_reject": 0,
            "static_reasons": {},
            "shape_ok": 0,
            "shape_reject": 0,
            "nvfp4_hits": 0,
            "fp8_hits": 0,
            "write_reject": 0,
            "fallback": {},
            "forward_modes": {},
            "rows": {},
            "eager": 0,
            "capture": 0,
            "capture_traces": 0,
        }
        self.patches = (
            patch.object(qwen3_5, "_GDN_PROJ_DIRECT_LAYOUT_CHECK", True),
            patch.object(qwen3_5, "_GDN_PROJ_DIRECT_LAYOUT_TRACE_ONCE", True),
            patch.object(qwen3_5, "_GDN_DIRECT_LAYOUT_STATS", self.stats),
            patch.object(qwen3_5, "_GDN_DIRECT_LAYOUT_TRACE_KEYS", set()),
            patch.object(qwen3_5, "_GDN_FRONT_OVERLAP", False),
            patch.object(qwen3_5, "_is_cuda", False),
            patch.object(qwen3_5, "_GDN_DIRECT_LAYOUT_STATS_NEXT", 1024),
        )
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    @staticmethod
    def _module(*, static=True, split_result=True, nvfp4=False):
        split = MagicMock(return_value=split_result)
        nvfp4_split = MagicMock(return_value=nvfp4) if nvfp4 is not None else None
        weight = torch.empty(4, 8, dtype=torch.bfloat16)
        module = SimpleNamespace(
            hidden_size=8,
            key_dim=1,
            value_dim=1,
            num_v_heads=1,
            head_v_dim=1,
            in_proj_ba=SimpleNamespace(weight=weight),
            in_proj_qkvz=SimpleNamespace(
                weight=weight,
                quant_method=SimpleNamespace(apply_into_split=split),
            ),
            _direct_layout_ok_cached=static,
            _direct_layout_ok=MagicMock(return_value=static),
            _direct_layout_split=split,
            _nvfp4_split=nvfp4_split,
            _direct_use_alt=MagicMock(return_value=False),
        )
        return module, split, nvfp4_split

    def _call(self, module, hidden, *, batch=None, ab_out=None):
        batch = batch or SimpleNamespace(forward_mode=SimpleNamespace(name="decode"))
        return Qwen3_5GatedDeltaNet._forward_input_proj_direct(
            module, hidden, ab_out, batch
        )

    def test_shape_guard_matrix(self):
        cases = (
            (torch.empty(3, dtype=torch.bfloat16), "shape_rank"),
            (torch.empty(1, 4), "shape_dtype"),
            (torch.empty(0, 4, dtype=torch.bfloat16), "shape_empty_rows"),
        )
        for hidden, reason in cases:
            with self.subTest(reason=reason):
                module, _, _ = self._module()
                self.assertIsNone(self._call(module, hidden))
                self.assertIn(reason, self.stats["fallback"])
        self.assertEqual(self.stats["shape_reject"], len(cases))

    def test_wide_rows_reach_nvfp4_direct_writer(self):
        module, split, nvfp4_split = self._module(nvfp4=True)
        hidden = torch.empty(35, 4, dtype=torch.bfloat16)
        with patch(
            "sglang.srt.layers.quantization.w8a16_gemv.bf16_gemv_chunked"
        ) as run_ba:
            result = self._call(module, hidden)
        self.assertIsNotNone(result)
        run_ba.assert_called_once()
        self.assertIs(run_ba.call_args.args[0], hidden)
        self.assertEqual(run_ba.call_args.kwargs["out"].shape, (35, 1))
        self.assertEqual(run_ba.call_args.kwargs["out2"].shape, (35, 1))
        self.assertEqual(run_ba.call_args.kwargs["split_n"], 1)
        nvfp4_split.assert_called_once()
        split.assert_not_called()
        self.assertEqual(self.stats["shape_reject"], 0)

    def test_static_reject_is_counted(self):
        module, _, _ = self._module(static=False)
        self.assertIsNone(self._call(module, torch.empty(1, 4, dtype=torch.bfloat16)))
        self.assertEqual(self.stats["fallback"]["static_guard"], 1)

    def test_static_gate_caches_bound_split_writer(self):
        module, split, _ = self._module()
        module._direct_layout_ok_cached = None
        with (
            patch.object(qwen3_5, "_is_cuda", True),
            patch.object(qwen3_5, "_is_npu", False),
            patch.object(qwen3_5, "_is_cpu", False),
            patch.object(qwen3_5, "_use_aiter", False),
            patch.object(qwen3_5, "_GDN_BA_TRITON_GEMV", True),
            patch.object(
                qwen3_5, "_GDN_FUSED_QKVZBA_RATIOS", (1,)
            ),
        ):
            module.num_k_heads = 1
            module.attn_tp_size = 1
            module._fused_in_proj_weight = None
            module._fused_input_proj_cpu_enabled = SimpleNamespace(value=False)
            module.in_proj_qkvz.weight = torch.empty(4, 8)
            module.in_proj_ba.weight = torch.empty(2, 8, dtype=torch.bfloat16)
            module.in_proj_qkvz.bias = None
            module.in_proj_ba.bias = None
            self.assertTrue(Qwen3_5GatedDeltaNet._direct_layout_ok(module))
        self.assertIs(module._direct_layout_split, split)
        self.assertEqual(self.stats["static_ok"], 1)

    def test_static_reject_records_named_reasons_once_per_layer(self):
        module, split, _ = self._module()
        module._direct_layout_ok_cached = None
        module.layer_id = 7
        module.num_k_heads = 1
        module.attn_tp_size = 2
        module._fused_in_proj_weight = None
        module._fused_input_proj_cpu_enabled = SimpleNamespace(value=False)
        module.in_proj_qkvz.weight = torch.empty(4, 8)
        module.in_proj_ba.weight = torch.empty(2, 8, dtype=torch.bfloat16)
        module.in_proj_qkvz.bias = None
        module.in_proj_ba.bias = None
        with (
            patch.object(qwen3_5, "_is_cuda", True),
            patch.object(qwen3_5, "_is_npu", False),
            patch.object(qwen3_5, "_is_cpu", False),
            patch.object(qwen3_5, "_use_aiter", False),
            patch.object(qwen3_5, "_GDN_BA_TRITON_GEMV", False),
            patch.object(qwen3_5, "_GDN_FUSED_QKVZBA_RATIOS", (1,)),
            self.assertLogs(qwen3_5.logger, level="INFO") as logs,
        ):
            self.assertFalse(Qwen3_5GatedDeltaNet._direct_layout_ok(module))
            self.assertFalse(Qwen3_5GatedDeltaNet._direct_layout_ok(module))
        self.assertEqual(
            self.stats["static_reasons"],
            {"attention_tp_one": 1, "ba_triton_gemv": 1},
        )
        self.assertEqual(self.stats["static_reject"], 1)
        self.assertIn("layer=7", logs.output[0])
        self.assertIn("attention_tp_one,ba_triton_gemv", logs.output[0])
        self.assertIn("actual_shape=(4, 8)", logs.output[0])
        self.assertIn("hidden_size=8", logs.output[0])
        self.assertIn("key_dim=1", logs.output[0])
        self.assertIn("value_dim=1", logs.output[0])
        self.assertIn("num_k_heads=1", logs.output[0])
        self.assertIn("num_v_heads=1", logs.output[0])
        self.assertIn("quant_method_class=SimpleNamespace", logs.output[0])
        self.assertIn("weight_stride=(8, 1)", logs.output[0])
        split.assert_not_called()

    def test_static_gate_accepts_qwen4_fp8_transposed_layout(self):
        module, split, _ = self._module()
        module._direct_layout_ok_cached = None
        module.hidden_size = 2560
        module.key_dim = 2048
        module.value_dim = 6144
        module.num_k_heads = 16
        module.num_v_heads = 48
        module.attn_tp_size = 1
        module._fused_in_proj_weight = None
        module._fused_input_proj_cpu_enabled = SimpleNamespace(value=False)
        module.in_proj_qkvz.weight = torch.empty(16384, 2560)
        module.in_proj_ba.weight = torch.empty(96, 2560, dtype=torch.bfloat16)
        module.in_proj_qkvz.bias = None
        module.in_proj_ba.bias = None
        with (
            patch.object(qwen3_5, "_is_cuda", True),
            patch.object(qwen3_5, "_is_npu", False),
            patch.object(qwen3_5, "_is_cpu", False),
            patch.object(qwen3_5, "_use_aiter", False),
            patch.object(qwen3_5, "_GDN_BA_TRITON_GEMV", True),
            patch.object(qwen3_5, "_GDN_FUSED_QKVZBA_RATIOS", (3,)),
        ):
            self.assertTrue(Qwen3_5GatedDeltaNet._direct_layout_ok(module))
        self.assertIs(module._direct_layout_split, split)

    def test_static_gate_rejects_wrong_qkvz_logical_input_width(self):
        module, _, _ = self._module()
        module._direct_layout_ok_cached = None
        module.num_k_heads = 1
        module.attn_tp_size = 1
        module._fused_in_proj_weight = None
        module._fused_input_proj_cpu_enabled = SimpleNamespace(value=False)
        module.in_proj_qkvz.weight = torch.empty(4, 7)
        module.in_proj_ba.weight = torch.empty(2, 8, dtype=torch.bfloat16)
        module.in_proj_qkvz.bias = None
        module.in_proj_ba.bias = None
        with (
            patch.object(qwen3_5, "_is_cuda", True),
            patch.object(qwen3_5, "_is_npu", False),
            patch.object(qwen3_5, "_is_cpu", False),
            patch.object(qwen3_5, "_use_aiter", False),
            patch.object(qwen3_5, "_GDN_BA_TRITON_GEMV", True),
            patch.object(qwen3_5, "_GDN_FUSED_QKVZBA_RATIOS", (1,)),
        ):
            self.assertFalse(Qwen3_5GatedDeltaNet._direct_layout_ok(module))
        self.assertEqual(self.stats["static_reasons"], {"qkvz_input_width": 1})

    def test_static_gate_rejects_wrong_qkvz_logical_output_width(self):
        module, _, _ = self._module()
        module._direct_layout_ok_cached = None
        module.num_k_heads = 1
        module.attn_tp_size = 1
        module._fused_in_proj_weight = None
        module._fused_input_proj_cpu_enabled = SimpleNamespace(value=False)
        module.in_proj_qkvz.weight = torch.empty(5, 8)
        module.in_proj_ba.weight = torch.empty(2, 8, dtype=torch.bfloat16)
        module.in_proj_qkvz.bias = None
        module.in_proj_ba.bias = None
        with (
            patch.object(qwen3_5, "_is_cuda", True),
            patch.object(qwen3_5, "_is_npu", False),
            patch.object(qwen3_5, "_is_cpu", False),
            patch.object(qwen3_5, "_use_aiter", False),
            patch.object(qwen3_5, "_GDN_BA_TRITON_GEMV", True),
            patch.object(qwen3_5, "_GDN_FUSED_QKVZBA_RATIOS", (1,)),
        ):
            self.assertFalse(Qwen3_5GatedDeltaNet._direct_layout_ok(module))
        self.assertEqual(self.stats["static_reasons"], {"qkvz_output_width": 1})

    def test_static_gate_avoids_diagnostic_checks_when_cached(self):
        module, _, _ = self._module(static=False)
        with patch.object(qwen3_5, "logger"):
            self.assertFalse(Qwen3_5GatedDeltaNet._direct_layout_ok(module))
        self.assertEqual(self.stats["static_reasons"], {})

    def test_static_guard_check_off_avoids_diagnostic_metadata_access(self):
        module, _, _ = self._module()
        module._direct_layout_ok_cached = None
        module.num_k_heads = 1
        module.attn_tp_size = 1
        module._fused_in_proj_weight = None
        module._fused_input_proj_cpu_enabled = SimpleNamespace(value=False)
        module.in_proj_qkvz.weight = torch.empty(4, 7)
        module.in_proj_ba.weight = torch.empty(2, 8, dtype=torch.bfloat16)
        module.in_proj_qkvz.bias = None
        module.in_proj_ba.bias = None
        with (
            patch.object(qwen3_5, "_GDN_PROJ_DIRECT_LAYOUT_CHECK", False),
            patch.object(qwen3_5, "_is_cuda", True),
            patch.object(qwen3_5, "_is_npu", False),
            patch.object(qwen3_5, "_is_cpu", False),
            patch.object(qwen3_5, "_use_aiter", False),
            patch.object(qwen3_5, "_GDN_BA_TRITON_GEMV", True),
            patch.object(qwen3_5, "_GDN_FUSED_QKVZBA_RATIOS", (1,)),
            patch.object(qwen3_5, "logger") as logger,
        ):
            self.assertFalse(Qwen3_5GatedDeltaNet._direct_layout_ok(module))
        logger.info.assert_not_called()

    def test_fp8_success_uses_cached_split_writer(self):
        module, split, _ = self._module(nvfp4=None)
        with patch("sglang.srt.layers.quantization.w8a16_gemv.bf16_gemv_chunked"):
            result = self._call(module, torch.empty(2, 4, dtype=torch.bfloat16))
        self.assertIsNotNone(result)
        split.assert_called_once()
        module.in_proj_qkvz.quant_method.apply_into_split = MagicMock(
            side_effect=AssertionError("must use cached bound writer")
        )
        self.assertEqual(self.stats["fp8_hits"], 1)

    def test_nvfp4_success_precedes_fp8(self):
        module, split, nvfp4_split = self._module(nvfp4=True)
        with patch("sglang.srt.layers.quantization.w8a16_gemv.bf16_gemv_chunked"):
            result = self._call(module, torch.empty(2, 4, dtype=torch.bfloat16))
        self.assertIsNotNone(result)
        nvfp4_split.assert_called_once()
        split.assert_not_called()
        self.assertEqual(self.stats["nvfp4_hits"], 1)

    def test_writer_reject_falls_back_and_records_reason(self):
        module, _, _ = self._module(split_result=False, nvfp4=None)
        with patch("sglang.srt.layers.quantization.w8a16_gemv.bf16_gemv_chunked"):
            self.assertIsNone(
                self._call(module, torch.empty(2, 4, dtype=torch.bfloat16))
            )
        self.assertEqual(self.stats["write_reject"], 1)
        self.assertEqual(self.stats["fallback"]["split_apply_rejected"], 1)

    def test_trace_keys_are_logged_once_and_capture_has_no_hit_count(self):
        module, _, _ = self._module(nvfp4=None)
        with (
            patch.object(qwen3_5, "_is_cuda", True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            patch("sglang.srt.layers.quantization.w8a16_gemv.bf16_gemv_chunked"),
        ):
            self._call(module, torch.empty(1, 4, dtype=torch.bfloat16))
            self._call(module, torch.empty(1, 4, dtype=torch.bfloat16))
        self.assertEqual(self.stats["capture"], 2)
        self.assertEqual(self.stats["eager"], 0)
        self.assertEqual(self.stats["fp8_hits"], 0)
        self.assertEqual(self.stats["capture_traces"], 1)

    def test_stats_snapshot_copies_nested_maps(self):
        self.stats["rows"][1] = 3
        snapshot = qwen3_5.log_gdn_proj_direct_layout_stats("test")
        snapshot["rows"][1] = 9
        self.assertEqual(self.stats["rows"][1], 3)


if __name__ == "__main__":
    unittest.main()
