"""CPU schema and call-contract tests for the SM120 stock-oracle benchmark."""
from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


def _load_benchmark():
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        # The mock/schema test does not execute tensor operations. Minimal import
        # shims keep it runnable in a CPU-only checkout without a torch wheel.
        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")
        functional_mod = types.ModuleType("torch.nn.functional")
        torch_mod.nn = nn_mod
        nn_mod.functional = functional_mod
        sys.modules.update(
            {
                "torch": torch_mod,
                "torch.nn": nn_mod,
                "torch.nn.functional": functional_mod,
            }
        )
    path = Path(__file__).parents[5] / "test/manual/layers/moe/bench_sm120_lowm_moe_v5.py"
    spec = importlib.util.spec_from_file_location("bench_sm120_lowm_moe_v5", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BENCH = _load_benchmark()


def _config(mode):
    return {
        "mode": mode, "route": "uniform-512", "prune_tau": 0.0,
        "v3_variant": 3, "warmup": 10, "rounds": 5, "iterations": 20,
        "l2_bytes": 1, "l2_flush_bytes": 2, "persistent_ctas": 1,
        "stock_quantize": "flashinfer.fp4_quantize",
        "stock_runner": "_run_flashinfer_cutlass/cutlass_fused_moe",
        "lowm_enabled": False,
    }


class TestSm120LowMMoeStockOracleBenchmark(unittest.TestCase):
    def test_persistent_uses_cooperative_launch_without_pdl(self):
        source = (
            Path(__file__).parents[5]
            / "python/sglang/srt/layers/moe/csrc/sm120_lowm_moe.cu"
        ).read_text()
        self.assertIn("cudaLaunchCooperativeKernel", source)
        self.assertIn("persistent path rejects programmatic stream serialization", source)
        self.assertIn("launch_cooperative_persistent(\n        moe_persistent_m1_direct_kernel", source)
        self.assertIn("launch_cooperative_persistent(\n        moe_persistent_m8_kernel", source)

    def test_static_v3_bypasses_w4a16_low_count_fallback(self):
        source = (
            Path(__file__).parents[5]
            / "python/sglang/srt/layers/moe/csrc/sm120_lowm_moe.cu"
        ).read_text()
        self.assertIn(
            "(variant == 2 || variant == 3) ? nullptr : ws_int_ptr", source
        )
        self.assertIn("if (variant == 2 || variant == 3) {", source)
        self.assertIn("fc1_fp4tc_v3_2d_kernel<H_FIXED, I_FIXED, 0>", source)
        self.assertIn("fc2_fp4tc_v3_2d_kernel<H_FIXED, I_FIXED, 0, false>", source)

    def test_stock_global_scales_are_scalar_views(self):
        a1, a2 = mock.Mock(), mock.Mock()
        a1.reshape.return_value = mock.sentinel.a1_scalar
        a2.reshape.return_value = mock.sentinel.a2_scalar
        prepared = {
            "a1": a1,
            "sf13": mock.sentinel.sf13,
            "g1": mock.sentinel.g1,
            "a2": a2,
            "sf2": mock.sentinel.sf2,
            "g2": mock.sentinel.g2,
        }
        scales = BENCH._stock_quant_scales(prepared)
        self.assertEqual(scales, [
            mock.sentinel.a1_scalar,
            mock.sentinel.sf13,
            mock.sentinel.g1,
            mock.sentinel.a2_scalar,
            mock.sentinel.sf2,
            mock.sentinel.g2,
        ])
        a1.reshape.assert_called_once_with(())
        a2.reshape.assert_called_once_with(())

    def test_cpu_mock_uses_quantize_then_deployed_runner(self):
        x, ids, route_weights = object(), object(), object()
        quantized, input_sf, output = object(), object(), object()
        quantize = mock.Mock(return_value=(quantized, input_sf))
        runner = mock.Mock(return_value=output)
        quant_info = SimpleNamespace(quant_scales=[mock.sentinel.global_scale])

        result = BENCH._stock_step(
            quantize=quantize,
            run_flashinfer=runner,
            dispatch_cls=lambda **kwargs: SimpleNamespace(**kwargs),
            topk_cls=lambda **kwargs: SimpleNamespace(**kwargs),
            x=x,
            ids=ids,
            route_weights=route_weights,
            quant_info=quant_info,
            runner_config=mock.sentinel.config,
            output=output,
        )

        self.assertIs(result, output)
        quantize.assert_called_once_with(x, global_scale=mock.sentinel.global_scale)
        call = runner.call_args.kwargs
        self.assertIs(call["dispatch_output"].hidden_states, quantized)
        self.assertIs(call["dispatch_output"].hidden_states_scale, input_sf)
        self.assertIs(call["dispatch_output"].topk_output.topk_ids, ids)
        self.assertIs(call["dispatch_output"].topk_output.topk_weights, route_weights)
        self.assertIs(call["output"], output)
        self.assertIs(call["quant_info"], quant_info)
        self.assertIs(call["runner_config"], mock.sentinel.config)
        self.assertFalse(call["enable_alltoall"])

    def test_result_schema_and_defaults_are_honest(self):
        row = BENCH._make_result_row(
            m=2,
            variant="v2",
            execution="eager",
            l2_policy="evict",
            pdl=False,
            stock={"median_ms": 2.0, "samples_us": [1900.0], "cv": 0.0},
            custom={"median_ms": 1.0, "samples_us": [1000.0], "cv": 0.0},
            stock_out=None,
            custom_out=None,
            config=_config("both"),
            checksums={name: "a" * 64 for name in BENCH.CHECKSUM_KEYS},
        )
        BENCH._validate_row(row)
        self.assertEqual(BENCH.MS, (1, 2, 4, 8, 16, 32, 52, 64))
        self.assertEqual(row["ratio"], 0.5)
        self.assertIsNone(row["max_rel"])
        self.assertIsNone(row["norm_rel"])
        self.assertIsNone(row["max_abs"])
        self.assertIsNone(row["cosine"])
        self.assertEqual(row["comparison_class"], "different-arithmetic")
        self.assertEqual(row["custom_arithmetic"], "w4a16")
        self.assertFalse(row["config"]["lowm_enabled"])
        with self.assertRaisesRegex(ValueError, "sha256"):
            BENCH._validate_row({
                **row,
                "checksums": {**row["checksums"], "x": "z" * 64},
            })
        with self.assertRaisesRegex(ValueError, "checksums"):
            BENCH._validate_row({**row, "checksums": {}})
        with self.assertRaisesRegex(ValueError, "comparison_class"):
            BENCH._validate_row({**row, "comparison_class": "same-work"})
        stock_row = BENCH._make_result_row(
            m=1,
            variant="stock",
            execution="eager",
            l2_policy="warm",
            pdl=False,
            stock={"median_ms": 2.0, "samples_us": [2000.0], "cv": 0.0},
            custom=None,
            stock_out=None,
            custom_out=None,
            config=_config("stock"),
            checksums=row["checksums"],
        )
        self.assertEqual(stock_row["comparison_class"], "stock-only")
        self.assertIsNone(stock_row["custom_arithmetic"])
        with self.assertRaisesRegex(ValueError, "finite"):
            BENCH._validate_row({**row, "stock_ms": float("nan")})
        with self.assertRaisesRegex(ValueError, "samples_us"):
            bad_config = dict(row["config"])
            bad_config["stock_samples_us"] = [float("inf")]
            BENCH._validate_row({**row, "config": bad_config})
        with self.assertRaisesRegex(ValueError, "mode/timing"):
            BENCH._validate_row({**row, "custom_ms": None})
        with self.assertRaisesRegex(ValueError, "config keys"):
            bad_config = dict(row["config"])
            bad_config["extra"] = 1
            BENCH._validate_row({**row, "config": bad_config})


if __name__ == "__main__":
    unittest.main()
