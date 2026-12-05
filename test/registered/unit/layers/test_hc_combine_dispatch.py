import importlib
import unittest
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase


register_cpu_ci(est_time=12, suite="base-a-test-cpu")

HC = 4
HS = 2560


def _layer(**attrs):
    defaults = {
        "_fused_combine_ok": True,
        "_jit_combine_ok": True,
        "_split_combine_ok": True,
    }
    defaults.update(attrs)
    return Mock(**defaults)


def _operands(dtype=torch.bfloat16, rows=2):
    block = torch.empty((rows, HS), dtype=dtype)
    residual = torch.empty((rows, HC * HS), dtype=dtype)
    normed = torch.empty_like(residual)
    weight = torch.empty((HC, HC * HS), dtype=dtype)
    return block, residual, normed, weight


class _FakeTensor:
    """Minimal tensor facade: no global torch.Tensor patch or real kernels."""

    def __init__(self, real, *, is_cuda=False):
        self.real = real
        self.is_cuda = is_cuda
        self.dtype = real.dtype
        self.shape = real.shape
        self.data = real.data

    def to(self, dtype):
        converted = self.real.to(dtype)
        return _FakeTensor(converted, is_cuda=self.is_cuda)

    def __eq__(self, other):
        if isinstance(other, _FakeTensor):
            return self.real is other.real
        return self.real is other


    def float(self):
        return _FakeTensor(self.real.float(), is_cuda=self.is_cuda)


def _fake_operands(operands, *, is_cuda=True):
    return tuple(_FakeTensor(value, is_cuda=is_cuda) for value in operands)


class TestHcCombineDispatch(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = importlib.import_module("sglang.srt.layers.hyperconnection")

    def _dispatch(self, layer, operands, *, supported=True, fake_cuda=True):
        operands = _fake_operands(operands, is_cuda=fake_cuda)
        layer.hc_count = HC
        layer.hidden_size = HS
        layer.params_dtype = torch.bfloat16
        layer.block_inject_weight = Mock(weight=operands[3])
        eager_result = torch.zeros_like(operands[1].real).to(torch.bfloat16)
        layer._combine_compute = Mock(return_value=eager_result)

        with (
            patch.object(self.module, "_combine_fused", return_value="fused") as fused,
            patch.object(self.module, "_combine_split", return_value="split") as split,
            patch.object(self.module, "_combine_single", return_value="single") as single,
            patch.object(
                self.module, "_combine_fused_supported", return_value=supported
            ) as predicate,
        ):
            result = self.module._dispatch_hc_combine(layer, *operands)
        return result, fused, split, single, predicate, layer._combine_compute

    def test_uses_fused_only_when_flag_support_and_operands_pass(self):
        operands = _operands()
        result, fused, split, single, predicate, eager = self._dispatch(
            _layer(), operands
        )
        expected = (*operands[:3], operands[3].data)

        self.assertEqual(result, "fused")
        self.assertEqual(predicate.call_count, 1)
        self.assertEqual(predicate.call_args.args[:3], expected[:3])
        self.assertEqual(predicate.call_args.args[3].data_ptr(), expected[3].data_ptr())
        self.assertEqual(predicate.call_args.args[4:], (HC, HS))
        self.assertEqual(fused.call_count, 1)
        self.assertEqual(fused.call_args.args[:3], expected[:3])
        self.assertEqual(fused.call_args.args[3].data_ptr(), expected[3].data_ptr())
        self.assertEqual(fused.call_args.args[4:], (HC, HS))
        split.assert_not_called()
        single.assert_not_called()
        eager.assert_not_called()

    def test_disabled_flag_preserves_split_fallback(self):
        operands = _operands()
        result, fused, split, single, predicate, eager = self._dispatch(
            _layer(_fused_combine_ok=False), operands
        )

        self.assertEqual(result, "split")
        predicate.assert_not_called()
        fused.assert_not_called()
        self.assertEqual(split.call_count, 1)
        self.assertEqual(split.call_args.args[:3], operands[:3])
        self.assertEqual(split.call_args.args[3].data_ptr(), operands[3].data_ptr())
        self.assertEqual(split.call_args.args[4:], (HC, HS))
        single.assert_not_called()
        eager.assert_not_called()

    def test_rejected_fused_preserves_split_then_single_fallback(self):
        operands = _operands()
        result, fused, split, single, predicate, eager = self._dispatch(
            _layer(), operands, supported=False
        )
        self.assertEqual(result, "split")
        predicate.assert_called_once()
        fused.assert_not_called()
        split.assert_called_once()
        single.assert_not_called()
        eager.assert_not_called()

        result, fused, split, single, predicate, eager = self._dispatch(
            _layer(_split_combine_ok=False), operands, supported=False
        )
        self.assertEqual(result, "single")
        fused.assert_not_called()
        split.assert_not_called()
        self.assertEqual(single.call_count, 1)
        self.assertEqual(single.call_args.args[:4], operands)
        self.assertEqual(single.call_args.args[4:], (HC, HS))
        eager.assert_not_called()

    def test_rows_40_with_split_ok_preserves_single_fallback(self):
        operands = _fake_operands(_operands(rows=40), is_cuda=True)

        with (
            patch.object(self.module, "_combine_fused_supported", return_value=False) as predicate,
            patch.object(self.module, "_combine_fused", return_value="fused") as fused,
            patch.object(self.module, "_combine_split", return_value="split") as split,
            patch.object(self.module, "_combine_single", return_value="single") as single,
        ):
            layer = _layer()
            layer.hc_count = HC
            layer.hidden_size = HS
            layer.params_dtype = torch.bfloat16
            layer.block_inject_weight = Mock(weight=operands[3])
            layer._combine_compute = Mock(return_value=torch.zeros_like(operands[1].real).to(torch.bfloat16))

            result = self.module._dispatch_hc_combine(layer, *operands)

        self.assertEqual(result, "single")
        predicate.assert_called_once()
        fused.assert_not_called()
        split.assert_not_called()
        single.assert_called_once()
        layer._combine_compute.assert_not_called()

    def test_eager_casts_fake_fp32_inputs_to_bf16_params_dtype(self):
        operands = _fake_operands(_operands(dtype=torch.float32), is_cuda=True)
        cast_result = torch.zeros_like(operands[1].real).to(torch.bfloat16)

        with (
            patch.object(self.module, "_combine_fused_supported", return_value=True) as predicate,
            patch.object(self.module, "_combine_fused", return_value="fused") as fused,
            patch.object(self.module, "_combine_split", return_value="split") as split,
            patch.object(self.module, "_combine_single", return_value="single") as single,
        ):
            layer = _layer()
            layer.hc_count = HC
            layer.hidden_size = HS
            layer.params_dtype = torch.bfloat16
            layer.block_inject_weight = Mock(weight=operands[3])
            layer._combine_compute = Mock(return_value=cast_result)

            result = self.module._dispatch_hc_combine(layer, *operands)

        self.assertEqual(result.dtype, torch.bfloat16)
        predicate.assert_not_called()
        fused.assert_not_called()
        split.assert_not_called()
        single.assert_not_called()
        layer._combine_compute.assert_called_once_with(*operands, HC, HS)

    def test_operand_dtypes_preserve_eager_fallback(self):
        baseline = _operands()
        bad_operands = (
            (baseline[0].float(), *baseline[1:]),
            (baseline[0], baseline[1].float(), *baseline[2:]),
            (baseline[0], baseline[1], baseline[2].float(), baseline[3]),
            (baseline[0], baseline[1], baseline[2], baseline[3].float()),
        )
        for operands in bad_operands:
            with self.subTest(dtypes=tuple(x.dtype for x in operands)):
                result, fused, split, single, predicate, eager = self._dispatch(
                    _layer(), operands
                )
                self.assertEqual(result.dtype, torch.bfloat16)
                torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)
                predicate.assert_not_called()
                fused.assert_not_called()
                split.assert_not_called()
                single.assert_not_called()
                self.assertEqual(eager.call_count, 1)
                self.assertEqual(eager.call_args.args[:4], operands)
                self.assertEqual(eager.call_args.args[4:], (HC, HS))

    def test_non_cuda_and_static_rejection_preserve_eager_fallback(self):
        operands = _operands()
        for layer, fake_cuda in ((_layer(_jit_combine_ok=False), True), (_layer(), False)):
            with self.subTest(layer=layer):
                layer.block_inject_weight = Mock(weight=operands[3])
                layer.hc_count = HC
                layer.hidden_size = HS
                layer.params_dtype = torch.bfloat16
                layer._combine_compute = Mock(return_value=torch.zeros_like(operands[1]))
                with (
                    patch.object(self.module, "_combine_fused_supported") as predicate,
                    patch.object(self.module, "_combine_fused") as fused,
                ):
                    if fake_cuda:
                        with patch.object(type(operands[0]), "is_cuda", True):
                            result = self.module._dispatch_hc_combine(layer, *operands)
                    else:
                        result = self.module._dispatch_hc_combine(layer, *operands)
                self.assertIs(result, layer._combine_compute.return_value)
                predicate.assert_not_called()
                fused.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
