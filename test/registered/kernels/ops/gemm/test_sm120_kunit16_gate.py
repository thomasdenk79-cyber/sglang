import unittest

from test_sm120_nvfp4_moe_swiglu import (
    SHAPES,
    _assert_bitwise,
    _cutlass,
    _fused,
    _make_inputs,
    _make_weights,
)
import torch


class Sm120KUnit16Gate(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_c4_verify_shape(self):
        num_experts, top_k, hidden, inter = SHAPES[0]
        gen = torch.Generator().manual_seed(16)
        w = _make_weights(num_experts, hidden, inter, gen)
        for num_tokens in (4, 8, 16):
            with self.subTest(num_tokens=num_tokens):
                x, ids, weights = _make_inputs(num_tokens, num_experts, top_k, hidden, gen)
                _assert_bitwise(self, _cutlass(x, ids, weights, w), _fused(x, ids, weights, w), f"M={num_tokens}")


if __name__ == "__main__":
    unittest.main()
