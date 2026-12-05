import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.models import qwen2_moe as m


class SkipSharedCloneGateTest(unittest.TestCase):
    def _block(self):
        block = m.Qwen2MoeSparseMoeBlock.__new__(m.Qwen2MoeSparseMoeBlock)
        torch.nn.Module.__init__(block)
        block.alt_stream = SimpleNamespace(wait_stream=mock.Mock())
        block.shared_expert = object()
        block.experts = SimpleNamespace(moe_runner_config=SimpleNamespace(inplace=False))
        block._forward_shared_experts = mock.Mock(side_effect=lambda x, **_: x + 1)
        block._forward_router_experts = mock.Mock(return_value=torch.tensor([7.0]))
        return block

    def _run(self, enabled):
        block = self._block()
        hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        stream = SimpleNamespace(wait_stream=mock.Mock())
        with (
            mock.patch.object(m, "_SKIP_MOE_SHARED_CLONE", enabled),
            mock.patch.object(m.torch.cuda, "current_stream", return_value=stream),
            mock.patch.object(m.torch.cuda, "stream", return_value=nullcontext()),
            mock.patch.object(m, "_gemv_scratch_slot", return_value=nullcontext()),
            mock.patch.object(m.torch.cuda, "is_current_stream_capturing", return_value=False),
            mock.patch.object(m, "_LOGGED_SKIP_SHARED_CLONE", False),
        ):
            routed, shared = block.forward_normal_dual_stream(hidden)
        shared_input = block._forward_shared_experts.call_args.args[0]
        self.assertEqual(routed.item(), 7)
        self.assertTrue(torch.equal(shared, hidden + 1))
        return hidden, shared_input

    def test_disabled_gate_preserves_clone(self):
        hidden, shared_input = self._run(False)
        self.assertNotEqual(shared_input.data_ptr(), hidden.data_ptr())

    def test_inplace_false_gate_is_bitwise_alias(self):
        hidden, shared_input = self._run(True)
        self.assertEqual(shared_input.data_ptr(), hidden.data_ptr())
        self.assertTrue(torch.equal(shared_input, hidden))


if __name__ == "__main__":
    unittest.main()
