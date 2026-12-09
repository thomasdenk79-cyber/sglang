"""CPU unit tests for Qwen4ExpPLELayer.drop_prefetch abort cleanup (#54948)."""

import unittest
from unittest import mock

from sglang.srt.models.qwen4_exp import Qwen4ExpPLELayer


class TestQwen4ExpPLEDropPrefetch(unittest.TestCase):
    def test_drop_prefetch_clears_prefetch_and_side_state_with_stream_wait(self):
        ple = object.__new__(Qwen4ExpPLELayer)
        stream = object()
        ple._prefetch_stream = stream
        ple._prefetch_state = ("pending",)
        ple._rnd_side_state = ("side",)
        cur_stream = mock.Mock()
        dev_mod = mock.Mock(current_stream=mock.Mock(return_value=cur_stream))

        with mock.patch("torch.get_device_module", return_value=dev_mod):
            ple.drop_prefetch()

        cur_stream.wait_stream.assert_called_once_with(stream)
        self.assertIsNone(ple._prefetch_state)
        self.assertIsNone(ple._rnd_side_state)

    def test_drop_prefetch_noop_when_idle(self):
        ple = object.__new__(Qwen4ExpPLELayer)
        ple._prefetch_stream = object()
        ple._prefetch_state = None
        ple._rnd_side_state = None
        with mock.patch("torch.get_device_module") as get_dev:
            ple.drop_prefetch()
        get_dev.assert_not_called()


if __name__ == "__main__":
    unittest.main()
