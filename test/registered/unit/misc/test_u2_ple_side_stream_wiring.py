"""Static wiring gate for the PLE side stream (SGLANG_RND_PLE_SIDE, U2-P04).

The launcher sets SGLANG_RND_PLE_SIDE=1 / SGLANG_RND_PLE_SIDE_PARTS=ab; A05
overlapped the token-only PLE work on the PLE prefetch stream during decode and
verify.  This pins the reader, the fork/join and the stock fallback without
importing torch.
"""

import re
import unittest
from pathlib import Path

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"
MODEL = SRT / "models" / "qwen4_exp.py"


def _between(text, start, end):
    return text.split(start, 1)[1].split(end, 1)[0]


class TestU2PleSideStreamWiring(unittest.TestCase):
    def setUp(self):
        self.text = MODEL.read_text()

    def test_env_switch_is_opt_in(self):
        self.assertIn(
            '_RND_PLE_SWITCH = os.environ.get("SGLANG_RND_PLE_SIDE") == "1"', self.text
        )
        self.assertRegex(
            self.text,
            r'os\.environ\.get\("SGLANG_RND_PLE_SIDE_PARTS", "ab"\) if _RND_PLE_SWITCH else ""',
        )
        self.assertIn('_RND_PLE_A = "a" in _RND_PLE_PARTS', self.text)

    def test_status_gates_and_log(self):
        status = _between(self.text, "def _rnd_ple_side_status(self):", "def _rnd_ple_side_log")
        self.assertIn("if not _RND_PLE_A:", status)
        for guard in (
            "index != self.start_layer + 1",
            "ple._prefetch_stream is None",
            "Qwen4ExpPinnedHostEmbedding",
            "embedding.gather_dp_tokens",
            "tp_size != 1",
        ):
            self.assertIn(guard, status)
        self.assertIn('"PLE side stream: on (parts=%s, layer=%d)"', self.text)

    def test_per_forward_gate(self):
        gate = _between(self.text, "def _rnd_ple_side_for(", "def prewarm_fused_hc")
        self.assertIn("is_in_breakable_cuda_graph()", gate)
        self.assertIn("_shards_rows_over_cp(forward_batch)", gate)
        self.assertIn("mode.is_decode() or mode.is_target_verify()", gate)
        self.assertIn("_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD", gate)

    def test_fork_and_join(self):
        fork = _between(self.text, "def rnd_start_side(", "def _rnd_join_side")
        self.assertIn("side.wait_stream(main)", fork)
        self.assertIn("with device.stream(side):", fork)
        self.assertIn("self._rnd_side_state = (key_normed, value)", fork)
        join = _between(self.text, "def _rnd_join_side(", "def forward(")
        self.assertIn("main.wait_stream(self._prefetch_stream)", join)
        self.assertIn("_rnd_record_stream(", join)

    def test_layer_forward_keeps_stock_path(self):
        fwd = _between(
            self.text, "rnd_side = self._rnd_side_state is not None", "gate = (key_normed"
        )
        self.assertRegex(
            fwd,
            r"if not rnd_side:\s+if self\._prefetch_state is not None:\s+"
            r"embeddings = self\._consume_prefetched_embeddings\(forward_batch\)",
        )
        self.assertRegex(
            fwd,
            r"if rnd_side:\s+# Join right before the first use of the side results\.\s+"
            r"key_normed, value = self\._rnd_join_side\(batch, token_count\)",
        )

    def test_model_forward_wiring(self):
        fwd = _between(self.text, "breakable_ple = (", "if not self.pp_group.is_last_rank:")
        self.assertRegex(
            fwd,
            r"elif ple_side is not None:\s+ple_batch = ple_side\.rnd_start_side\(",
        )
        self.assertIn("if next_ple is not None and next_ple is not ple_side:", fwd)
        self.assertIn('"PLE side stream was forked but never joined"', fwd)


if __name__ == "__main__":
    unittest.main()
