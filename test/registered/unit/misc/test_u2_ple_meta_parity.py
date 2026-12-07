"""Static gate for SGLANG_RND_PLE_META (U2-P04 parity with A05).

A05 built the offloaded PLE table on the meta device only when
SGLANG_RND_PLE_META=1 (or NVFP4).  U2 does so unconditionally for every
offloaded table, so the flag needs no reader; this pins that behavior so a
regression would bring back the transient multi-GB device allocation.
"""

import unittest
from pathlib import Path

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"


class TestU2PleMetaParity(unittest.TestCase):
    def test_offloaded_table_is_built_on_meta(self):
        text = (SRT / "models" / "qwen4_exp.py").read_text()
        ngram = text.split("class Qwen4ExpNGramEmbedding(", 1)[1].split("def _splitmix64", 1)[0]
        self.assertIn('offload_embedding = bool(config.ple_offload_embedding)', ngram)
        self.assertIn(
            'with torch.device("meta") if offload_embedding else nullcontext():', ngram
        )
        self.assertIn("ngram_embedding = Qwen4ExpPinnedHostEmbedding(", ngram)


if __name__ == "__main__":
    unittest.main()
