"""Static wiring gate for the MTP draft prefetch (SGLANG_MTP_PREFETCH[_LOCK]).

A05 warmed the draft tensor ranges while the target loaded; U2 lost the
reader, so the launcher flags were set but never read. Pins the call sites
without importing torch.
"""

import re
import unittest
from pathlib import Path

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"


class TestU2MtpPrefetchWiring(unittest.TestCase):
    def test_env_flags_declared(self):
        text = (SRT / "environ.py").read_text()
        self.assertRegex(text, r"SGLANG_MTP_PREFETCH = EnvBool\(False\)")
        self.assertRegex(text, r"SGLANG_MTP_PREFETCH_LOCK = EnvBool\(False\)")
        self.assertRegex(text, r"SGLANG_MTP_PREFETCH_HOLD_S = EnvFloat\(")

    def test_weight_utils_reader(self):
        text = (SRT / "model_loader" / "weight_utils.py").read_text()
        self.assertIn("def start_mtp_draft_prefetch(", text)
        self.assertIn("def release_mtp_draft_prefetch(", text)
        self.assertIn("envs.SGLANG_MTP_PREFETCH_LOCK.get()", text)
        self.assertIn('"MTP draft prefetch: %d keys in %d shards', text)
        self.assertIn('", locked %.2f GB"', text)

    def test_loader_starts_and_releases(self):
        text = (SRT / "model_loader" / "loader.py").read_text()
        self.assertIn("envs.SGLANG_MTP_PREFETCH.get()", text)
        body = text.split("class DefaultModelLoader(", 1)[1]
        load_model = body.split("    def load_model(", 1)[1].split("\n    def ", 1)[0]
        self.assertTrue(
            re.search(
                r"_maybe_start_mtp_draft_prefetch\(model_config, self\.load_config\.load_format\)"
                r"[\s\S]*_initialize_model\(",
                load_model,
            ),
            "prefetch must start before the target is built",
        )
        self.assertIn('release_mtp_draft_prefetch("draft loaded")', load_model)

    def test_target_exposes_filter(self):
        text = (SRT / "models" / "qwen4_exp.py").read_text()
        cls = text.split("class Qwen4ExpForConditionalGeneration(", 1)[1]
        self.assertIn("def mtp_draft_prefetch_filter(cls):", cls.split("def __init__", 1)[0])
        mtp = (SRT / "models" / "qwen4_exp_mtp.py").read_text()
        self.assertIn("def mtp_draft_prefetch_filter()", mtp)
        self.assertIn("def accepts_mtp_checkpoint_weight(", mtp)


if __name__ == "__main__":
    unittest.main()
