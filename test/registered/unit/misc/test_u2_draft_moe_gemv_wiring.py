"""Static wiring gate for the draft MoE NVFP4 GEMV (SGLANG_OPT_DRAFT_MOE_GEMV).

U2-A09 ported the module without its call sites, so the launcher flag was set
but never read. This gate pins the three call sites without importing torch.
"""

import re
import unittest
from pathlib import Path

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"


class TestU2DraftMoeGemvWiring(unittest.TestCase):
    def test_env_flag_declared(self):
        text = (SRT / "environ.py").read_text()
        self.assertRegex(text, r"SGLANG_OPT_DRAFT_MOE_GEMV = EnvBool\(False\)")

    def test_draft_layer_opts_in(self):
        text = (SRT / "models" / "qwen2_moe.py").read_text()
        self.assertRegex(
            text,
            r"if is_nextn and envs\.SGLANG_OPT_DRAFT_MOE_GEMV\.get\(\):\s+"
            r"from sglang\.srt\.layers\.moe\.draft_moe_gemv import enable_draft_moe_gemv\s+"
            r"enable_draft_moe_gemv\(self\.experts\)",
        )

    def test_cutlass_apply_dispatches_to_gemv(self):
        text = (SRT / "layers" / "quantization" / "modelopt_quant.py").read_text()
        self.assertIn(
            "self.draft_moe_gemv: Optional[DraftMoeGemvRunner] = None", text
        )
        nvfp4 = text.split("class ModelOptNvFp4FusedMoEMethod(", 1)[1]
        branch = nvfp4.split(
            "swiglu_alpha, swiglu_beta, swiglu_limit = layer._cutlass_swiglu_params", 1
        )[1]
        branch = branch.split("quant_info = FlashInferCutlassMoeQuantInfo(", 1)[0]
        self.assertTrue(
            re.search(r"self\.draft_moe_gemv\.maybe_apply\(", branch),
            "CUTLASS FP4 apply must try the draft GEMV first",
        )
        self.assertIn("pair_weight is None", branch)


if __name__ == "__main__":
    unittest.main()
