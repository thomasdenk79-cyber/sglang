"""Static wiring gate for the A05 GDN launcher flags on the U2 tree.

A05 (FlashInfer 0.6.17) read SGLANG_GDN_AOT and SGLANG_GDN_DSL_PERSIST in its
gdn_aot_cache.py/custom_compile_cache.py overlays to persist the SM120 GDN
CuTe kernels. FlashInfer 0.7.5.post1 persists the same kernels natively through
jit.cute_dsl_core.build_and_load_cute_dsl_kernel under FLASHINFER_WORKSPACE_BASE,
so U2 must keep gdn_kernels un-overlaid and the native disk cache enabled.
SGLANG_GDN_CONV_CHAIN_PARALLEL is read by the U2 Triton conv kernel itself.
"""

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CONV = ROOT / "python" / "sglang" / "kernels" / "ops" / "mamba" / "causal_conv1d_triton.py"


class TestU2GdnAotWiring(unittest.TestCase):
    def test_launcher_flags(self):
        text = (ROOT / "serve-fast.sh").read_text()
        for name in (
            "SGLANG_GDN_CONV_CHAIN_PARALLEL",
            "SGLANG_GDN_DSL_PERSIST",
            "SGLANG_GDN_AOT",
        ):
            self.assertRegex(text, rf'export {name}="?\${{{name}:-1}}"?')
        self.assertNotIn("FLASHINFER_CUTE_DSL_DISABLE_CACHE", text)

    def test_gdn_kernels_use_native_cache(self):
        manifest = json.loads((ROOT / "flashinfer-overlays" / "MANIFEST.json").read_text())
        for variant, tree in manifest["trees"].items():
            overlaid = [p for p in tree["files"] if p.startswith("gdn_kernels/")]
            self.assertEqual(overlaid, [], variant)
            self.assertFalse(
                (ROOT / "flashinfer-overlays" / variant / "flashinfer" / "gdn_kernels").exists()
            )

    def test_conv_chain_parallel_reader(self):
        text = CONV.read_text()
        self.assertIn(
            '_CHAIN_PARALLEL_ENABLED = _env_flag("SGLANG_GDN_CONV_CHAIN_PARALLEL")', text
        )
        self.assertTrue(
            re.search(r"if \(\s+_CHAIN_PARALLEL_ENABLED\s+and seqlen > 1", text),
            "causal_conv1d_update must gate the chain-parallel verify path",
        )


if __name__ == "__main__":
    unittest.main()
