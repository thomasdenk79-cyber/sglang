import ast
import hashlib
import json
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]
OVERLAYS = ROOT / "flashinfer-overlays"


class FlashInferOverlayContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((OVERLAYS / "MANIFEST.json").read_text())

    def test_manifest_pins_binding_nightly_and_both_variants(self):
        self.assertEqual(self.manifest["version"], "0.7.5.post1")
        self.assertEqual(self.manifest["image_id"], "13a05020f335")
        self.assertEqual(self.manifest["sm"], "120f")
        for variant in self.manifest["trees"].values():
            self.assertEqual(set(variant), {"files", "tree_sha256"})
        self.assertEqual(set(self.manifest["trees"]), {"vt", "vtoea"})
        for variant in ("vt", "vtoea"):
            tree = self.manifest["trees"][variant]
            self.assertRegex(tree["tree_sha256"], r"^[0-9a-f]{64}$")
            self.assertIn("fused_moe/core.py", tree["files"])
            self.assertIn("fused_moe/tactic_rows_policy.py", tree["files"])
            self.assertIn("jit/fused_moe.py", tree["files"])
            self.assertNotIn("jit/core.py", tree["files"])
            self.assertNotIn("decode.py", tree["files"])
            self.assertNotIn("prefill.py", tree["files"])

    def test_overlay_digests_match_manifest(self):
        for variant, tree in self.manifest["trees"].items():
            for relative, expected in tree["files"].items():
                with self.subTest(variant=variant, relative=relative):
                    path = OVERLAYS / variant / "flashinfer" / relative
                    self.assertTrue(path.is_file())
                    actual = hashlib.sha256(path.read_bytes()).hexdigest()
                    self.assertEqual(actual, expected["sha256"])

    def test_mxfp8_k640_lowm_specialization_is_scoped(self):
        for variant in ("vt", "vtoea"):
            source = (
                OVERLAYS
                / variant
                / "flashinfer/quantization/kernels/mxfp8_quantize.py"
            ).read_text()
            tree = ast.parse(source)
            function = next(
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "_compute_optimal_warps"
            )
            branch = next(
                node
                for node in function.body
                if isinstance(node, ast.If)
                and isinstance(node.test, ast.BoolOp)
            )
            self.assertEqual(len(branch.test.values), 2)
            self.assertIsInstance(branch.body[0], ast.Return)
            self.assertEqual(ast.literal_eval(branch.body[0].value), 8)
            threads_per_row = (640 // 32) * 4
            threads = 8 * 32
            self.assertEqual(
                (threads // threads_per_row, threads % threads_per_row), (3, 16)
            )
            self.assertIn("if K == 640 and sf_blocks_per_warp == 8:", source)
            self.assertIn(
                "quantization/kernels/mxfp8_quantize.py",
                self.manifest["trees"][variant]["files"],
            )

    def test_vt_and_vtoea_binding_surfaces_are_distinct(self):
        vt = (OVERLAYS / "vt/flashinfer/fused_moe/core.py").read_text()
        vtoea = (OVERLAYS / "vtoea/flashinfer/fused_moe/core.py").read_text()
        self.assertIn("vt_lens", vt)
        self.assertNotIn("oea_k0: Optional[torch.Tensor]", vt)
        self.assertIn("vt_lens", vtoea)
        self.assertIn("oea_k0: Optional[torch.Tensor]", vtoea)
        self.assertIn(
            "fused_moe_{device_arch}_u2_vt",
            (OVERLAYS / "vt/flashinfer/jit/fused_moe.py").read_text(),
        )
        self.assertIn(
            "fused_moe_{device_arch}_u2_vtoea",
            (OVERLAYS / "vtoea/flashinfer/jit/fused_moe.py").read_text(),
        )

    def test_tactic_policy_has_only_supported_added_file(self):
        for variant, tree in self.manifest["trees"].items():
            added = [
                relative
                for relative, entry in tree["files"].items()
                if entry["wheel_sha256"] == "added"
            ]
            self.assertEqual(added, ["fused_moe/tactic_rows_policy.py"])
            source = (
                OVERLAYS / variant / "flashinfer/fused_moe/tactic_rows_policy.py"
            ).read_text()
            self.assertNotIn("parents[1]", source)
            self.assertIn('_SOURCE_TREE / ".cache"', source)

    def test_native_signatures_match_075_layout(self):
        for variant in ("vt", "vtoea"):
            header = (
                OVERLAYS
                / variant
                / "flashinfer/data/csrc/nv_internal/tensorrt_llm/kernels/"
                "cutlass_kernels/include/moe_kernels.h"
            ).read_text()
            kernel = (
                OVERLAYS / variant / "flashinfer/data/csrc/fused_moe/cutlass_backend/"
                "cutlass_fused_moe_kernels.cuh"
            ).read_text()
            self.assertIn("Sm90Wfp4Afp8Mode", header)
            self.assertIn("void* fused_zero_ptr = nullptr", header)
            self.assertIn("bool finalize_output_prezeroed = false", header)
            self.assertIn("FusedPrologueRequest* fused_prologue", header)
            self.assertIn("fusedPrologueEnabled()", kernel)
            self.assertIn("fusedStridesEnabled()", kernel)


if __name__ == "__main__":
    unittest.main()
