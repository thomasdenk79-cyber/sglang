"""Static wiring gate for FlashInfer MoE G1 group packing (FLASHINFER_MOE_PACK_GROUPS).

U2-P12 ported the A05 host gate and env readers; U2 already carried the prologue
kernel branch and G1PackParams but never set `pack_groups`. Torch-free.
"""

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OVERLAYS = ROOT / "flashinfer-overlays"
CSRC = OVERLAYS / "vt" / "flashinfer" / "data" / "csrc"
CUH_REL = "data/csrc/fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh"
H_REL = "data/csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/include/moe_kernels.h"


def _cuh():
    return (OVERLAYS / "vt" / "flashinfer" / CUH_REL).read_text()


class TestU2MoePackGroupsWiring(unittest.TestCase):
    def test_env_readers_default_off(self):
        text = _cuh()
        self.assertIn("inline int moePackGroupsEnabled()", text)
        self.assertIn('std::getenv("FLASHINFER_MOE_PACK_GROUPS")', text)
        self.assertIn("return (s && s[0] != '0') ? 1 : 0;", text)
        self.assertIn('std::getenv("FLASHINFER_MOE_PACK_MIN_RATIO")', text)
        self.assertIn("inline int g1CtaTileM(", text)

    def test_host_gate(self):
        text = _cuh()
        self.assertIn("G1: group packing", text)
        for needle in (
            "gemm1_tma_ws_input.swap_ab && cta_tile_m > 0",
            "fc1_out_size % cta_tile_m == 0",
            "num_rows <= 32",
            "expanded_num_rows * (int64_t)moePackMinRatio() <= (int64_t)num_experts_per_node",
            "g1.pack_groups = (moePackGroupsEnabled() && shape_ok && ratio_ok) ? 1 : 0;",
            "gemm2_tma_ws_input.shape_info.num_groups = (int)groups;",
            "fused_prologue->g1 = g1;",
        ):
            self.assertIn(needle, text)

    def test_kernel_branch_and_group_indexing(self):
        text = _cuh()
        self.assertIn("if (g1.pack_groups) {", text)
        self.assertIn("__ballot_sync(0xffffffff, is_active ? 1 : 0)", text)
        self.assertIn("__device__ inline void writeEmptyProblemShape(", text)
        self.assertIn("int64_t num_tokens_before_expert, int out_idx = -1) {", text)
        self.assertIn("fpX_block_scaling_factors_act[out_idx]", text)
        self.assertIn("ptr_source_token_index[out_idx]", text)
        self.assertIn("ptr_router_scales[out_idx]", text)
        self.assertIn("num_tokens_before_expert, out_idx1);", text)
        self.assertIn("num_tokens_before_expert, out_idx2);", text)

    def test_g1_pack_params(self):
        text = (CSRC.parent.parent / H_REL).read_text()
        self.assertIn("struct G1PackParams {", text)
        self.assertIn("G1PackParams g1{};", text)

    def test_declined_prologue_discards_both_shortened_layouts(self):
        for variant in ("vt", "vtoea"):
            text = (OVERLAYS / variant / "flashinfer" / CUH_REL).read_text()
            select = text.split("if (strides_fused) {", 1)[1].split(
                "auto* gemm1_result", 1
            )[0]
            packed, fallback = select.split("} else {")
            for i in (1, 2):
                self.assertIn(f"gemm{i}_tma_ws_input = a3_gemm{i}_input;", packed)
                self.assertNotIn(f"a3_gemm{i}_input", fallback)
                # setup takes value copies; mutating num_groups must never
                # shorten the templates the non-fused setup starts from.
                self.assertIn(
                    f"auto gemm{i}_tma_ws_input = "
                    f"tma_ws_grouped_gemm{i}_input_;",
                    text,
                )
            self.assertIn(
                "std::tie(gemm1_tma_ws_input, gemm2_tma_ws_input) = "
                "setupTmaWarpSpecializedInputs(",
                fallback,
            )
            self.assertIn("parallelism_config, enable_pdl, stream);", fallback)

    def test_manifest_pins(self):
        manifest = json.loads((OVERLAYS / "MANIFEST.json").read_text())
        for variant, tree in manifest["trees"].items():
            for rel, entry in tree["files"].items():
                path = OVERLAYS / variant / "flashinfer" / rel
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    entry["sha256"],
                    f"{variant}/{rel}",
                )


if __name__ == "__main__":
    unittest.main()
