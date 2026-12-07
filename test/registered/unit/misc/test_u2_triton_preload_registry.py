"""Static gate for the serving-time Triton preload registry (U2-P07).

The U2 boot log warned that these kernels were device-loaded after serving
started. This gate pins them in the preload registry, checks that every entry
points at a module defining the kernel, and that the scheduler preloads before
arming the late-load watch. It does not import torch.
"""

import ast
import unittest
from pathlib import Path

PY = Path(__file__).resolve().parents[4] / "python"
SRT = PY / "sglang" / "srt"

EXPECTED = {
    "assign_draft_cache_locs_contiguous",
    "_build_chain_tree_kernel",
    "_draft_finalize_kernel",
    "_draft_partial_topk_kernel",
    "_fused_commit_glue_scatter_kernel",
    "_gather_dequant",
    "_layer_norm_fwd_1pass_kernel",
    "_pack_qsa_prefill_kv",
    "_plan_context_vocab_kernel",
    "_prepare_draft_extend_lengths_kernel",
    "_qsa_draft_graph_metadata_kernel",
    "_qsa_graph_layout_kernel",
    "_qsa_graph_row_metadata_kernel",
    "_small_copy_kernel",
    "_sparse_gqa_chunk_prefill",
    "_verify_commit_outputs_kernel",
}


def _registry():
    tree = ast.parse((SRT / "utils" / "triton_preload.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PRELOAD_KERNELS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("PRELOAD_KERNELS not found")


class TestU2TritonPreloadRegistry(unittest.TestCase):
    def test_registry_lists_all_late_kernels(self):
        names = [name for name, _ in _registry()]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), EXPECTED)

    def test_registry_modules_define_kernels(self):
        for name, module in _registry():
            source = PY.joinpath(*module.split(".")).with_suffix(".py").read_text()
            self.assertIn(f"def {name}(", source, f"{module} must define {name}")

    def test_scheduler_preloads_before_arming_watch(self):
        text = (SRT / "managers" / "scheduler.py").read_text()
        loop = text.split("def run_event_loop(self)", 1)[1]
        preload = loop.index("triton_preload.preload()")
        recorder = loop.index("triton_preload.install_recorder()")
        armed = loop.index("triton_load_watch.mark_serving_started()")
        self.assertLess(preload, armed)
        self.assertLess(recorder, armed)

    def test_preload_uses_warmup_not_launch(self):
        text = (SRT / "utils" / "triton_preload.py").read_text()
        self.assertIn("kernel.warmup(", text)
        self.assertNotIn("kernel[", text)


if __name__ == "__main__":
    unittest.main()
