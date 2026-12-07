"""Launcher flags that intentionally have no Python reader in U2.

* SGLANG_QSA_META_PAGE_PARALLEL: A05 opt-in that split the QSA page-table
  build over program_id(1). U2's rewritten graph_metadata.py always launches
  the row metadata kernel page-parallel, so the flag is subsumed (output is the
  same page table; only the serial variant is gone; the
  unused _page_parallel_enabled helper remains).
* FLASHINFER_MOE_PACK_GROUPS: read by the patched FlashInfer CUTLASS MoE csrc
  (moePackGroupsEnabled), not by SGLang Python. It packs the expert group list
  for the prologue search; routes are not dropped, so it is exact. Parity
  depends on the FlashInfer overlay, not on this tree.
* SGLANG_SWIZZLE_ON_DEVICE: A05 opt-in that built the NVFP4 block-scale
  swizzle on the scale's GPU instead of on the CPU followed by .cuda(). U2's
  upstream swizzle_blockscale always pads and permutes on scale.device, which
  is the A05 on-device path (a pure pad + permute, so bytes are identical).
"""

import re
import unittest
from pathlib import Path

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"


class TestU2SubsumedFlags(unittest.TestCase):
    def test_qsa_row_metadata_always_page_parallel(self):
        text = (SRT / "layers" / "attention" / "qsa" / "graph_metadata.py").read_text()
        self.assertIn(
            "_qsa_graph_row_metadata_kernel[(num_rows, triton.cdiv(max_pages, 128))](",
            text,
        )
        self.assertIn("idx = tl.program_id(1) * PAGE_BLOCK + offs", text)
        # The A05 helper survives but every launch is already page-parallel.
        self.assertEqual(text.count("_page_parallel_enabled("), 1)

    def test_pack_groups_not_a_python_flag(self):
        # Docstring mentions are fine; no Python code may read or set it.
        pattern = re.compile(r"environ[^\n]*FLASHINFER_MOE_PACK_GROUPS")
        for path in SRT.rglob("*.py"):
            self.assertIsNone(pattern.search(path.read_text()), str(path))

    def test_swizzle_blockscale_always_on_device(self):
        text = (SRT / "layers" / "quantization" / "utils.py").read_text()
        body = text.split("def swizzle_blockscale(", 1)[1].split("\ndef ", 1)[0]
        self.assertRegex(
            body,
            r"padded_scale = torch\.zeros\(\s*\(B, M_padded, K_padded\), "
            r"dtype=scale\.dtype, device=scale\.device\s*\)",
        )
        self.assertNotIn(".cuda()", body)
        self.assertNotIn("SGLANG_SWIZZLE_ON_DEVICE", text)


if __name__ == "__main__":
    unittest.main()
