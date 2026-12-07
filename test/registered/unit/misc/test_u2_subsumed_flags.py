"""Launcher flags that intentionally have no Python reader in U2.

* SGLANG_QSA_META_PAGE_PARALLEL: A05 opt-in that split the QSA page-table
  build over program_id(1). U2's rewritten graph_metadata.py always launches
  the row metadata kernel page-parallel, so the flag is subsumed (output is the
  same page table; only the serial variant is gone).
* FLASHINFER_MOE_PACK_GROUPS: read by the patched FlashInfer CUTLASS MoE csrc
  (moePackGroupsEnabled), not by SGLang Python. It packs the expert group list
  for the prologue search; routes are not dropped, so it is exact. Parity
  depends on the FlashInfer overlay, not on this tree.
"""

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
        self.assertNotIn("PAGE_PARALLEL", text)

    def test_pack_groups_not_a_python_flag(self):
        for path in SRT.rglob("*.py"):
            self.assertNotIn("FLASHINFER_MOE_PACK_GROUPS", path.read_text(), str(path))


if __name__ == "__main__":
    unittest.main()
