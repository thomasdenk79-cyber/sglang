"""Wiring gate for the PLE early memfd chunking.

SGLANG_PLE_EARLY_POPULATE_CHUNK_MB / SGLANG_PLE_EARLY_REGISTER_CHUNK_MB:
A05 populated and cudaHostRegistered the early-read PLE memfd in pieces so
the target load's main thread could take the mmap_lock in between. U2 lost
the reader. Both default to 0 here (no populate, one register: the stock U2
path). Static checks only, no torch import.
"""

import unittest
from pathlib import Path

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"


class TestU2PleEarlyChunksWiring(unittest.TestCase):
    def setUp(self):
        text = (SRT / "mem_cache" / "pool_host" / "common.py").read_text()
        self.text = text
        self.memfd = text.split("def alloc_registered_memfd(", 1)[1].split(
            "\ndef ", 1
        )[0]

    def test_memfd_reads_both_flags(self):
        self.assertIn(
            '_ple_chunk_bytes("SGLANG_PLE_EARLY_POPULATE_CHUNK_MB", 0, mmap.PAGESIZE)',
            self.memfd,
        )
        self.assertIn(
            '_ple_chunk_bytes("SGLANG_PLE_EARLY_REGISTER_CHUNK_MB", 0, mmap.PAGESIZE)',
            self.memfd,
        )

    def test_stock_fallback_is_one_register(self):
        self.assertIn(
            "if register_chunk <= 0 or register_chunk >= n_bytes:\n"
            "        tensor = _registered_tensor_from_mapping(",
            self.memfd,
        )
        self.assertIn("if populate_chunk > 0 and", self.memfd)

    def test_pieces_registered_and_released(self):
        self.assertIn("_register_in_pieces(buffer, n_bytes, register_chunk", self.memfd)
        self.assertIn("_release_registered_pieces, regions, cuda_device", self.memfd)
        self.assertIn("def _register_in_pieces(", self.text)
        self.assertIn("def _release_registered_pieces(", self.text)

    def test_early_reader_calls_memfd_alloc(self):
        text = (SRT / "model_loader" / "ple_early.py").read_text()
        self.assertIn("alloc_registered_memfd(", text)


if __name__ == "__main__":
    unittest.main()
