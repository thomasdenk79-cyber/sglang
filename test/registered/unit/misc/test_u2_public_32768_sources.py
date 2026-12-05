"""CPU provenance gate for tokenmaps/public_32768.sources.json (U2-A09 COPY row).

Pins the self-describing provenance contract: the declared file exists with
the declared hash, size and row count, and the declared subset relation to
the wide map matches the real files.
"""

import hashlib
import json
import unittest
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_ROOT = Path(__file__).resolve().parents[4]
_SOURCES = _ROOT / "tokenmaps" / "public_32768.sources.json"


class TestU2Public32768Sources(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(_SOURCES.read_text())

    def test_provenance_fields_declared(self):
        for key in ("map", "tokenizer", "build", "sources"):
            self.assertIn(key, self.doc)
        for key in ("path", "bytes", "sha256", "rows", "format", "subset_of"):
            self.assertIn(key, self.doc["map"])
        self.assertTrue(self.doc["tokenizer"])
        self.assertTrue(self.doc["sources"])

    def test_declared_hashes_match_the_real_files(self):
        entry = self.doc["map"]
        path = _ROOT / entry["path"]
        raw = path.read_bytes()
        self.assertEqual(len(raw), entry["bytes"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"])
        tokens = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(len(tokens), entry["rows"])
        wide = _ROOT / entry["subset_of"]["path"]
        self.assertEqual(
            hashlib.sha256(wide.read_bytes()).hexdigest(),
            entry["subset_of"]["sha256"],
        )


if __name__ == "__main__":
    unittest.main()
