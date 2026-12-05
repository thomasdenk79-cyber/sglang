"""CPU data gate for tokenmaps/public_32768.pt (U2-A09 COPY row, NEW-TEST-REQUIRED).

The recur-head token map is a plain torch-saved, strictly increasing list of
token ids consumed by the serve launcher; this gate pins its content contract
and its cross-file consistency (hash/bytes vs its sources.json, subset of the
49152 map).
"""

import hashlib
import json
import unittest
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_ROOT = Path(__file__).resolve().parents[4]
_MAP = _ROOT / "tokenmaps" / "public_32768.pt"
_OTHER = _ROOT / "tokenmaps" / "public_49152.pt"


class TestU2Public32768(unittest.TestCase):
    def test_map_is_strictly_increasing_int_ids(self):
        tokens = torch.load(_MAP, map_location="cpu", weights_only=True)
        self.assertIsInstance(tokens, list)
        self.assertEqual(len(tokens), 32768)
        self.assertTrue(all(isinstance(t, int) for t in tokens))
        self.assertTrue(all(b > a for a, b in zip(tokens, tokens[1:])))
        self.assertEqual(tokens[0], 0)
        self.assertEqual(tokens[-1], 248076)

    def test_map_matches_sources_json_and_is_subset_of_wide_map(self):
        sources = json.loads(
            (_ROOT / "tokenmaps" / "public_32768.sources.json").read_text()
        )
        raw = _MAP.read_bytes()
        self.assertEqual(len(raw), sources["map"]["bytes"])
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(), sources["map"]["sha256"]
        )
        narrow = set(torch.load(_MAP, map_location="cpu", weights_only=True))
        wide = set(torch.load(_OTHER, map_location="cpu", weights_only=True))
        self.assertTrue(narrow.issubset(wide))


if __name__ == "__main__":
    unittest.main()
