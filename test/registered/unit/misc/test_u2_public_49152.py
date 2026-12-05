"""CPU data gate for tokenmaps/public_49152.pt (U2-A09 COPY row, NEW-TEST-REQUIRED).

Wide recur-head token map: the serve launcher's default TOKEN_MAP. Pins the
content contract (strictly increasing ids, row count) and hash/byte
consistency with its sources.json.
"""

import hashlib
import json
import unittest
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_ROOT = Path(__file__).resolve().parents[4]
_MAP = _ROOT / "tokenmaps" / "public_49152.pt"


class TestU2Public49152(unittest.TestCase):
    def test_map_is_strictly_increasing_int_ids(self):
        tokens = torch.load(_MAP, map_location="cpu", weights_only=True)
        self.assertIsInstance(tokens, list)
        self.assertEqual(len(tokens), 49152)
        self.assertTrue(all(isinstance(t, int) for t in tokens))
        self.assertTrue(all(b > a for a, b in zip(tokens, tokens[1:])))
        self.assertEqual(tokens[0], 0)
        self.assertEqual(tokens[-1], 248076)

    def test_map_matches_sources_json(self):
        sources = json.loads(
            (_ROOT / "tokenmaps" / "public_49152.sources.json").read_text()
        )
        raw = _MAP.read_bytes()
        self.assertEqual(len(raw), sources["map"]["bytes"])
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(), sources["map"]["sha256"]
        )
        self.assertEqual(sources["map"]["rows"], 49152)


if __name__ == "__main__":
    unittest.main()
