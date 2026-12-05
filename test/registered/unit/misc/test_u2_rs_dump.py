"""CPU smoke for the U2-A09 post-verify RS dump writer (COPY row, NEW-TEST-REQUIRED).

Feeds one synthetic record through record_verify() and pins the chunk file and
payload that flush() writes, without any server involvement.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.speculative import rs_dump
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestU2RsDumpSmoke(unittest.TestCase):
    def test_record_and_flush_write_one_chunk(self):
        req = SimpleNamespace(rid="r-0", origin_input_ids=[1, 2, 3])
        rows, vocab = 1, 8
        with tempfile.TemporaryDirectory() as tmp:
            rs_dump.record_verify(
                directory=tmp,
                reqs=[req],
                candidates=torch.zeros(rows, 2, dtype=torch.int64),
                target_probs=torch.zeros(rows, 2, vocab),
                target_index=torch.zeros(rows, 2, dtype=torch.int64),
                draft_support_probs=torch.zeros(rows, 2, vocab),
                draft_support_tokens=torch.zeros(rows, 2, dtype=torch.int64),
                accept_len=torch.ones(rows, dtype=torch.int32),
                temperatures=torch.ones(rows),
                top_ks=torch.ones(rows, dtype=torch.int32),
                top_ps=torch.ones(rows),
                min_ps=torch.zeros(rows),
            )
            rs_dump.flush()
            files = sorted(Path(tmp).glob("rs-dump-*.pt"))
            self.assertEqual(len(files), 1)
            records = torch.load(files[0], weights_only=False)
            self.assertEqual(records[0]["rid"], ["r-0"])
            self.assertEqual(records[0]["input_len"], [3])
            self.assertEqual(tuple(records[0]["candidates"].shape), (1, 2))
            self.assertEqual(records[0]["candidates"].dtype, torch.int32)


if __name__ == "__main__":
    unittest.main()
