"""QSA NVFP4 Cake decode reusing one caller workspace across row counts (SM120, GPU).

The Cake fused form keeps its merge counters in the caller workspace; a call with
fewer rows writes its partials over a wider call's counter slot. With the staged
counter fix every call must produce exactly the output of the same call on a fresh,
zeroed workspace, eagerly and under CUDA-graph replay. Without it the wider call
launches on stale counters and traps in the merge handshake (CUDA error 719).

Runs against the package named by SGLANG_QSA_CAKE_PATH through SGLang's fail-closed
loader. SGLANG_TEST_REQUIRE_SM120=1 turns the SM120 skip into a failure.
"""

import os
import unittest

import torch

from sglang.srt.layers.attention.qsa import cake_decode
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

Q_HEADS, KV_HEADS, HALF, SF_COLS = 32, 2, 128, 16
TOPK, SEQ_LEN = 2048, 4096
ROW_CANDIDATES = (40, 32, 64, 16, 8)

_ON_SM120 = torch.cuda.is_available() and get_device_sm() == 120
_REQUIRE_SM120 = os.environ.get("SGLANG_TEST_REQUIRE_SM120", "0") == "1"


def _pool(rows_max, gen):
    slots = rows_max * SEQ_LEN
    k = torch.randint(0, 256, (slots, KV_HEADS, HALF), dtype=torch.uint8, generator=gen)
    v = torch.randint(0, 256, (slots, KV_HEADS, HALF), dtype=torch.uint8, generator=gen)
    # E4M3 bytes 0x28..0x47 are the normal values 0.125 .. 3.75.
    k_sf = torch.randint(0x28, 0x48, (slots, KV_HEADS, SF_COLS), dtype=torch.uint8, generator=gen)
    v_sf = torch.randint(0x28, 0x48, (slots, KV_HEADS, SF_COLS), dtype=torch.uint8, generator=gen)
    perm = torch.randperm(slots, generator=gen).to(torch.int32).view(rows_max, SEQ_LEN)
    return [t.cuda() for t in (k, v, k_sf, v_sf, perm)]


def _call_inputs(rows, gen):
    q = (torch.randn(rows, Q_HEADS, 2 * HALF, generator=gen) * 0.5).to(torch.bfloat16)
    topk = torch.stack([torch.randperm(SEQ_LEN, generator=gen)[:TOPK] for _ in range(rows)])
    return q.cuda(), topk.to(torch.int32).cuda()


@unittest.skipIf(not _ON_SM120 and not _REQUIRE_SM120, "Cake QSA NVFP4 AOT build is sm_120a")
class TestQsaCakeWorkspaceReplay(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not _ON_SM120:
            raise RuntimeError("SGLANG_TEST_REQUIRE_SM120=1 but no SM120 GPU is visible")
        cls.cake = cake_decode.require_cake(torch.device("cuda"))
        cls.identity = cake_decode.loaded_identity()
        print(f"cake backend under test: {cls.identity}")

    def setUp(self):
        gen = torch.Generator().manual_seed(1234)
        rows_max = max(ROW_CANDIDATES)
        self.k, self.v, self.k_sf, self.v_sf, self.req_to_token = _pool(rows_max, gen)
        self.seq_lens = torch.full((rows_max,), SEQ_LEN, dtype=torch.int32, device="cuda")
        self.row_req = torch.arange(rows_max, dtype=torch.int32, device="cuda")
        self.inputs = {rows: _call_inputs(rows, gen) for rows in ROW_CANDIDATES}
        self.capacity = rows_max
        self.ws_bytes = cake_decode.workspace_bytes(self.capacity, Q_HEADS, KV_HEADS, TOPK)
        self.gate = torch.full(
            (self.capacity, Q_HEADS, 2 * HALF), cake_decode.GATE_OPEN,
            dtype=torch.bfloat16, device="cuda",
        )
        self.sel = torch.empty(self.capacity, TOPK + 1, dtype=torch.int32, device="cuda")

    def _plan(self, rows):
        tiles = -(-TOPK // int(self.cake.TILE_TOKENS))
        splits, fused, _ = self.cake._resolve(
            rows, KV_HEADS, Q_HEADS, tiles, torch.cuda.current_device(), False
        )
        return splits, fused

    def _aliasing_pair(self):
        """(wide, narrow): wide is fused and split; narrow's partials overlap wide's counters."""
        for wide in ROW_CANDIDATES:
            splits_w, fused_w = self._plan(wide)
            if not (fused_w and splits_w > 1):
                continue
            counters_end = self.cake._layout(wide, Q_HEADS, KV_HEADS, splits_w)[0][1]
            for narrow in ROW_CANDIDATES:
                if narrow >= wide:
                    continue
                splits_n, _ = self._plan(narrow)
                if splits_n > 1 and self.cake._layout(narrow, Q_HEADS, KV_HEADS, splits_n)[1][0] < counters_end:
                    return wide, narrow
        plans = {rows: self._plan(rows) for rows in ROW_CANDIDATES}
        self.fail(f"no aliasing (wide fused, narrow split) pair among {plans}; test would be vacuous")

    def _decode(self, rows, workspace, out=None):
        q, topk = self.inputs[rows]
        selection = cake_decode.prepare_selection(topk, self.seq_lens, self.sel[:, : TOPK + 1])
        return cake_decode.cake_nvfp4_decode(
            q, self.k, self.v, self.k_sf, self.v_sf, 1.0, 1.0,
            self.req_to_token, self.row_req[:rows].contiguous(), selection, self.gate,
            out=out, workspace=workspace,
        )

    def _fresh(self, rows):
        out = self._decode(rows, torch.zeros(self.ws_bytes, dtype=torch.uint8, device="cuda"))
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(out.float()).all().item(), f"rows={rows} not finite")
        return out.clone()

    def _assert_same(self, ref, got, msg):
        neq = int((ref.view(torch.int16) != got.view(torch.int16)).sum())
        self.assertEqual(neq, 0, f"{msg}: {neq}/{ref.numel()} elements differ")

    def test_eager_reuse_matches_fresh_workspace(self):
        wide, narrow = self._aliasing_pair()
        ref = {rows: self._fresh(rows) for rows in (wide, narrow)}
        ws = torch.zeros(self.ws_bytes, dtype=torch.uint8, device="cuda")
        for step, rows in enumerate((wide, narrow, wide, narrow, wide, wide)):
            got = self._decode(rows, ws)
            torch.cuda.synchronize()
            self._assert_same(ref[rows], got, f"eager step {step} rows={rows}")

    def test_graph_replay_reuse_matches_fresh_workspace(self):
        wide, narrow = self._aliasing_pair()
        ref = {rows: self._fresh(rows) for rows in (wide, narrow)}
        ws = torch.zeros(self.ws_bytes, dtype=torch.uint8, device="cuda")
        outs, graphs = {}, {}
        for rows in (wide, narrow):
            outs[rows] = torch.empty_like(self.inputs[rows][0])
            self._decode(rows, ws, out=outs[rows])  # warm the plan outside capture
        torch.cuda.synchronize()
        for rows in (wide, narrow):
            graphs[rows] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[rows]):
                self._decode(rows, ws, out=outs[rows])
        for step, rows in enumerate((wide, narrow, wide, narrow, wide)):
            outs[rows].fill_(float("nan"))
            graphs[rows].replay()
            torch.cuda.synchronize()
            self._assert_same(ref[rows], outs[rows], f"replay step {step} rows={rows}")


if __name__ == "__main__":
    unittest.main()
