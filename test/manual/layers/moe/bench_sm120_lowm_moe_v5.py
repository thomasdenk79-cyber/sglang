# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark the opt-in SM120 low-M MoE v2, persistent, and v3 paths."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from test.srt.layers.test_sm120_lowm_moe_v5 import _make_inputs


def _time_ms(callable, warmup: int = 10, iterations: int = 50) -> float:
    for _ in range(warmup):
        callable()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        callable()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iterations


def main() -> None:
    from sglang.srt.layers.moe import sm120_lowm_moe as moe

    if torch.cuda.get_device_capability() < (12, 0):
        raise SystemExit("SM120 required")
    ext = moe._load_ext()
    if ext is None:
        raise SystemExit("sm120_lowm_moe extension unavailable")
    ws = moe._get_workspace(torch.device("cuda"))
    ctas = moe._get_persistent_ctas(torch.device("cuda"), ext)
    rows = []
    for m in (1, 4, 8, 16, 32, 52):
        args = _make_inputs(m, 900 + m)
        x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2 = args
        out = torch.empty_like(x)

        def run_v2() -> None:
            ext.forward(
                x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2,
                out, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                None, None, 0.08, 1, 2, 64, 0, 2, True, False,
            )

        v2_ms = _time_ms(run_v2)
        row = {"m": m, "v2_ms": v2_ms}
        if m <= 8:
            def run_persistent() -> None:
                ext.forward_persistent(
                    x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2,
                    out, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                    ws["ws_barrier"], None, None, 0.08, 1, 2, 64, ctas, True, False,
                )

            row["persistent_ms"] = _time_ms(run_persistent)
            row["persistent_ratio"] = row["persistent_ms"] / v2_ms
        if m >= 16:
            def run_v3() -> None:
                ext.forward_v3(
                    x, ids, weights, w13, sf13, g1, a1, w2, sf2, g2, a2,
                    out, ws["ws_int"], ws["ws_w"], ws["ws_act"],
                    ws["ws_act_fp4"], ws["ws_act_sf"], ws["ws_x_fp4"],
                    ws["ws_x_sf"], ws["ws_x_inv_gs"], ws["ws_f32_out"],
                    None, None, 0.08, 1, 2, 64, 0, True, False,
                )

            row["v3_ms"] = _time_ms(run_v3)
            row["v3_ratio"] = row["v3_ms"] / v2_ms
        rows.append(row)
        del args, x, ids, weights, w13, sf13, w2, sf2, out
        torch.cuda.empty_cache()
        print(json.dumps(row, sort_keys=True), flush=True)

    output = Path(os.environ.get("SM120_MOE_BENCH_OUT", "sm120_lowm_moe_v5_bench.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"device": torch.cuda.get_device_name(), "rows": rows}, indent=2) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
