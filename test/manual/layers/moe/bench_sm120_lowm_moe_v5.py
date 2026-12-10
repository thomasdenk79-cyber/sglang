# SPDX-License-Identifier: Apache-2.0
"""Stock-oracle benchmark for the opt-in SM120 low-M MoE candidates.

The stock arm executes the deployed SGLang ``_run_flashinfer_cutlass`` path.
Activation NVFP4 quantization is included; prepared routes and weights are
shared with the custom arm. LOWM routing remains disabled for the stock arm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

E, H, I, TOPK = 512, 2560, 640, 10
MS = (1, 2, 4, 8, 16, 32, 52, 64)
VARIANTS = ("v2", "persistent", "v3")
CHECKSUM_KEYS = {
    "x", "ids", "weights", "w13", "sf13", "w2", "sf2",
    "g1", "g2", "a1", "a2",
}
CONFIG_KEYS = {
    "mode", "route", "prune_tau", "v3_variant", "warmup", "rounds",
    "iterations", "l2_bytes", "l2_flush_bytes", "persistent_ctas",
    "stock_quantize", "stock_runner", "lowm_enabled",
    "stock_samples_us", "stock_cv", "custom_samples_us", "custom_cv",
}
ROW_KEYS = {
    "m",
    "variant",
    "execution",
    "l2_policy",
    "pdl",
    "stock_ms",
    "custom_ms",
    "ratio",
    "comparison_class",
    "stock_arithmetic",
    "custom_arithmetic",
    "max_rel",
    "norm_rel",
    "max_abs",
    "cosine",
    "config",
    "checksums",
}


def _swizzle_128x4(scales: torch.Tensor) -> torch.Tensor:
    experts, rows, blocks = scales.shape
    return (
        scales.view(experts, rows // 128, 4, 32, blocks // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .view(experts, rows, blocks)
    )


def _unswizzle_128x4(scales: torch.Tensor) -> torch.Tensor:
    rows, blocks = scales.shape
    return (
        scales.view(rows // 128, 128, blocks)
        .view(rows // 128, blocks // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(rows, blocks)
    )


def _tensor_checksum(tensor: torch.Tensor, name: str = "") -> str:
    digest = hashlib.sha256(name.encode())
    raw = tensor.detach().contiguous().view(torch.uint8).flatten()
    for start in range(0, raw.numel(), 8 * 1024 * 1024):
        digest.update(raw[start : start + 8 * 1024 * 1024].cpu().numpy().tobytes())
    return digest.hexdigest()


def _checksums(bundle: dict[str, Any]) -> dict[str, str]:
    return {name: _tensor_checksum(tensor, name) for name, tensor in bundle.items()}


def _validate_row(row: dict[str, Any]) -> None:
    missing = ROW_KEYS.difference(row)
    extra = set(row).difference(ROW_KEYS)
    if missing or extra:
        raise ValueError(
            f"benchmark row keys differ: missing={sorted(missing)} extra={sorted(extra)}"
        )
    if row["m"] not in MS:
        raise ValueError(f"unexpected M={row['m']}")
    if row["variant"] not in (*VARIANTS, "stock"):
        raise ValueError(f"unexpected variant={row['variant']}")
    if row["execution"] not in ("eager", "graph"):
        raise ValueError(f"unexpected execution={row['execution']}")
    if row["l2_policy"] not in ("warm", "evict"):
        raise ValueError(f"unexpected l2_policy={row['l2_policy']}")
    if row["comparison_class"] not in (
        "same-arithmetic", "different-arithmetic", "stock-only"
    ):
        raise ValueError(f"unexpected comparison_class={row['comparison_class']}")
    expected_custom = (
        None if row["variant"] == "stock"
        else "fp4xfp4" if row["variant"] == "v3"
        else "w4a16"
    )
    if row["custom_arithmetic"] != expected_custom:
        raise ValueError("custom arithmetic does not match variant")
    expected_class = "same-arithmetic" if expected_custom == "fp4xfp4" else (
        "different-arithmetic" if expected_custom is not None else "stock-only"
    )
    if row["comparison_class"] != expected_class:
        raise ValueError("comparison_class is inconsistent with arithmetic")
    if row["stock_arithmetic"] != "fp4xfp4":
        raise ValueError("stock arithmetic must be fp4xfp4")
    if set(row["checksums"]) != CHECKSUM_KEYS:
        raise ValueError(f"checksums must contain exactly {sorted(CHECKSUM_KEYS)}")
    for name, value in row["checksums"].items():
        if (
            not isinstance(name, str)
            or not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise ValueError("checksums must map names to lowercase sha256 strings")
    config = row["config"]
    if set(config) != CONFIG_KEYS:
        raise ValueError(
            f"config keys differ: missing={sorted(CONFIG_KEYS - set(config))} "
            f"extra={sorted(set(config) - CONFIG_KEYS)}"
        )
    mode = config.get("mode")
    if mode not in ("stock", "custom", "both"):
        raise ValueError("config.mode is invalid")
    expected = {
        "stock": (True, False),
        "custom": (False, True),
        "both": (True, True),
    }[mode]
    timing = (row["stock_ms"] is not None, row["custom_ms"] is not None)
    samples = (
        config["stock_samples_us"] is not None,
        config["custom_samples_us"] is not None,
    )
    if timing != expected or samples != expected:
        raise ValueError("mode/timing/sample presence is inconsistent")
    if mode == "stock" and row["variant"] != "stock":
        raise ValueError("stock mode requires stock variant")
    if mode == "custom" and row["variant"] == "stock":
        raise ValueError("custom mode requires custom variant")
    if config.get("prune_tau") != 0.0:
        raise ValueError("stock/custom comparison requires prune_tau=0")
    if row["config"].get("lowm_enabled") is not False:
        raise ValueError("stock comparison requires LOWM disabled")
    for key in ("stock_ms", "custom_ms", "ratio"):
        value = row[key]
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{key} must be finite and positive")
    for side in ("stock", "custom"):
        cv = row["config"].get(f"{side}_cv")
        samples = row["config"].get(f"{side}_samples_us")
        if cv is not None and (not math.isfinite(cv) or cv < 0):
            raise ValueError(f"{side}_cv must be finite and non-negative")
        if samples is not None and (
            not isinstance(samples, list)
            or any(not math.isfinite(v) or v <= 0 for v in samples)
        ):
            raise ValueError(f"{side}_samples_us must contain finite positives")
    if row["max_rel"] is not None and (row["max_rel"] < 0 or not math.isfinite(row["max_rel"])):
        raise ValueError("max_rel must be finite and non-negative")
    for key in ("norm_rel", "max_abs"):
        value = row[key]
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{key} must be finite and non-negative")
    if row["cosine"] is not None and not math.isfinite(row["cosine"]):
        raise ValueError("cosine must be finite")


def _make_result_row(
    *,
    m: int,
    variant: str,
    execution: str,
    l2_policy: str,
    pdl: bool,
    stock: dict[str, Any] | None,
    custom: dict[str, Any] | None,
    stock_out: torch.Tensor | None,
    custom_out: torch.Tensor | None,
    config: dict[str, Any],
    checksums: dict[str, str],
) -> dict[str, Any]:
    stock_ms = stock["median_ms"] if stock else None
    custom_ms = custom["median_ms"] if custom else None
    cosine = max_rel = norm_rel = max_abs = None
    if stock_out is not None and custom_out is not None:
        actual = custom_out.float().flatten()
        reference = stock_out.float().flatten()
        cosine = float(F.cosine_similarity(actual[None], reference[None]).item())
        delta = (actual - reference).abs()
        denominator = reference.abs().clamp_min(1e-12)
        max_rel = float((delta / denominator).max().item())
        max_abs = float(delta.max().item())
        norm_rel = float((delta.norm() / reference.norm().clamp_min(1e-12)).item())
    mode = config.get("mode", "both")
    if mode == "stock" and custom is not None:
        raise ValueError("stock mode cannot contain custom timing")
    if mode == "custom" and stock is not None:
        raise ValueError("custom mode cannot contain stock timing")
    custom_arithmetic = (
        None if variant == "stock"
        else "fp4xfp4" if variant == "v3"
        else "w4a16"
    )
    row = {
        "m": m,
        "variant": variant,
        "execution": execution,
        "l2_policy": l2_policy,
        "pdl": bool(pdl),
        "stock_ms": stock_ms,
        "custom_ms": custom_ms,
        "ratio": custom_ms / stock_ms if stock_ms and custom_ms else None,
        "comparison_class": (
            "stock-only" if custom_arithmetic is None
            else "same-arithmetic" if custom_arithmetic == "fp4xfp4"
            else "different-arithmetic"
        ),
        "stock_arithmetic": "fp4xfp4",
        "custom_arithmetic": custom_arithmetic,
        "max_rel": max_rel,
        "norm_rel": norm_rel,
        "max_abs": max_abs,
        "cosine": cosine,
        "config": {
            **config,
            "stock_samples_us": stock.get("samples_us") if stock else None,
            "stock_cv": stock.get("cv") if stock else None,
            "custom_samples_us": custom.get("samples_us") if custom else None,
            "custom_cv": custom.get("cv") if custom else None,
        },
        "checksums": checksums,
    }
    _validate_row(row)
    return row


def _stock_quant_scales(prepared: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """Adapt shared global scales to FlashInfer's scalar-or-per-expert ABI."""
    return [
        prepared["a1"].reshape(()),
        prepared["sf13"],
        prepared["g1"],
        prepared["a2"].reshape(()),
        prepared["sf2"],
        prepared["g2"],
    ]


def _stock_step(
    *,
    quantize: Callable[..., Any],
    run_flashinfer: Callable[..., torch.Tensor],
    dispatch_cls: Callable[..., Any],
    topk_cls: Callable[..., Any],
    x: torch.Tensor,
    ids: torch.Tensor,
    route_weights: torch.Tensor,
    quant_info: Any,
    runner_config: Any,
    output: torch.Tensor,
) -> torch.Tensor:
    quantized, input_sf = quantize(x, global_scale=quant_info.quant_scales[0])
    dispatch = dispatch_cls(
        hidden_states=quantized,
        hidden_states_scale=input_sf,
        topk_output=topk_cls(
            topk_weights=route_weights,
            topk_ids=ids,
            router_logits=None,
        ),
    )
    return run_flashinfer(
        dispatch_output=dispatch,
        quant_info=quant_info,
        runner_config=runner_config,
        output=output,
        enable_alltoall=False,
    )


def _parse_choices(value: str, allowed: tuple[str, ...]) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(values).difference(allowed))
    if unknown:
        raise ValueError(f"unknown values {unknown}; expected one of {allowed}")
    return list(dict.fromkeys(values))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("stock", "custom", "both"), default="both")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--ms", default=",".join(map(str, MS)))
    parser.add_argument("--execution", choices=("eager", "graph", "both"), default="both")
    parser.add_argument("--l2-policy", choices=("warm", "evict", "both"), default="both")
    parser.add_argument("--pdl", choices=("off", "on", "both"), default="both")
    parser.add_argument("--route", choices=("uniform-512", "trace"), default="uniform-512")
    parser.add_argument("--route-trace", type=Path)
    parser.add_argument("--prune-tau", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--v3-variant", type=int, choices=(0, 2, 3), default=3)
    parser.add_argument("--seed", type=int, default=3100)
    parser.add_argument("--out", type=Path, default=Path("sm120_lowm_moe_stock_oracle.json"))
    parser.add_argument("--quant-diagnostic", action="store_true")
    args = parser.parse_args()
    args.variant_list = _parse_choices(args.variants, VARIANTS)
    args.m_list = [int(item) for item in args.ms.split(",") if item.strip()]
    if args.m_list != list(MS):
        unknown = sorted(set(args.m_list).difference(MS))
        if unknown:
            raise ValueError(f"unsupported M values: {unknown}")
        args.m_list = sorted(set(args.m_list), key=MS.index)
    if args.prune_tau < 0:
        raise ValueError("--prune-tau must be non-negative")
    if args.route == "trace" and args.route_trace is None:
        raise ValueError("--route trace requires --route-trace")
    if args.warmup < 0 or args.rounds < 1 or args.iterations < 1:
        raise ValueError("warmup, rounds, and iterations must be positive")
    return args


def _load_routes(
    path: Path | None, route: str, m: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if route == "uniform-512":
        gen = torch.Generator(device="cuda").manual_seed(seed + m)
        ids = torch.stack(
            [
                torch.randperm(E, device="cuda", generator=gen)[:TOPK]
                for _ in range(m)
            ]
        )
        route_weights = torch.softmax(
            torch.randn((m, TOPK), device="cuda", generator=gen, dtype=torch.float32), dim=-1
        )
        return ids.to(torch.int32).contiguous(), route_weights.contiguous()
    assert path is not None
    payload = json.loads(path.read_text())
    rows = payload.get("rows", payload if isinstance(payload, list) else None)
    if rows is None:
        raise ValueError(f"route trace {path} needs a 'rows' list")
    selected = [row for row in rows if int(row.get("m", 0)) == m]
    if len(selected) != 1:
        raise ValueError(f"route trace {path} needs exactly one row for M={m}")
    row = selected[0]
    ids = torch.tensor(row["topk_ids"], dtype=torch.int32, device="cuda")
    route_weights = torch.tensor(row["topk_weights"], dtype=torch.float32, device="cuda")
    if tuple(ids.shape) != (m, TOPK) or tuple(route_weights.shape) != (m, TOPK):
        raise ValueError(f"route trace shapes do not match M={m}, topk={TOPK}")
    if bool((ids < 0).any().item()) or bool((ids >= E).any().item()):
        raise ValueError("trace expert ids are outside [0, 512)")
    return ids.contiguous(), route_weights.contiguous()


def _prepare_weights(seed: int, device: torch.device) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    # uint8 nibbles and positive E4M3 scales are valid synthetic FP4 weights.
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device, generator=gen)
    sf13 = (
        0.25 + torch.rand((E, 2 * I, H // 16), device=device, generator=gen)
    ).to(torch.float8_e4m3fn)
    sf2 = (0.25 + torch.rand((E, H, I // 16), device=device, generator=gen)).to(
        torch.float8_e4m3fn
    )
    sf13 = _swizzle_128x4(sf13.view(torch.uint8)).view(torch.float8_e4m3fn)
    sf2 = _swizzle_128x4(sf2.view(torch.uint8)).view(torch.float8_e4m3fn)
    return {
        "w13": w13,
        "w2": w2,
        "sf13": sf13,
        "sf2": sf2,
        "g1": torch.full((E,), 0.02, dtype=torch.float32, device=device),
        "g2": torch.full((E,), 0.02, dtype=torch.float32, device=device),
        "a1": torch.tensor([0.5], dtype=torch.float32, device=device),
        "a2": torch.tensor([0.5], dtype=torch.float32, device=device),
    }


def _custom_step(
    ext,
    ws,
    bundle,
    output,
    variant: str,
    pdl: bool,
    tau: float,
    v3_variant: int,
    ctas: int,
) -> None:
    x, ids, weights = bundle["x"], bundle["ids"], bundle["weights"]
    common = (
        x,
        ids,
        weights,
        bundle["w13"],
        bundle["sf13"],
        bundle["g1"],
        bundle["a1"],
        bundle["w2"],
        bundle["sf2"],
        bundle["g2"],
        bundle["a2"],
        output,
        ws["ws_int"],
        ws["ws_w"],
        ws["ws_act"],
    )
    if variant == "v2":
        ext.forward(
            *common,
            ws["ws_f32_out"],
            None,
            None,
            tau,
            1,
            2,
            128,
            0,
            2,
            pdl,
            False,
        )
    elif variant == "persistent":
        ext.forward_persistent(
            *common,
            ws["ws_f32_out"],
            ws["ws_barrier"],
            None,
            None,
            tau,
            1,
            2,
            128,
            ctas,
            False,
            False,
        )
    elif variant == "v3":
        ext.forward_v3(
            *common,
            ws["ws_act_fp4"],
            ws["ws_act_sf"],
            ws["ws_x_fp4"],
            ws["ws_x_sf"],
            ws["ws_x_inv_gs"],
            ws["ws_f32_out"],
            None,
            None,
            tau,
            1,
            2,
            128,
            v3_variant,
            pdl,
            False,
        )
    else:
        raise ValueError(f"unknown custom variant {variant}")


def _capture(call: Callable[[], Any]) -> Callable[[], None]:
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()

    def replay() -> None:
        graph.replay()

    return replay


def _flush_l2(buffer: torch.Tensor) -> None:
    buffer.zero_()
    buffer.add_(1.0)


def _timing_stats(
    call: Callable[[], Any],
    *,
    warmup: int,
    rounds: int,
    iterations: int,
    execution: str,
    l2_buffer: torch.Tensor | None,
) -> dict[str, Any]:
    timed = _capture(call) if execution == "graph" else call
    with torch.inference_mode():
        for _ in range(warmup):
            timed()
        torch.cuda.synchronize()
        samples = []
        for _ in range(rounds):
            round_samples = []
            for _ in range(iterations):
                if l2_buffer is not None:
                    _flush_l2(l2_buffer)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                timed()
                end.record()
                torch.cuda.synchronize()
                round_samples.append(start.elapsed_time(end))
            samples.extend(round_samples)
    mean = statistics.fmean(samples)
    return {
        "median_ms": statistics.median(samples),
        "samples_us": [round(value * 1000.0, 3) for value in samples],
        "cv": statistics.pstdev(samples) / mean if mean else None,
    }


def _eligible(variant: str, m: int) -> bool:
    return variant == "v2" or (variant == "persistent" and m <= 8) or (variant == "v3" and m >= 16)


@contextmanager
def _standalone_stock_tune(fc):
    """Supply deployed decode tune shapes without requiring a live ServerArgs publish."""
    original = fc._cutlass_moe_tune_max_num_tokens
    fc._cutlass_moe_tune_max_num_tokens = lambda m: 1 << max(0, (int(m) - 1).bit_length())
    try:
        yield
    finally:
        fc._cutlass_moe_tune_max_num_tokens = original


def main() -> None:
    args = _parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (12, 0):
        raise SystemExit("SM120 CUDA device required")

    original_lowm = os.environ.get("SGLANG_SM120_LOWM_MOE")
    original_donor = os.environ.get("SGLANG_DONOR_SM120_SWIGLU")
    original_prune = os.environ.get("SGLANG_MOE_PRUNE_SINGLETON_TAU")
    os.environ["SGLANG_SM120_LOWM_MOE"] = "0"
    os.environ["SGLANG_DONOR_SM120_SWIGLU"] = "0"
    os.environ["SGLANG_MOE_PRUNE_SINGLETON_TAU"] = str(args.prune_tau)
    try:
        from sglang.srt.layers.moe import sm120_lowm_moe as moe
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as fc
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

        if fc._DONOR_SM120_SWIGLU:
            raise SystemExit("stock oracle requires donor SM120 SwiGLU disabled")
        if fc._VT_ENABLED:
            raise SystemExit("stock oracle requires verification-token routing disabled")
        if fp4_quantize is None:
            raise SystemExit("FlashInfer fp4_quantize is unavailable")
        ext = moe._load_ext() if args.mode != "stock" else None
        if args.mode != "stock" and ext is None:
            raise SystemExit("sm120_lowm_moe extension unavailable")

        class Placement(torch.nn.Module):
            moe_tp_size = moe_tp_rank = moe_ep_rank = 1
            moe_ep_size = 1

        placement = Placement()
        placement.moe_tp_rank = 0
        placement.moe_ep_rank = 0
        runner_config = MoeRunnerConfig(layer=placement)
        device = torch.device("cuda")
        workspace = moe._get_workspace(device) if ext is not None else None
        ctas = (
            moe._get_persistent_ctas(device, ext)
            if "persistent" in args.variant_list and ext
            else 1
        )
        prepared = _prepare_weights(args.seed, device)
        prepared_checksums = _checksums(prepared)
        l2_bytes = int(torch.cuda.get_device_properties(device).L2_cache_size)
        l2_buffer = torch.empty(max(l2_bytes * 2, 1) // 4, dtype=torch.float32, device=device)
        executions = ("eager", "graph") if args.execution == "both" else (args.execution,)
        l2_policies = ("warm", "evict") if args.l2_policy == "both" else (args.l2_policy,)
        pdls = (False, True) if args.pdl == "both" else (args.pdl == "on",)
        rows = []
        quant_diagnostics = []
        with _standalone_stock_tune(fc), torch.inference_mode():
            for m in args.m_list:
                gen = torch.Generator(device="cuda").manual_seed(args.seed + 10_000 + m)
                x = torch.randn((m, H), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
                ids, route_weights = _load_routes(
                    args.route_trace, args.route, m, args.seed + 20_000
                )
                stock_ids, stock_weights = ids.clone(), route_weights.clone()
                bundle = dict(prepared, x=x, ids=ids.clone(), weights=route_weights.clone())
                checksums = {
                    **prepared_checksums,
                    **_checksums({"x": x, "ids": ids, "weights": route_weights}),
                }
                quant_info = fc.FlashInferCutlassMoeQuantInfo(
                    quant_type="fp4",
                    w13_weight=prepared["w13"],
                    w2_weight=prepared["w2"],
                    quant_scales=_stock_quant_scales(prepared),
                )
                stock_output = torch.empty((m, H), dtype=torch.bfloat16, device=device)

                def stock_step() -> torch.Tensor:
                    return _stock_step(
                        quantize=fp4_quantize,
                        run_flashinfer=fc._run_flashinfer_cutlass,
                        dispatch_cls=StandardDispatchOutput,
                        topk_cls=StandardTopKOutput,
                        x=x,
                        ids=stock_ids,
                        route_weights=stock_weights,
                        quant_info=quant_info,
                        runner_config=runner_config,
                        output=stock_output,
                    )

                benchmark_variants = ("stock",) if args.mode == "stock" else args.variant_list
                for variant in benchmark_variants:
                    if variant != "stock" and not _eligible(variant, m):
                        continue
                    for execution in executions:
                        for policy in l2_policies:
                            variant_pdls = (False,) if variant == "stock" else pdls
                            for pdl in variant_pdls:
                                # Keep the resident-grid path PDL-off; do not
                                # claim an unsafe PDL-on measurement.
                                if variant == "persistent" and pdl:
                                    continue
                                custom_output = torch.empty_like(stock_output)

                                def custom_step() -> None:
                                    assert workspace is not None
                                    _custom_step(
                                        ext,
                                        workspace,
                                        bundle,
                                        custom_output,
                                        variant,
                                        pdl,
                                        args.prune_tau,
                                        args.v3_variant,
                                        ctas,
                                    )

                                if args.mode in ("stock", "both"):
                                    stock_step()
                                    torch.cuda.synchronize()
                                if args.mode in ("custom", "both"):
                                    custom_step()
                                    torch.cuda.synchronize()
                                if (
                                    args.quant_diagnostic
                                    and variant == "v3"
                                    and workspace is not None
                                ):
                                    ref_q, ref_sf = fp4_quantize(
                                        x, global_scale=prepared["a1"].reshape(())
                                    )
                                    custom_q = workspace["ws_x_fp4"][:m]
                                    custom_sf = workspace["ws_x_sf"][:m]
                                    ref_sf_linear = _unswizzle_128x4(ref_sf)[:m]
                                    q_mismatch = ref_q.ne(custom_q)
                                    sf_mismatch = ref_sf_linear.ne(custom_sf)
                                    diagnostic = {
                                        "m": m,
                                        "q_mismatch": int(q_mismatch.sum().item()),
                                        "q_elements": int(q_mismatch.numel()),
                                        "q_max_abs": int(
                                            (ref_q.to(torch.int16) - custom_q.to(torch.int16))
                                            .abs().max().item()
                                        ),
                                        "sf_mismatch": int(sf_mismatch.sum().item()),
                                        "sf_elements": int(sf_mismatch.numel()),
                                        "sf_max_abs": int(
                                            (ref_sf_linear.to(torch.int16) - custom_sf.to(torch.int16))
                                            .abs().max().item()
                                        ),
                                    }
                                    quant_diagnostics.append(diagnostic)
                                    print("quant-diagnostic " + json.dumps(diagnostic, sort_keys=True), flush=True)
                                stock_stats = (
                                    _timing_stats(
                                        stock_step,
                                        warmup=args.warmup,
                                        rounds=args.rounds,
                                        iterations=args.iterations,
                                        execution=execution,
                                        l2_buffer=l2_buffer if policy == "evict" else None,
                                    )
                                    if args.mode in ("stock", "both")
                                    else None
                                )
                                custom_stats = (
                                    _timing_stats(
                                        custom_step,
                                        warmup=args.warmup,
                                        rounds=args.rounds,
                                        iterations=args.iterations,
                                        execution=execution,
                                        l2_buffer=l2_buffer if policy == "evict" else None,
                                    )
                                    if args.mode in ("custom", "both")
                                    else None
                                )
                                row = _make_result_row(
                                    m=m,
                                    variant=variant,
                                    execution=execution,
                                    l2_policy=policy,
                                    pdl=pdl,
                                    stock=stock_stats,
                                    custom=custom_stats,
                                    stock_out=(
                                        stock_output
                                        if args.mode in ("stock", "both")
                                        else None
                                    ),
                                    custom_out=(
                                        custom_output
                                        if args.mode in ("custom", "both")
                                        else None
                                    ),
                                    config={
                                        "mode": args.mode,
                                        "route": args.route,
                                        "prune_tau": args.prune_tau,
                                        "v3_variant": args.v3_variant,
                                        "warmup": args.warmup,
                                        "rounds": args.rounds,
                                        "iterations": args.iterations,
                                        "l2_bytes": l2_bytes,
                                        "l2_flush_bytes": l2_bytes * 2,
                                        "persistent_ctas": ctas,
                                        "stock_quantize": "flashinfer.fp4_quantize",
                                        "stock_runner": "_run_flashinfer_cutlass/cutlass_fused_moe",
                                        "lowm_enabled": False,
                                    },
                                    checksums=checksums,
                                )
                                rows.append(row)
                                print(json.dumps(row, sort_keys=True), flush=True)
        result = {
            "schema": "sm120-lowm-moe-stock-oracle-v1",
            "device": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
            "rows": rows,
            "quant_diagnostics": quant_diagnostics,
            "defaults": {
                "ms": list(MS),
                "prune_tau": 0.0,
                "lowm_enabled": False,
                "route": "uniform-512",
                "l2_eviction": (
                    "overwrite 2x L2 before each timed call; warm keeps one "
                    "resident set"
                ),
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.out}")
    finally:
        if original_lowm is None:
            os.environ.pop("SGLANG_SM120_LOWM_MOE", None)
        else:
            os.environ["SGLANG_SM120_LOWM_MOE"] = original_lowm
        if original_donor is None:
            os.environ.pop("SGLANG_DONOR_SM120_SWIGLU", None)
        else:
            os.environ["SGLANG_DONOR_SM120_SWIGLU"] = original_donor
        if original_prune is None:
            os.environ.pop("SGLANG_MOE_PRUNE_SINGLETON_TAU", None)
        else:
            os.environ["SGLANG_MOE_PRUNE_SINGLETON_TAU"] = original_prune


if __name__ == "__main__":
    main()
