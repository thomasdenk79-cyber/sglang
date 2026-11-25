#!/usr/bin/env python3
"""CPU-only static validation for the R01 G-DENSE port.

Parses source with `ast`; it never imports torch, flashinfer or sglang and does
not touch a GPU. Run from any directory inside the worktree.
"""

from __future__ import annotations

import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
DENSE = ROOT / "python/sglang/srt/layers/quantization/nvfp4_dense.py"
GEMV = ROOT / "python/sglang/srt/layers/quantization/w4a16_nvfp4_gemv.py"
PDL = ROOT / "python/sglang/kernels/triton_pdl.py"
FP8 = ROOT / "python/sglang/srt/layers/quantization/fp8.py"
Q35 = ROOT / "python/sglang/srt/models/qwen3_5.py"

failures: list[str] = []


def check(label: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'}: {label}")
    if not ok:
        failures.append(label)


def tree(path: pathlib.Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def source(path: pathlib.Path) -> str:
    return path.read_text()


def string_literals(node: ast.AST) -> set[str]:
    return {
        n.value
        for n in ast.walk(node)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }


def assigned_value(node: ast.AST, name: str):
    for n in ast.walk(node):
        if isinstance(n, ast.Assign):
            for target in n.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(n.value)
    return None


def function_names(node: ast.AST) -> set[str]:
    return {
        n.name
        for n in ast.walk(node)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def import_from(node: ast.AST, module: str) -> set[str]:
    return {
        alias.name
        for n in ast.walk(node)
        if isinstance(n, ast.ImportFrom) and n.module == module
        for alias in n.names
    }


dense_tree = tree(DENSE)
dense_src = source(DENSE)
literals = string_literals(dense_tree)
functions = function_names(dense_tree)

# Required G-DENSE semantics (source cd706a1 + frozen protocol values).
check("canonical native flag literal", "SGLANG_NVFP4_DENSE_PREFILL_NATIVE" in literals)
check("P0.2c flag literal absent", "SGLANG_NVFP4_DENSE_PREFILL_NATIVE_FP4" not in literals)
check("legacy FP8 prefill flag absent", "FP8_PREFILL_ENV" not in literals)
check("backend env literal", "SGLANG_NVFP4_DENSE_PREFILL_NATIVE_BACKEND" in literals)
check("MIN_M env literal", "SGLANG_NVFP4_DENSE_PREFILL_NATIVE_MIN_M" in literals)
check("default backend is b12x", assigned_value(dense_tree, "_NATIVE_BACKEND_DEFAULT") == "b12x")
check("default MIN_M is 1024", assigned_value(dense_tree, "_NATIVE_MIN_M_DEFAULT") == 1024)
check("MIN_M never lowered in helper", "return max(_NATIVE_MIN_M_DEFAULT, value)" in dense_src)
check("only canonical flag honoured", "return _env_flag(NATIVE_FP4_ENV)" in dense_src and "NATIVE_FP4_ENV_LEGACY" not in dense_src)
check("explicit backend passed to mm_fp4", "backend=_native_fp4_backend()" in dense_src)
check("alpha convention (1/x_inv)*gs", "(1.0 / x_inv) * gs" in dense_src)
check("front-gate stream capture guard", "not torch.cuda.is_current_stream_capturing()" in dense_src)
check("native helper functions", {"_native_fp4_helpers", "_native_fp4_backend", "_native_min_m", "_native_fp4_enabled"} <= functions)
check("packed-shape guard in native path", "wq.shape[1] * 2 % (FP4_SCALE_BLOCK * 4) == 0" in dense_src)
check("packed-shape guard for swizzled scale", "tuple(sf.shape) == (N, (ks + 3) // 4 * 4)" in dense_src)
check("shared packed weight (wq.t())", "wq.t()" in dense_src)
check("swizzled block-scale copy", "block_scale_interleave(bs)" in dense_src)
check("swizzled scale attached to layer", "layer.nvfp4_native_sf" in dense_src)
check("apply_into_split (direct split)", "apply_into_split" in functions)
check("upstream dequantize_nvfp4 reused", "dequantize_nvfp4" in import_from(dense_tree, "sglang.srt.layers.quantization.dequantization"))
check("no local FP8 dequant helper", not ({"_quantize_fp8_per_tensor", "_fp8_gemm_helper"} & functions))

# Forbidden FP8 members: identifiers/attributes only, comments do not count.
identifiers = {
    n.id for n in ast.walk(dense_tree) if isinstance(n, ast.Name)
} | {
    n.attr for n in ast.walk(dense_tree) if isinstance(n, ast.Attribute)
} | literals
forbidden = {
    "FP8_PREFILL_ENV",
    "nvfp4_fp8_w",
    "fp8_scaled_mm",
    "_quantize_fp8_per_tensor",
    "_fp8_gemm_helper",
    "use_fp8",
    "SGLANG_NVFP4_DENSE_PREFILL_FP8",
}
check("no forbidden FP8 symbols in code", not (forbidden & identifiers))

gemv_tree = tree(GEMV)
check("decode GEMV primitives", {"w4a16_nvfp4_gemv", "quantize_nvfp4", "prealloc"} <= function_names(gemv_tree))
check("no w8a16_gemv dependency at pin", not import_from(gemv_tree, "sglang.srt.layers.quantization.w8a16_gemv"))
check("PDL helpers present", {"PDL", "pdl_wait", "pdl_trigger"} <= set(string_literals(tree(PDL))) | function_names(tree(PDL)) | {
    n.id for n in ast.walk(tree(PDL)) if isinstance(n, ast.Name)
})

fp8_src = source(FP8)
check("FP8 loader hook present", "if maybe_pack_dense_nvfp4(layer):" in fp8_src)
check("FP8 loader hook imports dense module", "from sglang.srt.layers.quantization.nvfp4_dense import maybe_pack_dense_nvfp4" in fp8_src)
q35_src = source(Q35)
check("upstream front-gate dual stream already present (no duplicate)", "DUAL_STREAM_TOKEN_THRESHOLD" in q35_src and "alt_stream" in q35_src)
check("packed N-shape guard at fused qkvz split", "qkvz_wq.shape[0] == 2 * self.key_dim + 2 * self.value_dim" in q35_src)

print(f"RESULT: {'PASS' if not failures else 'FAIL'} ({len(failures)} failed)")
sys.exit(1 if failures else 0)
