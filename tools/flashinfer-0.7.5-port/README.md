# FlashInfer 0.7.5.post1 overlay port

## Contents

- `core.py`, `binding.py`, `cuh.py`, `header.py`, and `jit.py` port the VT/VTOEA producer deltas from the reference overlays onto stock FlashInfer `0.7.5.post1` files.
- `imports.json` inventories the FlashInfer symbols consumed by SGLang; `check_imports.py` verifies an assembled tree in `/port`.

## Rebuild

The binding image is `13a05020f335`. The donor deltas are the immutable REF commit `0bacb363cf5` and the matching `flashinfer-overlays/<variant>` tree; always use a donor from the same variant because the VT and VTOEA A3 blocks differ. With that wheel's `flashinfer` tree mounted as the stock source, apply each script using `variant=vt` or `vtoea`. The checked-in overlay files are the immutable result of those ports plus the distinct JIT module names.

## Verify

```bash
python tools/flashinfer-0.7.5-port/build_manifest.py <pinned-site-packages> --output flashinfer-overlays/MANIFEST.json
python tools/assemble_flashinfer.py --site-packages <pinned-site-packages>
python -m unittest test.registered.unit.model_executor.test_flashinfer_overlay_contract
```

Stock files with no required `vt`/`oea` delta remain sourced from the pinned wheel, including decode/prefill/GDN/JIT infrastructure. This avoids replacing newer `0.7.5.post1` behavior with older `0.6.17` whole files.

| Overlay file | Decision |
|---|---|
| `fused_moe/core.py` | port required VT/VTOEA API and routing-policy delta |
| `fused_moe/tactic_rows_policy.py` | required added policy module |
| `data/.../flashinfer_cutlass_fused_moe_binding.cu` | port required FFI ABI delta |
| `data/.../cutlass_fused_moe_kernels.cuh` | port required routing/prologue delta |
| `data/.../include/moe_kernels.h` | port required native ABI delta |
| `jit/fused_moe.py` | required variant-specific JIT module name |
| all decode/prefill/GDN/JIT core files absent above | stock 0.7.5.post1 is retained |
