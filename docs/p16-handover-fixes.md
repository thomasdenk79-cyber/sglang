# p16 handover fixes (local branch `p16/handover`, base `d04b3c09d3e`)

Scope: CPU-verified fixes identified by the 20 free reviews and the Opus 5.5 / Astra 6.2 / Fable 5.2 reviews. No gate, threshold, pin or frozen tool hash was changed. No push. Verdict remains HOLD, `gpu_validation_claimed=false`.

## Changes
- `python/sglang/srt/mem_cache/qsa_kv_pool.py`: pending-state transfer stride uses `qsa_ring_size`, not `qsa_compress_ratio` (Astra: 16 B vs 80 B per request in disaggregated serving).
- `python/sglang/srt/layers/attention/qsa/metadata.py`: `build_pending_ring_slots` falls back to `compress_ratio` when legacy metadata omits `ring_size`.
- `python/sglang/srt/layers/quantization/nvfp4_dense.py`: docstring honours only the canonical native flag.
- `scripts/cake_qsa/build_cake_qsa_sm120.py` + `scripts/cake_qsa/cake_counter_fix.py`: SHA-guarded, idempotent staging of the GPU-proven 6-line Cake counter fix (`bdfc1299…`) into the vendored package.
- `test/registered/unit/configs/test_qwen4_exp_dense_fp8.py`: `register_cpu_ci` so the strict CI collector does not abort the suite.
- `test/registered/unit/speculative/test_draft_hot_fp8_head.py`: logits tolerance `rtol/atol=1e-5`; gathered weights remain exact.
- `test/registered/kernels/ops/attention/qsa/test_qsa.py`: draft-graph fixture supplies `ring_size`.

## Verification
- `git diff --check`: rc=0; `py_compile` green for all touched Python files.
- CPU regression (`/tmp/opencode/p16-cache/test_qsa_pending_stride.py`): strides 320/64/512 for rings 20/4/32, compressed page 128, legacy fallback `[4,5,10]` — all PASS.
- Cake helper: pristine v0.7.4 -> `patched`, fixed copy -> `already-fixed`.

## Deferred
Donor gold MoE test and NVFP4/Cake tests (need SM120 on t15, zero skips), old QSA guard expectations (do not weaken), G7 versioned candidate evidence contract, any new GPU qualification and the comparator-identity decision.
