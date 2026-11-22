# QSA projection-merge gate

Decision instrument for campaign `speedy-perf-2026-11-21`: does folding the QSA
indexer QK projection (`index_qk_proj`, N=640) into the QKV GEMM
(`qkv_proj`, N=13312) actually pay on this SM120 host, in the production MXFP8
configuration? Donor numbers (vllm-project/vllm#59533, 1.45-1.68x) came from a
bf16 skinny-GEMM tuning table on SM103/H200 at TP=4 and are treated as
advertising until measured here.

## Contents

| Path | Purpose |
|---|---|
| `bench_qsa_projection_merge.py` | GPU measurement: separate vs merged arms, kernel time + wall time + device-launch count |
| `tests/test_qsa_projection_merge.py` | CPU-only guards: row equivalence, GEMM accounting, MXFP8 scale contract, gate logic, source structure |
| `spec/qsa-projection-merge.md` | What may be ported, why, and the falsifiable acceptance rule |
| `spec/evidence/qsa-projection-merge.md` | Commands actually run and the numbers they produced |

## Fast checks (no GPU, no checkpoint)

```bash
python3 -m pytest benchmark/qsa-projection-merge/tests -q
python3 benchmark/qsa-projection-merge/bench_qsa_projection_merge.py --help
```

Without a CUDA device the bench exits `2` and says so; it never reports `0/OK`.

## The measurement (owner GPU window required)

```bash
python3 benchmark/qsa-projection-merge/bench_qsa_projection_merge.py \
    --checkpoint /models/qwen38 --layer 3 \
    --modes bf16,mxfp8 --m 1,2,4,8,16 --prefill-m 512,2048,8192 \
    --profile-launches --json-out qsa-merge.json
```

The gate prints G1..G6 and `bestanden`/`nicht bestanden`. Only a `bestanden`
result justifies a port, and then only behind a default-off flag.

## Non-obvious facts the harness depends on

* On SM120 the MXFP8 dense GEMM resolves to FlashInfer cute-dsl or cutlass
  (`resolve_mxfp8_dense_gemm_backend`), not cuBLAS; the trtllm path needs
  SM100/SM103.
* Both GEMMs are real MXFP8 layers: the load-time bf16 dequant fallback only
  fires below `n >= 128` (`fp8.py:_dequantize_mxfp8_small_shape_to_bf16`), and
  the indexer has `n = 640`.
* Scales are stored in a backend-specific layout (`block_scale_interleave` for
  FlashInfer), prepared once at load. A merge therefore has to concatenate
  *before* that preparation; the bench checks whether the layout even commutes
  with concatenation.
* `should_reuse_mtp_sparse_indices` means the target-verify step can skip the
  indexer, and `_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD` runs it on an alt stream
  for large batches — both shrink or complicate the win, see the spec.
