Status: partial — CPU part measured 2026-11-22, GPU gate not run

# Evidence: QSA projection-merge evaluation

Everything below was run on t15 against `rc/qwen38-rc2` @
`a090492091c7ed527d7f48faf35e9dec71e0f034` (the commit the live `qwen38-rc2`
container mounts as `/src`). `B` is that SHA. Torch-dependent commands run in a
throwaway container from the engine image because the host has no torch:

```bash
podman run --rm --entrypoint "" -e PYTHONPATH=/src/python -e HF_HUB_OFFLINE=1 \
    -v /srv/community-repos/sglang-wt-qsafuse:/src -w /src \
    docker.io/lmsysorg/sglang:nightly-dev-cu13-20261117-25c1c439 <command>
```

`podman exec` into `qwen38-rc2` is unusable host-wide (`crun: setrlimit
'RLIMIT_MEMLOCK': Operation not permitted`), which is why the image is re-run
instead; see `docs/perf-2026-11-21/00-SOURCE-INVENTORY.md`.

## Upstream state

| Claim | Command | Result |
|---|---|---|
| #57097 merged, SHA | `gh pr view 57097 -R vllm-project/vllm --json state,mergedAt,mergeCommit` | `MERGED`, `2026-10-01T06:21:07Z`, `c9578f10ab3eaf252742960db3fd08f11cf6d25a` |
| #59533 merged, SHA | `gh pr view 59533 -R vllm-project/vllm --json state,mergedAt,mergeCommit` | `MERGED`, `2026-10-05T07:03:30Z`, `042ab0305cc4215e2c6fb215f1d6f2e65dd7d4ac` |
| #59533 touches 6 files | `git apply --stat /tmp/qsa-fuse/pr-59533.diff` | 2 tests, `low_latency_gemm.py`, `model.py`, `ops/qsa_prepare.py`, `qsa.py` |

## #57097 is already in this tree (duplicate)

| Claim | Command | Result |
|---|---|---|
| fused QK-norm/RoPE/gate exists | `git grep -c fused_qk_gemma_rmsnorm_rope_gate $B -- python/sglang/srt/models/qwen3_5.py` | 2 (import + use in `forward_prepare_cuda_fused`) |
| fused indexer prep/store exists | `git grep -c "qsa_index_q_norm_rope_store\|qsa_index_k_compress_store" $B -- python/sglang/kernels/ops/attention/qsa_indexer.py` | 4 |
| fused KV prepare exists | `git grep -c fused_kv_prepare $B -- python/sglang/srt/layers/attention/qsa` | 3 (`qsa/fused_kv.py`) |
| the prepare is backend-owned | `git grep -n fused_kv_prepare $B -- python/sglang \| grep -v qsa/fused_kv.py` | one caller: `qwen_sparse_attn_backend.py:2031` (FA2/TRTLLM-gen scratch) |
| it refuses the live KV dtype | `git show $B:python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` around the call site | `:2024 raise NotImplementedError("fused K/V prepare does not support NVFP4 KV")` when new K/V meets an NVFP4 pool |
| store logic a merge would duplicate | `for t in nvfp4_kv mtp page_table req_to_token scale; do git grep -il "$t" $B -- python/sglang/srt/layers/attention/qsa python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py \| wc -l; done` | 2/3/5/5/5 file hits — quant, ring and page-table handling sit on the backend side |

## #59533 has no equivalent here

| Claim | Command | Result |
|---|---|---|
| no merged projection | `git grep -c "fuse_indexer_projection\|index_qk_size" $B -- python` | 0 hits, rc=1 |
| indexer QK is a separate linear | `git grep -n "index_qk_proj = " $B -- python/sglang/srt/layers/attention/qsa/qsa_indexer.py` | `:84: self.index_qk_proj = ReplicatedLinear(` |
| its call site | `git grep -n "def project_qk" $B -- .../qsa_indexer.py` | `:169` |

## Donor mechanism is a bf16 tuning table, not a portable win

From `gh pr diff 59533` (kept at `/tmp/qsa-fuse/pr-59533.diff`):

| Claim | Evidence in diff |
|---|---|
| merge = tuning-table change | `-    (3584, 2560): {` and `-    (640, 2560): {` replaced by `+    (4224, 2560): {` in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` |
| bf16 skinny kernel | entries are `SkinnyGemmConfig(...)`; test file `tests/kernels/test_bf16_skinny_gemm.py` |
| donor shapes are TP=4 shards | `4224 = 3584 + 640`; TP=1 equivalent N would be 16896, ours is 13952 |
| tuned for other devices | new `QWEN4_EXP_SM103_GEMM_PLANS`; tables exist for SM103/SM100/SM90/SM121 — **no SM120 table** |

## Live configuration (read-only inspection)

| Claim | Command | Result |
|---|---|---|
| TP=1 | `podman inspect qwen38-rc2` (`.Config.Cmd`) | no `--tp-size` in the argument list |
| MXFP8 weights + NVFP4 KV | same | `--dtype bfloat16 --quantization modelopt_fp4 --kv-cache-dtype nvfp4 --page-size 64` |
| NEXTN speculation active | same | `--speculative-algorithm NEXTN --speculative-eagle-topk 1 --speculative-num-steps 7 --speculative-num-draft-tokens 8` |
| indexer can be skipped on target | `git grep -n "def should_reuse_mtp_sparse_indices" $B -- python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` | `:1366` |
| batch overlap exists | `git grep -n "_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = " $B -- python/sglang/srt/models/qwen4_exp.py` | `:123: = 1024` |
| dense MXFP8 backend = FlashInfer | `git show $B:python/sglang/srt/layers/quantization/fp8_utils.py` (lines 869-950) | trtllm needs `is_sm100`; Blackwell + FlashInfer picks cute-dsl, else cutlass |
| small-shape bf16 fallback does not apply | same file, `fp8.py:1247` | fallback fires only below `n >= 128`; indexer n=640 |
| scales are swizzled at load | `git show $B:python/sglang/srt/layers/quantization/fp8.py` (line 1087 ff.) | cutlass/cutedsl store `weight_scale_inv_swizzled = block_scale_interleave(...)` |

## Production shapes (live checkpoint)

`/srv/llm-models/Qwen3.8-Flash-Next-FP4-Local`, layer 3 (`model.safetensors.index.json`):

| Tensor | dtype | shape |
|---|---|---|
| `self_attn.q_proj.weight` | F8_E4M3 | [12288, 2560] |
| `self_attn.k_proj.weight` / `v_proj.weight` | F8_E4M3 | [512, 2560] each |
| `self_attn.indexer.index_qk_proj.weight` | F8_E4M3 | [640, 2560] |
| `...q_proj.weight_scale` | U8 | [12288, 80] |
| `...indexer.index_qk_proj.weight_scale` | U8 | [640, 80] |

`qkv_proj` N = 13312, merged N = 13952, K = 2560 (2560 % 32 == 0). No
`weight_scale_2` / `input_scale` for these tensors.

## CPU gate (measured)

Every row is the command inside the engine image (`python3 -m pytest` /
`python3 bench_...py`); the host has no torch, so the wrapper is

```bash
podman run --rm --entrypoint "" -e PYTHONPATH=/src/python -e HF_HUB_OFFLINE=1 \
    -v /srv/community-repos/sglang-wt-qsafuse:/src -w /src \
    docker.io/lmsysorg/sglang:nightly-dev-cu13-20261117-25c1c439 <command>
```

| Claim | Command | Result |
|---|---|---|
| invariant tests green | `python3 -m pytest benchmark/qsa-projection-merge/tests -q -p no:cacheprovider` | `16 passed, 19 warnings in 72.54s` (re-run 2026-11-22 08:14 CET after the doc edits) |
| row concat equivalence | `TestMergeEquivalence` (3 tests) | pass |
| 2 GEMMs -> 1 GEMM | `TestGemmAccounting::test_separate_two_merged_one` (`TorchDispatchMode` counts `aten::mm`) | pass: 2 vs 1 |
| dequant equals engine helper | `TestMxfp8ScaleContract::test_dequant_matches_the_engine_helper` (vs `mxfp8_block_convert.dequant_mxfp8_2d_to_bf16`) | pass, `torch.equal` |
| gate refuses regression | `TestGateLogic` (4 tests) | pass |
| no CUDA is a finding, not OK | `bench_qsa_projection_merge.py --self-check` without a device | exit code 2 + explicit message |
| bench is invocable | `bench_qsa_projection_merge.py --help` | exit code 0 |

## GPU gate (NOT measured)

No owner GPU window was open during this task: `python3 bin/gpu_window.py
status` reported no lease and `state/gpu-window/` held only `history.jsonl` and
supervisor logs (re-checked 2026-11-22, empty output). G1..G6 therefore have no
numbers and the merge is **not adopted**. The run command is in the
[README](../../README.md); until it lands, every benefit statement about this
patch is labelled *donor* or *not measured*. The full-model logits command lives
in the campaign tree
`/srv/community-repos/speedy-luni-sglang-rtx6000/docs/perf-2026-11-21/30-RUN-COMMANDS.md`.
