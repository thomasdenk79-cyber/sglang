Status: proposed (gate not yet run — no owner GPU window available)

# QSA projection merge from vLLM #59533

**TL;DR:** vLLM's merged QKVG + indexer-QK projection GEMM has no equivalent in
this tree, so it is the only one of the two landed QSA fusions worth measuring
here. The claimed 1.45-1.68x is a donor number from a bf16 skinny-GEMM tuning
table on SM103/H200 at TP=4 and does not transfer. Porting is gated on
`bench_qsa_projection_merge.py` beating the separate arms at every decode
token count on the real MXFP8 path; a regression means the patch is dropped,
not tuned.

## Scope

Two upstream PRs were evaluated for this tree (`rc/qwen38-rc2` @
`a090492091c7ed527d7f48faf35e9dec71e0f034`, the commit mounted as `/src` in the
live `qwen38-rc2` container):

| PR | Merged | SHA | Content | Verdict |
|---|---|---|---|---|
| vllm-project/vllm#57097 | 2026-10-01T06:21:07Z | `c9578f10ab3eaf252742960db3fd08f11cf6d25a` | fused QK-norm + RoPE + indexer prep + gate + KV write, incl. NVFP4 KV with scales | **duplicate — do not port** |
| vllm-project/vllm#59533 | 2026-10-05T07:03:30Z | `042ab0305cc4215e2c6fb215f1d6f2e65dd7d4ac` | merge QKVG and indexer QK projections into one GEMM | **no equivalent here — measure, then decide** |

#57097 is excluded because the mechanism already exists locally, per feature
and not by name:

* QK-norm + RoPE + gate: `fused_qk_gemma_rmsnorm_rope_gate` (imported in
  `python/sglang/srt/models/qwen3_5.py`, used by `forward_prepare_cuda_fused`),
  which is also the one fused kernel for q/k that the PR's second half wants.
* Indexer prep/store: `qsa_index_q_norm_rope_store` and
  `qsa_index_k_compress_store` in
  `python/sglang/kernels/ops/attention/qsa_indexer.py`.
* NVFP4 KV with scales: `fused_kv_prepare` plus the QSA NVFP4 KV path
  (live engine runs `--kv-cache-dtype nvfp4`).

The only residual of #57097 is folding the *main* attention prepare programs
into the indexer launch. That would duplicate the QSA backend's store logic
inside the model file — page tables and `req_to_token` indirection, NVFP4 KV
quantisation (`qsa/nvfp4_kv.py`, `_qsa_nvfp4_view`), per-layer scale handling
and MTP ring positions all live on the backend side — to save roughly one to
two launches per QSA layer. The same call site already refuses the interesting
combination: `qwen_sparse_attn_backend.py:2024` raises
`NotImplementedError("fused K/V prepare does not support NVFP4 KV")` when new
K/V meets an NVFP4 pool, which is the live `--kv-cache-dtype nvfp4` shape. Cost/
benefit is negative; it stays unported.

#59533 has no equivalent: `index_qk_proj` is a separate `ReplicatedLinear`
(`python/sglang/srt/layers/attention/qsa/qsa_indexer.py`) next to `qkv_proj`,
and the tree has no `fuse_indexer_projection`-style symbol.

## Why the donor number is not evidence

Read from the landed diff, #59533 is mostly a tuning-table change:

* `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` drops the skinny entries
  `(3584, 2560)` and `(640, 2560)` and adds a merged `(4224, 2560)` entry for
  `M in {1, 2, 4}`.
* `vllm/models/qwen4_exp/nvidia/model.py` gates the merge on the tuned-shape
  predicate (TP=4 here: `total_num_heads=24`, `indexer_head=4` => 3584/4=896,
  640/4=160).
* Its tests are `tests/kernels/test_bf16_skinny_gemm.py` and
  `tests/models/qwen4_exp/test_qsa_prepare.py`; the kernel is bf16, devices are
  SM103 (GB300) and H200.

Against our reality: TP=1 (the live container has no `--tp-size`), SM120
(RTX PRO 6000 Blackwell), MXFP8 block-scaled weights with ue8m0 1x32 scales,
and the dense GEMM served by FlashInfer cute-dsl or cutlass. The donor win came
from teaching a *bf16 skinny* kernel about one shape; reproducing it here needs
a merged-shape fast path in the MXFP8 kernel, not just a weight concat.

## Acceptance rule (falsifiable)

Run the gate on the production path with the real checkpoint:

```bash
python3 benchmark/qsa-projection-merge/bench_qsa_projection_merge.py \
    --checkpoint /models/qwen38 --layer 3 \
    --modes bf16,mxfp8 --m 1,2,4,8,16 --prefill-m 512,2048,8192 \
    --profile-launches --json-out qsa-merge.json
```

The tool prints these ids verbatim in its `verdict` block, so the wording here
and the wording in the tool cannot drift apart.

| # | Criterion (printed by the tool) | Fail action |
|---|---|---|
| G1 | merged **kernel** time speedup >= 1.00 at every decode M in 1..16, MXFP8 | drop |
| G2 | merged **wall** time speedup >= 1.00 at the same points (launch overhead included) | drop |
| G3 | no regression at M in {1, 2}, the dominant decode case | drop |
| G4 | prefill M in {512, 2048, 8192} stays within 3 % of separate (`PREFILL_TOLERANCE` 0.97) | drop |
| G5 | device launches per merged call <= separate (`--profile-launches`, else reported not measured) | drop |
| G6 | numbers of this run stored as JSON (`--json-out`, else the gate fails) | re-run |

The tool does **not** check numerics; it refuses to print a verdict without the
decode block, and it prints `nicht bestanden` on a missing G5/G6 input. The
logits comparison (max_diff <= 1e-3, argmax identical, 4 prompts, greedy, T = 0)
is the full-model acceptance step in `30-RUN-COMMANDS.md`, not a microbench
criterion — a kernel-only pass is never called "accepted".

Only after G1..G6 pass, full-model acceptance follows on the campaign's own
fields (`20-BENCH-PLAN.md` field contract: C1 decode, C2/C4 totals,
prefill @D), plus a logits comparison against the `qwen38-rc2` baseline
in `docs/perf-2026-11-21/30-RUN-COMMANDS.md`. Rollback is the flag.

## Counter-indications the gate must survive

* **The indexer GEMM does not always run.** `should_reuse_mtp_sparse_indices`
  (`python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`) lets the
  target pass reuse draft-step indices, so under NEXTN the saved GEMM is not
  paid on every forward. Savings are per *indexer execution*, not per step.
* **Batch overlap would be lost.** Above `_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD`
  the indexer runs on an `alt_stream` concurrently with the main projection.
  Merging serialises that, which can turn a win into a loss in prefill-heavy
  mixes — hence G4.
* **Scale layout does not necessarily commute with concat.** FlashInfer backends
  store `weight_scale_inv_swizzled` (`block_scale_interleave`) from the load-time
  pass. If `interleave(cat(a, b)) != cat(interleave(a), interleave(b))`, the
  merge must happen at module build time, before
  `process_weights_after_loading`; the bench reports this explicitly.
* **TP=1 today, not tomorrow.** Both weights are replicated, so a merge needs no
  rank remap now; a future TP>1 port must re-derive shard order
  (`attn_output_gate`-duplicated q heads) before trusting the merged rows.

## Shape facts (live checkpoint, layer 3)

| Tensor | dtype | shape |
|---|---|---|
| `self_attn.q_proj.weight` | F8_E4M3 | [12288, 2560] |
| `self_attn.k_proj.weight` | F8_E4M3 | [512, 2560] |
| `self_attn.v_proj.weight` | F8_E4M3 | [512, 2560] |
| `self_attn.indexer.index_qk_proj.weight` | F8_E4M3 | [640, 2560] |
| `...q_proj.weight_scale` | U8 (ue8m0, 1x32 groups) | [12288, 80] |
| `...indexer.index_qk_proj.weight_scale` | U8 | [640, 80] |
| `self_attn.indexer.q_layernorm.weight`, `k_layernorm.weight` | BF16 | [128] |

`qkv_proj` N = 12288 + 512 + 512 = 13312; merged N = 13952. There are no
`weight_scale_2` or `input_scale` entries for these layers, so ModelOpt's
`.max()`-reduction is a no-op and the quantisation is pure 1x32 ue8m0 — the
scale blocks can be concatenated row-wise without a global rescale.
