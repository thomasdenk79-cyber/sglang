import sys

path, donor_path, dst, variant = sys.argv[1:]
oea = variant == "vtoea"
s = open(path).read()
d = open(donor_path).read()
start = d.index("// A3: request for fusing the routing prologue")
end = d.index("class CutlassMoeFCRunnerInterface", start)
block = d[start:end]
if not oea:
    block = block.replace(
        "  int const* oea_k0 = nullptr;\n  double* oea_stats = nullptr;\n", ""
    )


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:100], n)
    s = s.replace(old, new)


rep(
    "class CutlassMoeFCRunnerInterface {", block + "class CutlassMoeFCRunnerInterface {"
)
extra = ", int const* vt_lens = nullptr,\n                      int vt_batch_size = 1"
if oea:
    extra += ", int const* oea_k0 = nullptr,\n                      double* oea_stats = nullptr"
rep(
    """                      MoeMinLatencyParams& min_latency_params, bool enable_pdl,
                      cudaStream_t stream) = 0;""",
    """                      MoeMinLatencyParams& min_latency_params, bool enable_pdl,
                      cudaStream_t stream"""
    + extra
    + """) = 0;""",
)
# Concrete runner declaration has no pure marker.
con_extra = ", int const* vt_lens = nullptr,\n              int vt_batch_size = 1"
if oea:
    con_extra += (
        ", int const* oea_k0 = nullptr,\n              double* oea_stats = nullptr"
    )
rep(
    """              MoeMinLatencyParams& min_latency_params, bool enable_pdl,
              cudaStream_t stream) override;""",
    """              MoeMinLatencyParams& min_latency_params, bool enable_pdl,
              cudaStream_t stream"""
    + con_extra
    + """) override;""",
)
rep(
    """                                int start_expert, MOEParallelismConfig parallelism_config,
                                bool enable_pdl, cudaStream_t stream);""",
    """                                int start_expert, MOEParallelismConfig parallelism_config,
                                bool enable_pdl, cudaStream_t stream,
                                FusedPrologueRequest* fused_prologue = nullptr);""",
)
rep(
    """      int const* permuted_row_to_unpermuted_row, bool enable_pdl, cudaStream_t stream);""",
    """      int const* permuted_row_to_unpermuted_row, bool enable_pdl, cudaStream_t stream,
      FusedPrologueRequest* fused_prologue = nullptr);""",
)
rep(
    """                    cutlass_extensions::CutlassGemmConfig config, bool min_latency_mode,
                    int* num_active_experts_per, int* active_expert_global_ids, bool enable_pdl);""",
    """                    cutlass_extensions::CutlassGemmConfig config, bool min_latency_mode,
                    int* num_active_experts_per, int* active_expert_global_ids, bool enable_pdl,
                    void* fused_zero_ptr = nullptr, int64_t fused_zero_vec16 = 0);""",
)
rep(
    """      bool min_latency_mode, int* num_active_experts_per, int* active_expert_global_ids,
      bool enable_pdl);""",
    """      bool min_latency_mode, int* num_active_experts_per, int* active_expert_global_ids,
      bool enable_pdl, bool finalize_output_prezeroed = false);""",
)
open(dst, "w").write(s)
