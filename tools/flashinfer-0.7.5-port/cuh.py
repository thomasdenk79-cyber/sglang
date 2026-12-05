import sys

path, donor_path = sys.argv[1], sys.argv[2]
variant = next((name for name in ("vt", "vtoea") if f"/{name}/" in donor_path), None)
if variant is None:
    raise ValueError("donor path must identify the vt or vtoea overlay")
oea = variant == "vtoea"
s = open(path).read()
d = open(donor_path).read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:100], n)
    s = s.replace(old, new)


# ---- A0: bounded fused prologue radix storage and kill switch ----
rep(
    """template <int BLOCK_SIZE, int EXPERTS_PER_TOKEN, int LOG2_NUM_EXPERTS>
__global__ void fusedBuildExpertMapsSortFirstTokenKernel(""",
    """// A0: use the lower-storage match ranker only for the >=10-bit tier.
template <int BLOCK_SIZE, int LOG2_NUM_EXPERTS>
using FusedPrologueRadixRank =
    ::cuda::std::conditional_t<(LOG2_NUM_EXPERTS >= 10),
                               cub::BlockRadixRankMatch<BLOCK_SIZE, LOG2_NUM_EXPERTS, false>,
                               cub::BlockRadixRank<BLOCK_SIZE, LOG2_NUM_EXPERTS, false>>;

template <int BLOCK_SIZE, int EXPERTS_PER_TOKEN, int LOG2_NUM_EXPERTS>
__global__ void fusedBuildExpertMapsSortFirstTokenKernel(""",
)
rep(
    "using BlockRadixRank = cub::BlockRadixRank<BLOCK_SIZE, LOG2_NUM_EXPERTS, false>;",
    "using BlockRadixRank = FusedPrologueRadixRank<BLOCK_SIZE, LOG2_NUM_EXPERTS>;",
    2,
)
rep(
    """    case 8: {
      func = &fusedBuildExpertMapsSortFirstTokenBlockSize<8, LOG2_NUM_EXPERTS>;
      break;
    }
    default:""",
    """    case 8: {
      func = &fusedBuildExpertMapsSortFirstTokenBlockSize<8, LOG2_NUM_EXPERTS>;
      break;
    }
    case 10: {
      func = &fusedBuildExpertMapsSortFirstTokenBlockSize<10, LOG2_NUM_EXPERTS>;
      break;
    }
    default:""",
)
rep(
    """bool fusedBuildExpertMapsSortFirstToken(
    int const* token_selected_experts, int* permuted_row_to_unpermuted_row,
    int* unpermuted_row_to_permuted_row, int64_t* expert_first_token_offset,
    int64_t const num_tokens, int const num_experts_per_node, int const experts_per_token,
    int const start_expert, int const end_expert, bool enable_pdl, cudaStream_t stream) {
  // We need enough bits""",
    """inline bool fusedPrologueEnabled() {
  static bool const enabled = [] {
    char const* v = std::getenv("FLASHINFER_MOE_FUSED_PROLOGUE");
    return !(v && v[0] == '0' && v[1] == '\\0');
  }();
  return enabled;
}

bool fusedBuildExpertMapsSortFirstToken(
    int const* token_selected_experts, int* permuted_row_to_unpermuted_row,
    int* unpermuted_row_to_permuted_row, int64_t* expert_first_token_offset,
    int64_t const num_tokens, int const num_experts_per_node, int const experts_per_token,
    int const start_expert, int const end_expert, bool enable_pdl, cudaStream_t stream) {
  if (!fusedPrologueEnabled()) {
    return false;
  }
  // We need enough bits""",
)
rep("  if (expert_log <= 9) {", "  if (expert_log <= 10) {")
rep(
    """&fusedBuildExpertMapsSortFirstTokenBlockSize<9>};""",
    """&fusedBuildExpertMapsSortFirstTokenBlockSize<9>,
                             &fusedBuildExpertMapsSortFirstTokenBlockSize<10>};""",
)

# ---- K: ForExpert refactor of computeStridesTmaWarpSpecializedKernel ----
start = s.index(
    "// TODO Some of this setup could be cached\ntemplate <class T, class WeightType, class OutputType, class ScaleBiasType>\n__global__ void computeStridesTmaWarpSpecializedKernel("
)
end = s.index("// ========================== Permutation things")
body = s[start:end]
hdr_old = body[
    : body.index(
        "  auto const num_tokens_to_expert = num_tokens_including_expert - num_tokens_before_expert;"
    )
]
rest = body[len(hdr_old) :]
new_hdr = """// A3: the per-expert descriptor body, factored out of computeStridesTmaWarpSpecializedKernel so
// the fused routing prologue can run exactly the same code.  Behaviour is unchanged: the
// early-out for empty experts becomes an `if`, and the PDL intrinsics stay in the kernels.
// The ACTIVATION-epilogue norm_constant write (expert 0) also stays in the kernels.
template <class T, class WeightType, class OutputType, class ScaleBiasType>
__device__ void computeStridesTmaWarpSpecializedForExpert(
    int const expert, int64_t const num_tokens_before_expert,
    int64_t const num_tokens_including_expert,
    TmaWarpSpecializedGroupedGemmInput& layout_info1,
    TmaWarpSpecializedGroupedGemmInput& layout_info2, int64_t gemm1_n, int64_t gemm1_k,
    int64_t gemm2_n, int64_t gemm2_k, T const* gemm1_in, T const* gemm2_in,
    WeightType const* weights1, WeightType const* weights2, float const* alpha_scale_flat1,
    float const* alpha_scale_flat2,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* fp4_act_flat1,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* fp4_act_flat2, QuantParams quant_params,
    ScaleBiasType const* bias1, ScaleBiasType const* bias2, OutputType* gemm1_output,
    OutputType* gemm2_output, float const* router_scales,
    int const* permuted_row_to_unpermuted_row,
    // G1: the CUTLASS group indices for this expert's two GEMMs (== `expert` upstream).
    int out_idx1 = -1, int out_idx2 = -1) {
"""
r = rest
r = r.replace(
    """  auto const gemm_m = num_tokens_to_expert;

  if (expert == 0 &&
      layout_info1.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION) {
    *layout_info1.fused_activation_epilogue.norm_constant = 1.0f;
  }
""",
    """  auto const gemm_m = num_tokens_to_expert;
  if (out_idx1 < 0) out_idx1 = expert;
  if (out_idx2 < 0) out_idx2 = expert;

""",
)
for a, b in [
    (
        "layout_info1.shape_info.problem_shapes[expert]",
        "layout_info1.shape_info.problem_shapes[out_idx1]",
    ),
    (
        "layout_info2.shape_info.problem_shapes[expert]",
        "layout_info2.shape_info.problem_shapes[out_idx2]",
    ),
    (
        "layout_info1.int4_groupwise_params.shape.problem_shapes[expert]",
        "layout_info1.int4_groupwise_params.shape.problem_shapes[out_idx1]",
    ),
    (
        "layout_info2.int4_groupwise_params.shape.problem_shapes[expert]",
        "layout_info2.int4_groupwise_params.shape.problem_shapes[out_idx2]",
    ),
    (
        "computeTmaWarpSpecializedInputStrides(layout_info1, gemm_m, gemm1_n, gemm1_k, expert);",
        "computeTmaWarpSpecializedInputStrides(layout_info1, gemm_m, gemm1_n, gemm1_k, out_idx1);",
    ),
    (
        "computeTmaWarpSpecializedInputStrides(layout_info2, gemm_m, gemm2_n, gemm2_k, expert);",
        "computeTmaWarpSpecializedInputStrides(layout_info2, gemm_m, gemm2_n, gemm2_k, out_idx2);",
    ),
    (
        "layout_info1.ptr_weight[expert] = safe_inc_ptr",
        "layout_info1.ptr_weight[out_idx1] = safe_inc_ptr",
    ),
    (
        "layout_info2.ptr_weight[expert] = safe_inc_ptr",
        "layout_info2.ptr_weight[out_idx2] = safe_inc_ptr",
    ),
    (
        "layout_info1.fused_activation_epilogue.ptr_block_scaling_factors[expert] =",
        "layout_info1.fused_activation_epilogue.ptr_block_scaling_factors[out_idx1] =",
    ),
    (
        "fc1_weight_scale, bias1, gemm1_output, nullptr, nullptr, expert);",
        "fc1_weight_scale, bias1, gemm1_output, nullptr, nullptr, out_idx1);",
    ),
    (
        "fc2_weight_scale, bias2, gemm2_output, router_scales, permuted_row_to_unpermuted_row, expert);",
        "fc2_weight_scale, bias2, gemm2_output, router_scales, permuted_row_to_unpermuted_row,\n      out_idx2);",
    ),
]:
    assert r.count(a) == 1, a
    r = r.replace(a, b)
tail = """#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}
"""
assert r.endswith(tail + "\n"), r[-300:]
r = r[: -len(tail) - 1] + "}\n\n"
for a, b in [
    (
        "layout_info1.alpha_scale_ptr_array[expert]",
        "layout_info1.alpha_scale_ptr_array[out_idx1]",
    ),
    (
        "layout_info2.alpha_scale_ptr_array[expert]",
        "layout_info2.alpha_scale_ptr_array[out_idx2]",
    ),
]:
    assert r.count(a) == 1, a
    r = r.replace(a, b)
assert "[expert]" not in r.replace("alpha_scale_flat1 + expert", ""), [
    l for l in r.splitlines() if "[expert]" in l
]
r = r.replace(
    """#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;""",
    """return;""",
)
assert "cudaTrigger" not in r
kernel = """// G1: write a zero-token problem shape so CUTLASS produces no tiles for this group.  Used for
// the group slots left over after the active experts are packed to the front.
__device__ inline void writeEmptyProblemShape(TmaWarpSpecializedGroupedGemmInput& layout_info,
                                              int out_idx, int64_t gemm_n, int64_t gemm_k) {
  layout_info.shape_info.problem_shapes[out_idx] =
      TmaWarpSpecializedGroupedGemmInput::ProblemShape::UnderlyingProblemShape(
          layout_info.swap_ab ? gemm_n : 0, layout_info.swap_ab ? 0 : gemm_n, gemm_k);
}

__device__ inline void writeActivationNormConstant(
    TmaWarpSpecializedGroupedGemmInput& layout_info1) {
  if (layout_info1.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION) {
    *layout_info1.fused_activation_epilogue.norm_constant = 1.0f;
  }
}

// TODO Some of this setup could be cached
template <class T, class WeightType, class OutputType, class ScaleBiasType>
__global__ void computeStridesTmaWarpSpecializedKernel(
    int64_t const* expert_first_token_offset, TmaWarpSpecializedGroupedGemmInput layout_info1,
    TmaWarpSpecializedGroupedGemmInput layout_info2, int64_t num_tokens,
    int64_t expanded_num_tokens, int64_t gemm1_n, int64_t gemm1_k, int64_t gemm2_n, int64_t gemm2_k,
    int64_t const num_experts_per_node, T const* gemm1_in, T const* gemm2_in,
    WeightType const* weights1, WeightType const* weights2, float const* alpha_scale_flat1,
    float const* alpha_scale_flat2,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* fp4_act_flat1,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* fp4_act_flat2, QuantParams quant_params,
    ScaleBiasType const* bias1, ScaleBiasType const* bias2, OutputType* gemm1_output,
    OutputType* gemm2_output, float const* router_scales,
    int const* permuted_row_to_unpermuted_row) {
  // First, compute the global tid. We only need 1 thread per expert.
  int const expert = blockIdx.x * blockDim.x + threadIdx.x;
  if (expert >= num_experts_per_node) {
    return;
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  if (expert == 0) {
    writeActivationNormConstant(layout_info1);
  }
  computeStridesTmaWarpSpecializedForExpert<T, WeightType, OutputType, ScaleBiasType>(
      expert, expert_first_token_offset[expert], expert_first_token_offset[expert + 1],
      layout_info1, layout_info2, gemm1_n, gemm1_k, gemm2_n, gemm2_k, gemm1_in, gemm2_in, weights1,
      weights2, alpha_scale_flat1, alpha_scale_flat2, fp4_act_flat1, fp4_act_flat2, quant_params,
      bias1, bias2, gemm1_output, gemm2_output, router_scales, permuted_row_to_unpermuted_row);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

"""
# A3 block from donor
a3_start = (
    d.index(
        "\n// ================= A3: routing prologue fused with the TMA descriptor setup"
    )
    + 1
)
a3_end = d.index(
    "// ============================== end A3 =====================================================\n"
) + len(
    "// ============================== end A3 =====================================================\n"
)
a3 = d[a3_start:a3_end]


def arep(old, new, count=1):
    global a3
    assert a3.count(old) == count, (old, a3.count(old))
    a3 = a3.replace(old, new)


arep("std::is_same_v<T, __nv_fp4_e2m1>", "std::is_same_v<T, Fp4Type>", 2)
arep(
    """  int const expert = blockIdx.x * BLOCK_SIZE + threadIdx.x;
""",
    """  int const expert = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    writeActivationNormConstant(layout_info1);
  }
""",
)
arep(
    """        !tensorrt_llm::common::getEnvNVFP4Use4Over6() &&""",
    """        !tensorrt_llm::kernels::resolveNVFP4Recipe(quant_params.fp4.nvfp4_4over6_code)
             .use4Over6 &&""",
)
s = s[:start] + new_hdr + r + kernel + "\n" + a3 + "\n" + s[end:]

# ---- A-C: doActivation fused zeroing plumbing ----
rep(
    """    TmaWarpSpecializedGroupedGemmInput::ElementSF* fc2_act_sf_flat, float* fp8_token_dequant_scale,
    float const* fp8_expert_residual_scale, ActivationParams activation_params) {""",
    """    TmaWarpSpecializedGroupedGemmInput::ElementSF* fc2_act_sf_flat, float* fp8_token_dequant_scale,
    float const* fp8_expert_residual_scale, ActivationParams activation_params,
    void* fused_zero_ptr, int64_t fused_zero_vec16) {""",
)
rep(
    """                  float* fp8_token_dequant_scale, float const* fp8_expert_residual_scale,
                  bool enable_pdl, cudaStream_t stream) {""",
    """                  float* fp8_token_dequant_scale, float const* fp8_expert_residual_scale,
                  bool enable_pdl, cudaStream_t stream, void* fused_zero_ptr = nullptr,
                  int64_t fused_zero_vec16 = 0) {""",
)
rep(
    """                     fp8_expert_residual_scale, activation_type);""",
    """                     fp8_expert_residual_scale, activation_type, fused_zero_ptr,
                     fused_zero_vec16);""",
)
# ---- D/E gemm1 ----
rep(
    """                   int* num_active_experts_per, int* active_expert_global_ids, bool enable_pdl) {
  if (fp8_blockscale_gemm_runner) {
    TLLM_CHECK(!min_latency_mode);
    Self::BlockScaleFC1(""",
    """                   int* num_active_experts_per, int* active_expert_global_ids, bool enable_pdl,
                   void* fused_zero_ptr, int64_t fused_zero_vec16) {
  if (fp8_blockscale_gemm_runner) {
    TLLM_CHECK(!min_latency_mode);
    Self::BlockScaleFC1(""",
)
rep(
    """        use_per_expert_act_scale, fc2_fp4_act_flat, fp8_token_dequant_scale,
        fp8_expert_residual_scale, enable_pdl, stream);
""",
    """        use_per_expert_act_scale, fc2_fp4_act_flat, fp8_token_dequant_scale,
        fp8_expert_residual_scale, enable_pdl, stream, fused_zero_ptr, fused_zero_vec16);
""",
)
# ---- F gemm2 ----
rep(
    """          int* num_active_experts_per, int* active_expert_global_ids, bool enable_pdl) {
  int64_t const* total_tokens_including_expert = expert_first_token_offset + 1;

  bool const using_tma_ws_gemm2""",
    """          int* num_active_experts_per, int* active_expert_global_ids, bool enable_pdl,
          bool finalize_output_prezeroed) {
  int64_t const* total_tokens_including_expert = expert_first_token_offset + 1;

  bool const using_tma_ws_gemm2""",
)
rep(
    """                      {}, false, nullptr, nullptr, nullptr, enable_pdl, stream);""",
    """                      {}, false, nullptr, nullptr, nullptr, enable_pdl, stream, nullptr, 0);""",
)
# ---- H runMoe sig ----
oea_tail = ", int const* oea_k0, double* oea_stats" if oea else ""
rep(
    """                    MoeMinLatencyParams& min_latency_params, bool enable_pdl, cudaStream_t stream) {
  static constexpr bool int_scales_required""",
    """                    MoeMinLatencyParams& min_latency_params, bool enable_pdl, cudaStream_t stream,
                    int const* vt_lens, int vt_batch_size"""
    + oea_tail
    + """) {
  static constexpr bool int_scales_required""",
)
# ---- I runMoe body ----
blk_start = d.index(
    "    // A3: the TMA descriptor kernel only needs expert_first_token_offset"
)
blk_end = d.index("    bool fused_prologue_result = strides_fused;\n")
blk = d[blk_start:blk_end]
blk = blk.replace(
    "!use_w4_groupwise && !use_lora &&", "!use_sm90_mixed_input_gemm && !use_lora &&"
)
assert "use_w4_groupwise" not in blk
rep(
    """    bool fused_prologue_result = false;
    if (!use_sm90_mixed_input_gemm) {""",
    blk
    + """    bool fused_prologue_result = strides_fused;
    if (!fused_prologue_result && !use_sm90_mixed_input_gemm) {""",
)
rep(
    """    expandInputRowsKernelLauncher(
        input_activations, gemm1_input_expand, token_topk_unpermuted_scales,
        permuted_token_final_scales_, permuted_row_to_unpermuted_row_,
        humming_permuted_token_selected_experts, num_rows, hidden_size, experts_per_token,
        num_experts_per_node, quant_params, use_per_expert_act_scale, expert_first_token_offset_,
        fc1_fp4_act_scale_, input_sf, swizzled_input_sf,
        (use_w4afp8 && !use_fp8_input) ? quant_params.groupwise.fc1.act_scales : nullptr,
        fp8_token_dequant_scale, fp8_expert_residual_scale, act_fp8_token_scale_ptr_array,
        enable_pdl, stream);
    auto const* gemm1_input = gemm1_input_expand;

    sync_check_cuda_error(stream);

    auto [gemm1_tma_ws_input, gemm2_tma_ws_input] = setupTmaWarpSpecializedInputs(
        num_rows, expanded_num_rows, fc1_activation_type, hidden_size, unpadded_hidden_size,
        inter_size, num_experts_per_node, input_activations_void, input_sf, final_output,
        fc1_expert_weights, fc2_expert_weights, quant_params, fc1_expert_biases, fc2_expert_biases,
        min_latency_mode, min_latency_params, use_lora, start_expert, parallelism_config,
        enable_pdl, stream);
""",
    """    // G2-2: skipped when the fused prologue already permuted and re-quantised the rows.
    if (!fused_prologue_req.expand_fused) {
      expandInputRowsKernelLauncher(
          input_activations, gemm1_input_expand, token_topk_unpermuted_scales,
          permuted_token_final_scales_, permuted_row_to_unpermuted_row_,
          humming_permuted_token_selected_experts, num_rows, hidden_size, experts_per_token,
          num_experts_per_node, quant_params, use_per_expert_act_scale, expert_first_token_offset_,
          fc1_fp4_act_scale_, input_sf, swizzled_input_sf,
          (use_w4afp8 && !use_fp8_input) ? quant_params.groupwise.fc1.act_scales : nullptr,
          fp8_token_dequant_scale, fp8_expert_residual_scale, act_fp8_token_scale_ptr_array,
          enable_pdl, stream);
    }
    auto const* gemm1_input = gemm1_input_expand;

    sync_check_cuda_error(stream);

    TmaWarpSpecializedGroupedGemmInput gemm1_tma_ws_input;
    TmaWarpSpecializedGroupedGemmInput gemm2_tma_ws_input;
    if (strides_fused) {
      gemm1_tma_ws_input = a3_gemm1_input;
      gemm2_tma_ws_input = a3_gemm2_input;
    } else {
      std::tie(gemm1_tma_ws_input, gemm2_tma_ws_input) = setupTmaWarpSpecializedInputs(
          num_rows, expanded_num_rows, fc1_activation_type, hidden_size, unpadded_hidden_size,
          inter_size, num_experts_per_node, input_activations_void, input_sf, final_output,
          fc1_expert_weights, fc2_expert_weights, quant_params, fc1_expert_biases,
          fc2_expert_biases, min_latency_mode, min_latency_params, use_lora, start_expert,
          parallelism_config, enable_pdl, stream);
    }
""",
)
g21_start = d.index(
    "    // G2-1: the fused-finalize output zeroing is a ~1.0 us memset32 launch"
)
g21_end = d.index(
    "    Self::gemm1(moe_gemm_runner_, blockscale_gemm_runner, gemm1_input, fc1_result_,"
)
g21 = d[g21_start:g21_end]
g21 = g21.replace(
    "isGatedActivation(fc1_activation_type) && !use_w4afp8 && !blockscale_gemm_runner) {",
    "isGatedActivation(fc1_activation_type) && !use_w4afp8 && !blockscale_gemm_runner &&\n        !use_fused_activation_epilogue) {",
)
assert "use_fused_activation_epilogue" in g21
rep(
    """    sync_check_cuda_error(stream);
    Self::gemm1(moe_gemm_runner_, blockscale_gemm_runner, gemm1_input, gemm1_result,""",
    """    sync_check_cuda_error(stream);

"""
    + g21
    + """    Self::gemm1(moe_gemm_runner_, blockscale_gemm_runner, gemm1_input, gemm1_result,""",
)
# ---- J setupTma -> computeStrides fused_prologue ----
rep(
    """        float const* router_scales, int const* permuted_row_to_unpermuted_row, bool enable_pdl,
        cudaStream_t stream) {
  // Always nullptr""",
    """        float const* router_scales, int const* permuted_row_to_unpermuted_row, bool enable_pdl,
        cudaStream_t stream, FusedPrologueRequest* fused_prologue) {
  // Always nullptr""",
)
rep(
    """  int const blocks = (num_experts_per_node + threads - 1) / threads;

  auto* kernel_instance =
      &computeStridesTmaWarpSpecializedKernel<T, WeightType, OutputType, ScaleBiasType>;""",
    """  int const blocks = (num_experts_per_node + threads - 1) / threads;

  if (fused_prologue != nullptr) {
    fused_prologue->succeeded =
        tryFusedPrologueAndStrides<T, WeightType, OutputType, ScaleBiasType, InputType>(
            *fused_prologue, layout_info1, layout_info2, num_experts_per_node, gemm1_n, gemm1_k,
            gemm2_n, gemm2_k, gemm1_in, gemm2_in, weights1, weights2, alpha_scale_flat1,
            alpha_scale_flat2, fp4_act_flat1, fp4_act_flat2, quant_params, bias1, bias2,
            gemm1_output, gemm2_output, router_scales, enable_pdl, stream);
    return std::make_pair(layout_info1, layout_info2);
  }

  auto* kernel_instance =
      &computeStridesTmaWarpSpecializedKernel<T, WeightType, OutputType, ScaleBiasType>;""",
)
rep(
    """                                  int start_expert, MOEParallelismConfig parallelism_config,
                                  bool enable_pdl, cudaStream_t stream) {""",
    """                                  int start_expert, MOEParallelismConfig parallelism_config,
                                  bool enable_pdl, cudaStream_t stream,
                                  FusedPrologueRequest* fused_prologue) {""",
)
rep(
    """        reinterpret_cast<UnfusedGemmOutputType*>(gemm2_output), permuted_token_final_scales_,
        permuted_row_to_unpermuted_row_, enable_pdl, stream);
  }
}""",
    """        reinterpret_cast<UnfusedGemmOutputType*>(gemm2_output), permuted_token_final_scales_,
        permuted_row_to_unpermuted_row_, enable_pdl, stream, fused_prologue);
  }
}""",
)
open(path, "w").write(s)
