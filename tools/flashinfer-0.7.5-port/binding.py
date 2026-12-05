import sys

src, dst, oea = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
s = open(src).read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:80], n)
    s = s.replace(old, new)


s = "// Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.\n" + s
rep(
    "#include <tvm/ffi/extra/module.h>\n",
    "#include <limits>\n\n#include <tvm/ffi/extra/module.h>\n",
)
OEA_CHECK = """static void checkOeaInputs(TensorView input, Optional<TensorView> oea_k0,
                           Optional<TensorView> oea_stats) {
  for (auto const& item : {oea_k0, oea_stats}) {
    if (item.has_value()) {
      auto const& t = item.value();
      TVM_FFI_ICHECK(t.IsContiguous());
      TVM_FFI_ICHECK_EQ(t.dtype().lanes, 1);
      TVM_FFI_ICHECK_EQ(t.ndim(), 1);
      TVM_FFI_ICHECK_EQ(t.device().device_type, kDLCUDA);
      TVM_FFI_ICHECK_EQ(t.device().device_id, input.device().device_id);
    }
  }
  if (oea_k0.has_value()) {
    // oea-sd: int32[2] = {k0, min_rows}; min_rows gates OEA on the rows that take part (VT live rows).
    TVM_FFI_ICHECK_EQ(oea_k0.value().size(0), 2);
    TVM_FFI_ICHECK_EQ(oea_k0.value().dtype().code, kDLInt);
    TVM_FFI_ICHECK_EQ(oea_k0.value().dtype().bits, 32);
  }
  if (oea_stats.has_value()) {
    TVM_FFI_ICHECK_EQ(oea_stats.value().size(0), 8);
    TVM_FFI_ICHECK_EQ(oea_stats.value().dtype().code, kDLFloat);
    TVM_FFI_ICHECK_EQ(oea_stats.value().dtype().bits, 64);
  }
}

"""
if oea:
    rep(
        "constexpr DLDataType dl_uint4x2 = DLDataType{kDLUInt, 4, 2};\n\n",
        "constexpr DLDataType dl_uint4x2 = DLDataType{kDLUInt, 4, 2};\n\n" + OEA_CHECK,
    )

OEA_DEF = (
    """,
              Optional<TensorView> oea_k0 = Optional<TensorView>{},
              Optional<TensorView> oea_stats = Optional<TensorView>{}"""
    if oea
    else ""
)
# runMoe signature
rep(
    """              Optional<TensorView> workspace_buffer = Optional<TensorView>{},
              int64_t nvfp4_4over6_code = tensorrt_llm::kernels::kNVFP44Over6FromEnv) {
    std::lock_guard<std::mutex> lock(mMutex);
    ffi::CUDADeviceGuard device_guard(input.device().device_id);

    TVM_FFI_ICHECK(cluster_size == 1 && cluster_rank == 0)
        << "smart_router is supported in min_latency mode";
""",
    """              Optional<TensorView> workspace_buffer = Optional<TensorView>{},
              int64_t nvfp4_4over6_code = tensorrt_llm::kernels::kNVFP44Over6FromEnv,
              Optional<TensorView> vt_lens = Optional<TensorView>{}"""
    + OEA_DEF
    + """) {
    std::lock_guard<std::mutex> lock(mMutex);
    ffi::CUDADeviceGuard device_guard(input.device().device_id);
"""
    + ("    checkOeaInputs(input, oea_k0, oea_stats);\n" if oea else "")
    + """
    TVM_FFI_ICHECK(cluster_size == 1 && cluster_rank == 0)
        << "smart_router is supported in min_latency mode";

    if (vt_lens.has_value()) {
      CHECK_INPUT_AND_TYPE(vt_lens.value(), dl_int32);
      CHECK_DIM(1, vt_lens.value());
      TVM_FFI_ICHECK_GT(vt_lens.value().size(0), 0) << "vt_lens batch size must be positive";
      TVM_FFI_ICHECK_LE(vt_lens.value().size(0), std::numeric_limits<int>::max())
          << "vt_lens batch size is too large";
      CHECK_DIM(2, input);
      TVM_FFI_ICHECK_EQ(input.size(0) % vt_lens.value().size(0), 0)
          << "num_tokens must be divisible by vt_lens batch size";
      CHECK_DEVICE(vt_lens.value(), input);
      CHECK_INPUT(token_selected_experts);
      CHECK_DEVICE(token_selected_experts, input);
      TVM_FFI_ICHECK(token_final_scales.has_value()) << "vt_lens requires token_final_scales";
      CHECK_INPUT(token_final_scales.value());
      CHECK_DEVICE(token_final_scales.value(), input);
      TVM_FFI_ICHECK(!min_latency_mode && ep_size == 1 && !enable_alltoall)
          << "vt_lens requires standard single-node routing without all-to-all";
#ifndef USING_OSS_CUTLASS_MOE_GEMM
      TVM_FFI_ICHECK(false) << "vt_lens requires the OSS CUTLASS MoE backend";
#endif
    }
""",
)
OEA_PTRS = (
    """,
        oea_k0.has_value() ? static_cast<int const*>(oea_k0.value().data_ptr()) : nullptr,
        oea_stats.has_value() ? static_cast<double*>(oea_stats.value().data_ptr()) : nullptr"""
    if oea
    else ""
)
rep(
    """        enable_alltoall, use_lora, lora_params, mUseDeepSeekFP8BlockScaling, mUseMxfp8ActScaling,
        min_latency_mode, min_latency_params, enable_pdl, stream);""",
    """        enable_alltoall, use_lora, lora_params, mUseDeepSeekFP8BlockScaling, mUseMxfp8ActScaling,
        min_latency_mode, min_latency_params, enable_pdl, stream,
        vt_lens.has_value() ? static_cast<int const*>(vt_lens.value().data_ptr()) : nullptr,
        vt_lens.has_value() ? static_cast<int>(vt_lens.value().size(0)) : 1"""
    + OEA_PTRS
    + ");",
)
if oea:
    rep(
        """                         Optional<TensorView> workspace_buffer = Optional<TensorView>{},
                         int64_t nvfp4_4over6_code = tensorrt_llm::kernels::kNVFP44Over6FromEnv) {
    std::lock_guard<std::mutex> lock(mMutex);
    ffi::CUDADeviceGuard device_guard(input.device().device_id);
""",
        """                         Optional<TensorView> workspace_buffer = Optional<TensorView>{},
                         int64_t nvfp4_4over6_code = tensorrt_llm::kernels::kNVFP44Over6FromEnv,
                         Optional<TensorView> oea_k0 = Optional<TensorView>{},
                         Optional<TensorView> oea_stats = Optional<TensorView>{}) {
    std::lock_guard<std::mutex> lock(mMutex);
    ffi::CUDADeviceGuard device_guard(input.device().device_id);
    checkOeaInputs(input, oea_k0, oea_stats);
""",
    )
    rep(
        """        enable_alltoall, use_lora_ml, lora_params, mUseDeepSeekFP8BlockScaling, mUseMxfp8ActScaling,
        min_latency_mode, min_latency_params, enable_pdl, stream);""",
        """        enable_alltoall, use_lora_ml, lora_params, mUseDeepSeekFP8BlockScaling, mUseMxfp8ActScaling,
        min_latency_mode, min_latency_params, enable_pdl, stream, /*vt_lens=*/nullptr,
        /*vt_batch_size=*/1"""
        + OEA_PTRS
        + ");",
    )

# lambdas
old_run = """                 int64_t base_activation_type, Optional<TensorView> workspace_buffer,
                 int64_t nvfp4_4over6_code) {
            runMoe(output, input, token_selected_experts, token_final_scales, fc1_expert_weights,
                   fc1_expert_biases, fc2_expert_weights, fc2_expert_biases, quant_scales, input_sf,
                   swiglu_alpha, swiglu_beta, swiglu_limit, clamped_relu2_limit, situ_beta,
                   situ_linear_beta, swizzled_input_sf, tp_size, tp_rank, ep_size, ep_rank,
                   cluster_size, cluster_rank, enable_alltoall, min_latency_mode, profile_ids,
                   enable_pdl, static_cast<ActivationType>(base_activation_type), workspace_buffer,
                   nvfp4_4over6_code);
          });
"""
i = s.index(old_run)
head_start = s.rindex('    } else if (name == "run_moe") {', 0, i)
head = s[head_start:i]


def lam(extra_params, extra_args):
    return (
        """                 int64_t base_activation_type, Optional<TensorView> workspace_buffer,
                 int64_t nvfp4_4over6_code"""
        + extra_params
        + """) {
            runMoe(output, input, token_selected_experts, token_final_scales, fc1_expert_weights,
                   fc1_expert_biases, fc2_expert_weights, fc2_expert_biases, quant_scales, input_sf,
                   swiglu_alpha, swiglu_beta, swiglu_limit, clamped_relu2_limit, situ_beta,
                   situ_linear_beta, swizzled_input_sf, tp_size, tp_rank, ep_size, ep_rank,
                   cluster_size, cluster_rank, enable_alltoall, min_latency_mode, profile_ids,
                   enable_pdl, static_cast<ActivationType>(base_activation_type), workspace_buffer,
                   nvfp4_4over6_code"""
        + extra_args
        + """);
          });
"""
    )


OP = (
    """,
                 Optional<TensorView> oea_k0, Optional<TensorView> oea_stats"""
    if oea
    else ""
)
OA = ", oea_k0, oea_stats" if oea else ""
new_run = lam(OP, (", /*vt_lens=*/Optional<TensorView>{}" + OA) if oea else "")
vt_block = head.replace('name == "run_moe"', 'name == "run_moe_vt"') + lam(
    """,
                 Optional<TensorView> vt_lens"""
    + OP,
    ", vt_lens" + OA,
)
s = s[:head_start] + head + new_run + vt_block + s[i + len(old_run) :]
if oea:
    rep(
        """                 Optional<TensorView> workspace_buffer, int64_t nvfp4_4over6_code) {
            runMoeMinLantency(""",
        """                 Optional<TensorView> workspace_buffer, int64_t nvfp4_4over6_code,
                 Optional<TensorView> oea_k0, Optional<TensorView> oea_stats) {
            runMoeMinLantency(""",
    )
    rep(
        """                enable_pdl, static_cast<ActivationType>(base_activation_type), workspace_buffer,
                nvfp4_4over6_code);""",
        """                enable_pdl, static_cast<ActivationType>(base_activation_type), workspace_buffer,
                nvfp4_4over6_code, oea_k0, oea_stats);""",
    )
open(dst, "w").write(s)
