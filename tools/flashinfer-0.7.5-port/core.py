import sys

src, dst, variant = sys.argv[1], sys.argv[2], sys.argv[3]
vt = variant == "vt"
s = open(src).read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:120], n)
    s = s.replace(old, new)


s = "# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.\n" + s
if vt:
    rep(
        "from .utils import (\n    get_hybrid_num_tokens_buckets,",
        "from . import tactic_rows_policy\nfrom .utils import (\n    get_hybrid_num_tokens_buckets,",
    )
    rep(
        """    if backend in ("120", "121"):
        module = gen_cutlass_fused_moe_sm120_module(use_fast_build).build_and_load()""",
        """    if backend in ("120", "121"):
        spec = gen_cutlass_fused_moe_sm120_module(use_fast_build)
        if tactic_rows_policy.policy_enabled():
            tactic_rows_policy.verify_runtime(
                spec.get_library_path(),
                sm=torch.cuda.get_device_capability(),
                device_name=torch.cuda.get_device_name(),
                torch_version=torch.__version__,
                cuda_version=torch.version.cuda,
                capturing=torch.cuda.is_current_stream_capturing(),
            )
            # Exact, authenticated artifact only: no compiler/loader fallback.
            module = spec.load(spec.get_library_path())
        else:
            module = spec.build_and_load()""",
    )
mut = [
    '"output"',
    '"workspace_buffer"',
    '"token_selected_experts"',
    '"token_final_scales"',
] + ([] if vt else ['"oea_stats"'])
rep(
    """        "flashinfer::cutlass_fused_moe",
        mutates_args=("output", "workspace_buffer"),""",
    """        "flashinfer::cutlass_fused_moe",
        mutates_args=(
"""
    + "".join(f"            {m},\n" for m in mut)
    + "        ),",
)
extra = (
    """        vt_lens: Optional[torch.Tensor] = None,
        tactic_rows_prefill: bool = False,
"""
    if vt
    else """        vt_lens: Optional[torch.Tensor] = None,
        oea_k0: Optional[torch.Tensor] = None,
        oea_stats: Optional[torch.Tensor] = None,
"""
)
rep(
    """        # 4over6 recipe (nvfp4_4over6_code()); the default reads the env.
        nvfp4_4over6_code: int = NVFP4_4OVER6_CODE_FROM_ENV,
    ) -> List[torch.Tensor]:
""",
    """        # 4over6 recipe (nvfp4_4over6_code()); the default reads the env.
        nvfp4_4over6_code: int = NVFP4_4OVER6_CODE_FROM_ENV,
"""
    + extra
    + """    ) -> List[torch.Tensor]:
""",
    2,
)
if vt:
    rep(
        """        if enable_pdl is None:
            enable_pdl = device_support_pdl(input.device)

        # allocate workspace for profiling
        moe_runner = MoERunner(""",
        """        if enable_pdl is None:
            enable_pdl = device_support_pdl(input.device)
        # SGLANG_TACTIC_ROWS: with the policy off, explicit profile_ids keep the 0.7.5
        # contract (used as-is); with it on, they are stage/occupancy validated.
        policy_active = tactic_rows_policy.policy_enabled()
        capturing = torch.cuda.is_current_stream_capturing() if policy_active else False
        if not policy_active:
            tactic_rows_prefill = False
        elif tactic_rows_prefill:
            profile_ids = tactic_rows_policy.approved_profile_ids(
                locals(), capturing=capturing
            )
            tactic_rows_prefill = profile_ids is not None

        # allocate workspace for profiling
        moe_runner = MoERunner(""",
    )
    old_tune = s[
        s.index(
            "        if profile_ids is None:\n            tuner = AutoTuner.get()\n            MoERunner.refine_tuning_config(tune_max_num_tokens)\n\n            # Limit tactics to GEMM1"
        ) : s.index("            gemm_tactic_1, gemm_tactic_2 = profile_ids\n")
        + len("            gemm_tactic_1, gemm_tactic_2 = profile_ids\n")
    ]
    new_tune = """        if not policy_active and profile_ids is not None:
            # 0.7.5 contract: explicit IDs are used verbatim, without the tuner.
            if len(profile_ids) != 2:
                raise ValueError(
                    "profile_ids must contain [gemm1_profile, gemm2_profile]"
                )
            gemm_tactic_1, gemm_tactic_2 = profile_ids
        else:
            fixed_ids = (
                tactic_rows_policy.validate_profile_ids(
                    moe_runner.fused_moe_runner,
                    profile_ids,
                    capturing=capturing,
                    allow_default=not tactic_rows_prefill,
                    expected_counts=(
                        tactic_rows_policy.load_policy(capturing=capturing)[
                            "tactic_counts"
                        ]
                        if tactic_rows_prefill
                        else None
                    ),
                    warmup_key=(input.shape[0], str(input.device))
                    if tactic_rows_prefill
                    else None,
                )
                if profile_ids is not None
                else (-1, -1)
            )
            if -1 in fixed_ids:
                tuner = AutoTuner.get()
                if capturing and tuner.is_tuning_mode:
                    raise RuntimeError(
                        "MoE autotuning is forbidden during CUDA graph capture"
                    )
                MoERunner.refine_tuning_config(tune_max_num_tokens)

            selected_ids = []
            for stage, fixed_id in enumerate(fixed_ids, 1):
                if fixed_id != -1:
                    selected_ids.append(fixed_id)
                    continue
                # Limit tactics to this GEMM during tuning
                moe_runner.gemm_idx_for_tuning = stage
                _, tactic = tuner.choose_one(
                    f"trtllm::fused_moe::gemm{stage}",
                    [moe_runner],
                    MoERunner.tuning_config,
                    [
                        input,
                        fc1_expert_weights,
                        fc1_expert_biases,
                        fc2_expert_weights,
                        fc2_expert_biases,
                    ],
                    gemm_idx=stage,
                )
                selected_ids.append(tactic)
            gemm_tactic_1, gemm_tactic_2 = selected_ids
"""
    s = s.replace(old_tune, new_tune, 1)
rep(
    """        run_moe = (
            moe_runner.fused_moe_runner.run_moe_min_latency
            if min_latency_mode
            else moe_runner.fused_moe_runner.run_moe
        )
        num_active_experts_per_node = torch.empty(""",
    """        if vt_lens is not None:
            if min_latency_mode:
                raise ValueError("vt_lens is not supported in min_latency_mode")
            run_moe = moe_runner.fused_moe_runner.run_moe_vt
        else:
            run_moe = (
                moe_runner.fused_moe_runner.run_moe_min_latency
                if min_latency_mode
                else moe_runner.fused_moe_runner.run_moe
            )
        num_active_experts_per_node = torch.empty(""",
)
rep(
    """            workspace_buffer,
            nvfp4_4over6_code,
        )
""",
    """            workspace_buffer,
            nvfp4_4over6_code,
            *((vt_lens,) if vt_lens is not None else ()),
"""
    + ("" if vt else "            oea_k0,\n            oea_stats,\n")
    + """        )
""",
)
# public API
pub_extra = (
    """    vt_lens: Optional[torch.Tensor] = None,
    tactic_rows_prefill: bool = False,
"""
    if vt
    else """    vt_lens: Optional[torch.Tensor] = None,
    oea_k0: Optional[torch.Tensor] = None,
    oea_stats: Optional[torch.Tensor] = None,
"""
)
rep(
    '''    backend: str = "cutlass",
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
) -> torch.Tensor:
    """Compute a Mixture of Experts (MoE) layer using CUTLASS backend.
''',
    """    backend: str = "cutlass",
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
"""
    + pub_extra
    + ''') -> torch.Tensor:
    """Compute a Mixture of Experts (MoE) layer using CUTLASS backend.
''',
)
doc_vt = """
    vt_lens : Optional[torch.Tensor]
        Contiguous CUDA int32[bs] verify lengths L; per request only rows 0..L take part
        (num_tokens must be a multiple of bs). Requires standard single-node routing.
"""
doc = doc_vt + (
    """
    tactic_rows_prefill : bool
        Internal server phase gate for the edition-authenticated N policy
        (``SGLANG_TACTIC_ROWS``). False leaves decode/verify outside that policy.
"""
    if vt
    else """
    oea_k0 : Optional[torch.Tensor]
        Device int32[2] runtime OEA control {k0, min_rows}. k0 of 0 or outside (0, top_k) uses
        production pruning; otherwise OEA applies when at least min_rows rows take part (the
        live rows 0..L under vt_lens, every row otherwise).

    oea_stats : Optional[torch.Tensor]
        Device float64[8] accumulated counters; may be supplied without oea_k0.
"""
)
rep(
    """          ``input`` is BF16, must be built for the same ``e4m3_max``.

    Returns
""",
    """          ``input`` is BF16, must be built for the same ``e4m3_max``.
"""
    + doc
    + """
    Returns
""",
)
check = """    if vt_lens is not None:
        if vt_lens.ndim != 1 or vt_lens.shape[0] <= 0:
            raise ValueError("vt_lens must have shape [bs] with bs > 0")
        check_shape_dtype_device(
            vt_lens, (vt_lens.shape[0],), torch.int32, input.device, "vt_lens"
        )
        if input.shape[0] % vt_lens.shape[0] != 0:
            raise ValueError("num_tokens must be divisible by vt_lens batch size")
        if not vt_lens.is_cuda or not vt_lens.is_contiguous():
            raise ValueError("vt_lens must be a contiguous CUDA int32[bs] tensor")
        if min_latency_mode or ep_size != 1 or enable_alltoall:
            raise ValueError(
                "vt_lens requires standard single-node routing without all-to-all"
            )

"""
rep(
    """    if min_latency_mode:
        raise NotImplementedError("min latency mode not yet implemented for Blackwell.")

    if use_deepseek_fp8_block_scale:
        if device_arch != "90":""",
    check
    + """    if min_latency_mode:
        raise NotImplementedError("min latency mode not yet implemented for Blackwell.")

    if use_deepseek_fp8_block_scale:
        if device_arch != "90":""",
)
pass_extra = (
    """            **({"tactic_rows_prefill": True} if tactic_rows_prefill else {}),
            **({"vt_lens": vt_lens} if vt_lens is not None else {}),
"""
    if vt
    else """            **({"vt_lens": vt_lens} if vt_lens is not None else {}),
            oea_k0=oea_k0,
            oea_stats=oea_stats,
"""
)
rep(
    """            workspace_buffer=workspace_buffer,
            nvfp4_4over6_code=nvfp4_4over6_code_value,
        )
""",
    """            workspace_buffer=workspace_buffer,
            nvfp4_4over6_code=nvfp4_4over6_code_value,
"""
    + pass_extra
    + """        )
""",
)
open(dst, "w").write(s)
