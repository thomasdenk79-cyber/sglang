# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import TYPE_CHECKING, Optional

import msgspec
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_triton import (
    hc_combine_norm,
    hc_combine_norm_supported,
    hc_mix_prefill,
    hc_mix_prefill_supported,
)
from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_supported
from sglang.srt.environ import envs
from sglang.srt.layers.hc_mix_flydsl import (
    flydsl_hc_fused_available,
    flydsl_hc_mix_supported,
    flydsl_hc_mix_weights_supported,
    weight_cache_key,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.utils import is_gfx95_supported, is_hip, is_npu
from sglang.srt.utils.aiter import use_aiter

logger = logging.getLogger(__name__)

_use_aiter = use_aiter()
_is_npu = is_npu()
_is_hip = is_hip()
# Past this the fused kernel's one-program-per-branch gate loses to the JIT
# combine plus a separate norm (41 vs 29 us at 2048 rows on MI355X).
_HIP_COMBINE_NORM_MAX_ROWS = 512
# From here the BLAS + fused-epilogue mix beats the torch.compile one on MI355X
# (87 vs 129 us at 4096 rows; 44 vs 39 us at 1024).
_HIP_PREFILL_MIX_MIN_ROWS = 2048

_HC_FUSED = os.environ.get("SGLANG_HC_FUSED", "0") == "1"
# Single-launch combine (gate + apply in one Triton kernel), see
# sglang.srt.layers.hc_combine_fused_triton. Replaces the sgl-kernel
# hc_combine_gate + hc_combine_apply pair (2 launches x 96 boundaries per step).
_HC_COMBINE_FUSED = os.environ.get("SGLANG_HC_COMBINE_FUSED", "0") == "1"
_HC_MIX2 = os.environ.get("SGLANG_HC_MIX2", "0") == "1"
_HC_MIX2_FP8 = os.environ.get("SGLANG_HC_MIX2_FP8", "0") == "1"
# The bf16 mix weights are only needed by the prefill / fallback GEMM path; with
# this on they are dropped after quantization (-13 MB per GatedResidual) and that
# path dequantizes on the fly instead.
_HC_MIX2_FP8_DROP_BF16 = os.environ.get("SGLANG_HC_MIX2_FP8_DROP_BF16", "0") == "1"
_HC_MIX_FP8 = os.environ.get("SGLANG_HC_MIX_FP8", "0") == "1"


def _hc_apply_mix_fused() -> bool:
    """R7: fold the combine apply into the next boundary's HC mix K0."""
    from sglang.srt.environ import envs

    return bool(envs.SGLANG_HC_APPLY_MIX_FUSED.get())


def _hc_layer_apply_fused() -> bool:
    """H2: the same fold at the layer->layer boundary.

    R7 covers the attention->MoE boundary, where the combine and the next mix
    are two statements of one method. The MoE->next-attention boundary needs
    the combine deferred across the model loop, so the decision lives in
    `Qwen4ExpLayerExtensionMixin`; this flag only says the kernel side is
    allowed to serve it.
    """
    from sglang.srt.environ import envs

    return bool(envs.SGLANG_HC_LAYER_APPLY_FUSED.get())


def _combine_fused_supported(*args) -> bool:
    from sglang.srt.layers.hc_combine_fused_triton import hc_combine_fused_supported

    return hc_combine_fused_supported(*args)


def _combine_fused(*args) -> torch.Tensor:
    from sglang.srt.layers.hc_combine_fused_triton import hc_combine_fused

    return hc_combine_fused(*args)


def _combine_split(*args) -> torch.Tensor:
    from sglang.kernels.ops.elementwise.hc_combine import hc_combine_split

    return hc_combine_split(*args)


def _combine_single(*args) -> torch.Tensor:
    from sglang.kernels.ops.elementwise.hc_combine import hc_combine

    return hc_combine(*args)


def _hc_gate_early_mode() -> int:
    """R1: where the combine gate runs. See `HCGateEarly` in `srt.environ`.

    `SGLANG_SHARED_GATE_EARLY` (R6) folds the shared-expert join into the apply
    stage, which only exists as a separate launch once the gate has moved to
    mix time, so it implies the bit-identical MOVED mode when R1 is left off.
    """
    from sglang.srt.environ import HCGateEarly, envs

    mode = int(envs.SGLANG_HC_GATE_EARLY.get())
    if mode == HCGateEarly.FUSED:
        logger.warning(
            "SGLANG_HC_GATE_EARLY=FUSED measured +114 us/step at W4 (K0 median "
            "1.5 -> 4.3 us); MOVED is the useful setting."
        )
    if not mode and envs.SGLANG_SHARED_GATE_EARLY.get():
        return int(HCGateEarly.MOVED)
    return mode


if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig


@lru_cache(None)
def _hc_gate_stream(device: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _is_npu:
            from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

            return grouped_gemma_rmsnorm(
                x, self.weight, self.group_size, self.variance_epsilon
            )
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


class HyperConnectionBase(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

    def mix(
        self,
        hyper_input: torch.Tensor,
        *,
        gate_stream: Optional[torch.cuda.Stream] = None,
    ):
        # No combine gate here, so `gate_stream` is unused.
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        mixed_input = hyper_input.view(
            *hyper_input.shape[:-1], self.hc_count, self.hidden_size
        ).mean(dim=-2)
        return mixed_input, hyper_input

    def combine(
        self, block_output: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        assert residual.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        residual_reshaped = residual.view(
            *residual.shape[:-1], self.hc_count, self.hidden_size
        )
        combined_output = residual_reshaped + block_output.unsqueeze(-2)
        combined_output = combined_output.view(
            *residual.shape[:-1], self.hc_count * self.hidden_size
        )
        return combined_output


def _dispatch_hc_combine(
    layer,
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    hyper_input_normed: torch.Tensor,
    inject_weight: torch.Tensor,
) -> torch.Tensor:
    """Dispatch HC combine while preserving the eager/JIT fallback contract."""
    operands = (block_output, hyper_input, hyper_input_normed, inject_weight)
    data_operands = (*operands[:3], inject_weight.data)
    jit_ok = (
        layer._jit_combine_ok
        and block_output.is_cuda
        and block_output.dtype in (torch.bfloat16, torch.float16)
        and hyper_input.dtype == block_output.dtype
        and hyper_input_normed.dtype == block_output.dtype
        and inject_weight.dtype == block_output.dtype
    )
    if jit_ok:
        data_args = (*data_operands, layer.hc_count, layer.hidden_size)
        if layer._fused_combine_ok and _combine_fused_supported(*data_args):
            return _combine_fused(*data_args)
        if layer._split_combine_ok and block_output.shape[0] <= 32:
            return _combine_split(*data_args)
        return _combine_single(*operands, layer.hc_count, layer.hidden_size)
    return layer._combine_compute(*operands, layer.hc_count, layer.hidden_size).to(
        layer.params_dtype
    )


class GatedResidual(HyperConnectionBase):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config, use_mix, use_combine, role)
        self._quantized_mix = quant_config is not None
        # (w_down_fp8, s_down, w_up_fp8, s_up), built once when both mix
        # weights have been loaded (SGLANG_HC_MIX2_FP8=1); see
        # _maybe_build_mix2_fp8. `_mix2_loaded` tracks the two weight_loader
        # callbacks so a weight *update* rebuilds the fp8 copies too.
        self._mix2_fp8 = None
        self._mix2_bf16_dropped = False
        self._mix2_loaded: set = set()
        self._mix_fp8 = None
        self._gate_early = 0
        self._apply_mix_fused = False
        self._layer_apply_fused = False
        self._early_partials_buf = None
        self._split_combine_ok = False

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        if use_mix:
            if quant_config is None:
                self.input_mix_weight_down = nn.Linear(
                    self.hidden_size * self.hc_count,
                    self.config.hc_lowrank,
                    bias=False,
                    dtype=config.params_dtype,
                )
                self.input_mix_weight_up = nn.Linear(
                    self.config.hc_lowrank,
                    self.hc_count * self.hidden_size,
                    bias=False,
                    dtype=config.params_dtype,
                )
            else:
                self.input_mix_weight_down = ReplicatedLinear(
                    self.hidden_size * self.hc_count,
                    self.config.hc_lowrank,
                    bias=False,
                    quant_config=quant_config,
                    prefix=(
                        f"{prefix}.input_mix_weight_down"
                        if prefix
                        else "input_mix_weight_down"
                    ),
                )
                self.input_mix_weight_up = ReplicatedLinear(
                    self.config.hc_lowrank,
                    self.hc_count * self.hidden_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=(
                        f"{prefix}.input_mix_weight_up"
                        if prefix
                        else "input_mix_weight_up"
                    ),
                )
            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                not _is_npu
                and envs.SGLANG_HC_MIX_CUDA.get()
                and not self._quantized_mix
                and torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
            )
            self._mix_up_weight_padded = None
            # Resolved on the first mix(), once the weights are final.
            self._mix_flydsl_ok = None
            self._mix_flydsl_weights = None
            self._mix_flydsl_weight_key = None
            if _HC_MIX2 and _HC_MIX2_FP8 and quant_config is None:
                # Quantize at weight-load time: the first eager forward is not
                # guaranteed to precede CUDA-graph capture, and quantizing
                # inside a capture would bake the quantizer into the graph.
                for linear in (
                    self.input_mix_weight_down,
                    self.input_mix_weight_up,
                ):
                    linear.weight.weight_loader = self._mix2_weight_loader
        # Decode-sized gfx950 sites: the norm and the inject GEMV fold into the mix,
        # which hands its combine the inject logits as gate partials.
        self._fused_hc_ok = (
            use_mix
            and envs.SGLANG_ROCM_OPT_QWEN4_FUSED_HC.get()
            and self.hc_count == 4
            and self.config.hc_per_branch_norm
            and _use_aiter
            and is_gfx95_supported()
            and flydsl_hc_fused_available()
        )
        if self._fused_hc_ok:
            from sglang.kernels.ops.gemm.hc_fused_flydsl import (
                hc_fused_shapes_supported,
            )

            self._fused_hc_ok = hc_fused_shapes_supported(
                self.hc_count * self.hidden_size, self.config.hc_lowrank
            )
        self._fused_hc_weights = None
        self._fused_hc_weight_key = None

        self._gate_stream = None
        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                dtype=config.params_dtype,
            )
            # hc_combine rejects other shapes; device and dtype are checked per call.
            self._jit_combine_ok = (
                self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                envs.SGLANG_HC_COMBINE_SPLIT.get()
                and self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )
            if (
                self.hc_count == 4
                and self.hidden_size == 2560
                and config.hc_per_branch_norm
                and config.params_dtype == torch.bfloat16
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability()[0] == 10
            ):
                # Create before graph capture; all layers on a device share it.
                self._gate_stream = _hc_gate_stream(torch.cuda.current_device())
            # The one-launch Triton combine only needs a chunking of the row that
            # fits its grid barrier; the per-call row count decides that, so the
            # rest of the check lives in hc_combine_fused_supported.
            self._fused_combine_ok = (
                _HC_COMBINE_FUSED and not _is_npu and torch.cuda.is_available()
            )
            # R1 (SGLANG_HC_GATE_EARLY): partials for the mode-2 path, which
            # reuses the split gate kernel's 8-slot layout. Allocated once here
            # so a CUDA-graph capture never takes it from a graph-private pool.
            self._gate_early = (
                _hc_gate_early_mode()
                if self._split_combine_ok and not self._fused_hc_ok
                else 0
            )
            self._apply_mix_fused = bool(self._gate_early) and _hc_apply_mix_fused()
            # H2: whether this boundary's combine may be deferred into the
            # *next layer's* attention mix K0. Same prologue, different seam.
            self._layer_apply_fused = (
                bool(self._gate_early) and _hc_layer_apply_fused()
            )
            if self._gate_early:
                # The early gate owns the residual partials slot; the SM100
                # decode side-stream gate stays off for this boundary.
                self._gate_stream = None
                self._early_partials_buf = torch.empty(
                    (32, 8, self.hc_count),
                    dtype=torch.float32,
                    device=self.block_inject_weight.weight.device,
                )
        else:
            self.block_inject_weight = None

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu(
                F.linear(hyper_input_normed, input_mix_weight_down) / hc
            )
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        # With PyTorch 2.10.0+cpu and torch_npu 2.10.0, multi-rank cached
        # restarts can fail in Inductor's timeout-extension helper with
        # "No backend type associated with device type npu".
        # Disable torch.compile on NPU; NPU graph capture remains unchanged.
        # TODO: Re-enable after both fresh-cache and cached-restart tests pass
        # on NPU with compatible dependencies.
        self._mix_compute = torch.compile(_mix_compute, disable=_is_npu)
        self._combine_compute = torch.compile(_combine_compute, disable=_is_npu)

    def _mix_with_quantized_linears(
        self, hyper_input_normed: torch.Tensor
    ) -> torch.Tensor:
        input_mix_weight, _ = self.input_mix_weight_down(hyper_input_normed)
        input_mix_weight = F.silu(input_mix_weight / self.hc_count)
        input_mix_weight, _ = self.input_mix_weight_up(input_mix_weight)
        input_mix_weight = torch.sigmoid(input_mix_weight)
        input_mix_weight = input_mix_weight.unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        return (
            input_mix_weight
            * hyper_input_normed.unflatten(-1, (self.hc_count, self.hidden_size))
        ).mean(dim=-2)

    def _mix2_weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor):
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)
        self._mix2_loaded.add(id(param))
        if len(self._mix2_loaded) == 2:
            self._mix2_loaded.clear()
            self._mix2_fp8 = None
            self._maybe_build_mix2_fp8()

    def _maybe_build_mix2_fp8(self) -> None:
        """Quantize the mix weights to fp8 once, outside CUDA-graph capture."""
        if (
            not _HC_MIX2_FP8
            or self._mix2_fp8 is not None
            or self._quantized_mix
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        w_down = self.input_mix_weight_down.weight
        w_up = self.input_mix_weight_up.weight
        if not (
            w_down.is_cuda
            and w_down.dtype == torch.bfloat16
            and w_up.dtype == torch.bfloat16
        ):
            return
        from sglang.srt.layers.hc_mix2_triton import quantize_hc_mix2_weights_fp8

        self._mix2_fp8 = quantize_hc_mix2_weights_fp8(w_down.data, w_up.data)
        if _HC_MIX2_FP8_DROP_BF16:
            empty = torch.empty(0, dtype=w_down.dtype, device=w_down.device)
            self.input_mix_weight_down.weight.data = empty
            self.input_mix_weight_up.weight.data = empty
            self._mix2_bf16_dropped = True

    def _mix2_weights(self):
        """(w_down, w_up, s_down, s_up) for the three-kernel path."""
        if self._mix2_fp8 is not None:
            wd, sd, wu, su = self._mix2_fp8
            return wd, wu, sd, su
        return (
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            None,
            None,
        )

    def _bf16_mix_weights(self):
        """The bf16 mix weights, dequantized if the originals were dropped."""
        if not self._mix2_bf16_dropped:
            return (
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
        from sglang.srt.layers.hc_mix2_triton import dequantize_hc_mix2_weight

        wd, sd, wu, su = self._mix2_fp8
        return dequantize_hc_mix2_weight(wd, sd), dequantize_hc_mix2_weight(wu, su)

    def _mix2_supported(self, hyper_input: torch.Tensor) -> bool:
        if not (
            _HC_MIX2
            and self.config.hc_per_branch_norm
            and not self._quantized_mix
            and hyper_input.dim() == 2
            and hyper_input.shape[-1] == self.hc_count * self.hidden_size
        ):
            return False
        from sglang.srt.layers.hc_mix2_triton import (
            hc_mix2_max_rows,
            hc_norm_mix2_supported,
        )

        if not 1 <= hyper_input.shape[0] <= hc_mix2_max_rows():
            return False

        w_down, w_up, _, _ = self._mix2_weights()
        return hc_norm_mix2_supported(
            hyper_input,
            self.hc_norm.weight,
            w_down,
            w_up,
            self.hc_count,
            self.hidden_size,
        )

    def _fused_mix_supported(self, hyper_input: torch.Tensor) -> bool:
        if not (
            _HC_FUSED
            and self.config.hc_per_branch_norm
            and not self._quantized_mix
            and not self._mix2_bf16_dropped
            and hyper_input.is_cuda
            and hyper_input.dtype == torch.bfloat16
            and hyper_input.dim() == 2
            and 1 <= hyper_input.shape[0] <= 16
            and hyper_input.shape[1] == self.hc_count * self.hidden_size
            and hyper_input.shape[1] % 2048 == 0
            and self.config.hc_lowrank % 64 == 0
            and hyper_input.is_contiguous()
        ):
            return False
        weights = (
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        )
        return all(
            w.is_cuda
            and w.device == hyper_input.device
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            for w in weights
        )

    def _flydsl_mix_ok(self) -> bool:
        if self._mix_flydsl_ok is None:
            self._mix_flydsl_ok = flydsl_hc_mix_weights_supported(
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
            )
        return self._mix_flydsl_ok

    def _fused_weights(self):
        from sglang.kernels.ops.gemm.hc_fused_flydsl import HcFusedWeights

        down = self.input_mix_weight_down.weight
        up = self.input_mix_weight_up.weight
        norm = self.hc_norm.weight
        inject = self.block_inject_weight
        inject = None if inject is None else inject.weight
        # The norm and inject weights are folded into the packed copy as well.
        key = (
            weight_cache_key(down, up),
            weight_cache_key(norm, norm if inject is None else inject),
        )
        if self._fused_hc_weight_key != key:
            self._fused_hc_weights = HcFusedWeights(
                down=down,
                up=up,
                inject=inject,
                norm_weight=norm,
                eps=self.hc_norm.variance_epsilon,
            )
            self._fused_hc_weight_key = key
        return self._fused_hc_weights

    def prewarm_fused_hc(self) -> None:
        """Compile the fused HC kernels for every row count bucket before serving."""
        if not self._fused_hc_ok:
            return
        from sglang.kernels.ops.gemm.hc_fused_flydsl import prewarm_hc_fused

        with torch.no_grad():
            prewarm_hc_fused(
                weights=self._fused_weights(),
                k=self.hc_count * self.hidden_size,
                device=self.input_mix_weight_down.weight.device,
            )

    def _fused_mix(self, hyper_input: torch.Tensor, sumsq: Optional[torch.Tensor]):
        from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_fused_mix

        mixed_input, inject_logits = hc_fused_mix(
            h=hyper_input, weights=self._fused_weights(), sumsq=sumsq
        )
        # The fused combine never reads the normed slot.
        return mixed_input, (hyper_input, hyper_input, inject_logits)

    def mix(
        self,
        hyper_input: torch.Tensor,
        prepared_norm: Optional[torch.Tensor] = None,
        *,
        gate_stream: Optional[torch.cuda.Stream] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        """``prepared_norm`` is whatever ``combine_and_normalize`` returned for
        ``hyper_input``: on the fused path, the [M, HC * NP] FP32 partial sums of
        squares from ``hc_apply_inject``; otherwise, ``hc_norm(hyper_input)``.
        None makes ``mix`` compute whichever one its path needs.

        ``gate_stream`` lets the MOVED combine gate (SGLANG_HC_GATE_EARLY) run
        beside the rest of the mix; the caller must join it into the current
        stream before the combine.
        """
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input, None)
        if (
            self._fused_hc_ok
            and not torch.compiler.is_compiling()
            and flydsl_hc_mix_supported(hyper_input, True)
        ):
            return self._fused_mix(hyper_input, sumsq=prepared_norm)

        if _HC_MIX2_FP8 and _HC_MIX2 and self._mix2_fp8 is None:
            self._maybe_build_mix2_fp8()

        if self._mix2_supported(hyper_input):
            from sglang.srt.layers.hc_mix2_triton import hc_norm_mix2

            w_down, w_up, s_down, s_up = self._mix2_weights()
            if self._gate_early_ok(hyper_input) and self._gate_early == 1:
                mixed_input, hyper_input_normed, gate_partials = hc_norm_mix2(
                    hyper_input,
                    self.hc_norm.weight,
                    self.hc_norm.variance_epsilon,
                    w_down,
                    w_up,
                    self.hc_count,
                    self.hidden_size,
                    None,
                    s_down,
                    s_up,
                    inject_weight=self.block_inject_weight.weight.data,
                )
                if gate_partials is not None:
                    return mixed_input, (
                        hyper_input,
                        hyper_input_normed,
                        gate_partials,
                    )
                return mixed_input, self._early_gate(hyper_input, hyper_input_normed)
            side_gate, side_partials = self._side_gate(hyper_input, gate_stream)
            mixed_input, hyper_input_normed = hc_norm_mix2(
                hyper_input,
                self.hc_norm.weight,
                self.hc_norm.variance_epsilon,
                w_down,
                w_up,
                self.hc_count,
                self.hidden_size,
                None,
                s_down,
                s_up,
                after_normed=side_gate,
            )
            if side_partials is not None:
                return mixed_input, (hyper_input, hyper_input_normed, side_partials)
            if self._gate_early_ok(hyper_input):
                return mixed_input, self._early_gate(hyper_input, hyper_input_normed)
            return mixed_input, (hyper_input, hyper_input_normed, None)

        if self._fused_mix_supported(hyper_input):
            from sglang.srt.layers.hc_fused_triton import hc_fused_norm_mix

            mixed_input, hyper_input_normed = hc_fused_norm_mix(
                hyper_input,
                self.hc_norm.weight,
                self.hc_norm.variance_epsilon,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            )
            return mixed_input, (hyper_input, hyper_input_normed, None)

        if prepared_norm is not None:
            assert self.config.hc_per_branch_norm
            assert prepared_norm.shape == hyper_input.shape
            hyper_input_normed = prepared_norm
        elif self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        if _is_npu:
            from sgl_kernel_npu.operators.hyper_conn import hc_mix

            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif self._quantized_mix:
            mixed_input = self._mix_with_quantized_linears(hyper_input_normed).to(
                self.params_dtype
            )
        elif self._mix2_bf16_dropped:
            # The bf16 originals are gone; only the dequantizing _mix_compute
            # fallback below can serve this (prefill-width) call.
            w_down_bf16, w_up_bf16 = self._bf16_mix_weights()
            mixed_input = self._mix_compute(
                hyper_input_normed,
                w_down_bf16,
                w_up_bf16,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.kernels.ops.gemm.hc_mix_splitk import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            _HC_MIX_FP8
            and self._mix_fp8 is not None
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 16
        ):
            from sglang.srt.layers.hc_mix_triton import (
                fused_hc_mix as fused_hc_mix_fp8,
            )

            wd, sd, wu, su = self._mix_fp8
            mixed_input = fused_hc_mix_fp8(
                hyper_input_normed, wd, wu, self.hc_count, self.hidden_size, sd, su
            ).to(self.params_dtype)
        elif flydsl_hc_mix_supported(hyper_input_normed, self._flydsl_mix_ok()):
            from aiter.ops.flydsl.hc_mix import hc_mix, pack_hc_weights

            down = self.input_mix_weight_down.weight
            up = self.input_mix_weight_up.weight
            key = weight_cache_key(down, up)
            if self._mix_flydsl_weight_key != key:
                self._mix_flydsl_weights = pack_hc_weights(down, up, self.hc_count)
                self._mix_flydsl_weight_key = key
            mixed_input = hc_mix(hyper_input_normed, *self._mix_flydsl_weights).to(
                self.params_dtype
            )
        elif fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        ):
            if _HC_MIX_FP8 and self._mix_fp8 is None:
                # Lazily build the FP8 mix weights once (first eager forward)
                # and route later decode-width calls through the FP8 kernel.
                from sglang.kernels.ops.elementwise.hc_mix import (
                    permute_pad_up_weight,
                )
                from sglang.srt.layers.hc_mix_triton import (
                    quantize_hc_mix_weights_fp8,
                )

                self._mix_fp8 = quantize_hc_mix_weights_fp8(
                    self.input_mix_weight_down.weight.data,
                    permute_pad_up_weight(
                        self.input_mix_weight_up.weight, self.hc_count
                    ),
                )
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            _is_hip
            and hyper_input_normed.shape[0] >= _HIP_PREFILL_MIX_MIN_ROWS
            and hc_mix_prefill_supported(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            )
        ):
            mixed_input = hc_mix_prefill(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            w_down_bf16, w_up_bf16 = self._bf16_mix_weights()
            mixed_input = self._mix_compute(
                hyper_input_normed,
                w_down_bf16,
                w_up_bf16,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        if self._gate_early_ok(hyper_input):
            return mixed_input, self._early_gate(hyper_input, hyper_input_normed)
        partials = None
        stream = self._gate_stream
        if (
            stream is not None
            and hyper_input.shape[0] == 1
            and hyper_input.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import hc_combine_gate

            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                partials = hc_combine_gate(
                    hyper_input_normed, self.block_inject_weight.weight
                )
            hyper_input_normed.record_stream(stream)
        return mixed_input, (hyper_input, hyper_input_normed, partials)

    def _gate_early_ok(self, hyper_input: torch.Tensor) -> bool:
        """Whether the combine gate for this boundary can be run at mix time."""
        return bool(
            self._gate_early
            and self._split_combine_ok
            and hyper_input.is_cuda
            and hyper_input.dtype == self.block_inject_weight.weight.dtype
            and hyper_input.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dim() == 2
            and hyper_input.shape[0] <= 32
        )

    def _early_gate(self, hyper_input: torch.Tensor, hyper_input_normed: torch.Tensor):
        """Run the split gate kernel now; `combine` is then apply-only.

        Values are bit-identical to the gate stage inside `hc_combine_split`;
        only its position in the stream changes.
        """
        from sglang.kernels.ops.elementwise.hc_combine import hc_combine_gate

        rows = hyper_input_normed.shape[0]
        partials = hc_combine_gate(
            hyper_input_normed,
            self.block_inject_weight.weight.data,
            self.hc_count,
            self.hidden_size,
            partials=self._early_partials_buf[:rows],
        )
        return hyper_input, hyper_input_normed, partials

    def _side_gate(
        self, hyper_input: torch.Tensor, gate_stream: Optional[torch.cuda.Stream]
    ):
        """`_early_gate` as an `hc_norm_mix2` `after_normed` hook on `gate_stream`.

        Returns ``(hook, partials)``, or ``(None, None)`` to keep the gate inline.
        """
        from sglang.srt.environ import HCGateEarly

        if (
            gate_stream is None
            or not self._gate_early_ok(hyper_input)
            or self._gate_early != HCGateEarly.MOVED
        ):
            return None, None
        from sglang.kernels.ops.elementwise.hc_combine import hc_combine_gate

        partials = self._early_partials_buf[: hyper_input.shape[0]]

        def hook(hyper_input_normed: torch.Tensor) -> None:
            gate_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(gate_stream):
                hc_combine_gate(
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                    partials=partials,
                )

        return hook, partials

    def combine_and_normalize(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        next_norm: Optional[GroupedGemmaRMSNorm],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return the combined residual and the next ``mix``'s ``prepared_norm``.

        That is the [M, HC * NP] FP32 partial sums of squares on the fused path,
        ``next_norm`` of the BF16-rounded residual on the decode combine-norm path,
        and None otherwise or when ``next_norm`` is None.
        Pass ``next_norm`` only when no PLE or other update touches the residual first.
        """
        hyper_input, _, partials = residuals
        if self._gate_early:
            # Early-gate partials belong to the split apply kernel in `combine`.
            return self.combine(block_output, residuals), None
        # Fused mix: partials are [M, HC] inject logits; SM100: [M, 8, 4] gate partials.
        # This check tells them apart only because ROCm never sets _gate_stream.
        if self._fused_hc_ok and partials is not None:
            from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_apply_inject

            out, sumsq = hc_apply_inject(
                h=hyper_input, y=block_output.contiguous(), g=partials
            )
            return out, (sumsq if next_norm is not None else None)
        if (
            partials is not None
            and next_norm is not None
            and next_norm.group_size == self.hidden_size
            and next_norm.weight.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply_norm,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply_norm(
                block_output,
                hyper_input,
                partials,
                next_norm.weight,
                next_norm.variance_epsilon,
            )
        hyper_input_normed = residuals[1]
        if (
            _is_hip
            and partials is None
            and next_norm is not None
            and next_norm.group_size == self.hidden_size
            and 0 < hyper_input.shape[0] <= _HIP_COMBINE_NORM_MAX_ROWS
            and hc_combine_norm_supported(
                block_output, hyper_input, hyper_input_normed, self.hidden_size
            )
        ):
            return hc_combine_norm(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                next_norm.weight,
                next_norm.variance_epsilon,
                self.hc_count,
                self.hidden_size,
            )
        return self.combine(block_output, residuals), None

    def combine(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        shared_output: Optional[torch.Tensor] = None,
        shared_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """`shared_output`/`shared_gate` carry the deferred shared-expert join
        (SGLANG_SHARED_GATE_EARLY): ``block_output`` is then the routed output only."""
        hyper_input, hyper_input_normed = residuals[0], residuals[1]
        partials = residuals[2] if len(residuals) > 2 else None
        if self._gate_early:
            if (
                partials is not None
                and block_output.is_cuda
                and block_output.dtype == hyper_input.dtype
                and 0 < block_output.shape[0] <= 32
                and (
                    shared_output is None
                    or (
                        shared_output.shape == block_output.shape
                        and shared_output.dtype == block_output.dtype
                        and shared_output.is_contiguous()
                        and shared_gate is not None
                    )
                )
            ):
                # R1/R6: the gate was computed at mix time and the shared-expert
                # join (if any) is folded in here, so this is the only kernel left
                # on the boundary's post-block critical path.
                from sglang.kernels.ops.elementwise.hc_combine import (
                    hc_combine_apply,
                )

                return hc_combine_apply(
                    block_output,
                    hyper_input,
                    partials,
                    self.hc_count,
                    self.hidden_size,
                    shared_output=shared_output,
                    shared_gate=shared_gate,
                )
            partials = None
        if shared_output is not None:
            # No fused apply for this shape: reproduce the standalone epilogue.
            from sglang.kernels.ops.elementwise.elementwise import (
                fused_gate_sigmoid_mul_add_precomputed,
            )

            block_output = fused_gate_sigmoid_mul_add_precomputed(
                block_output, shared_output, shared_gate
            )
        if self._fused_hc_ok and partials is not None:
            from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_apply_inject

            return hc_apply_inject(
                h=hyper_input, y=block_output.contiguous(), g=partials
            )[0]
        if partials is not None:
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply(block_output, hyper_input, partials)
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if _is_npu:
            from sgl_kernel_npu.operators.hyper_conn import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)

        return _dispatch_hc_combine(
            self,
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
        )

    def combine_then_mix(
        self,
        block_output: torch.Tensor,
        residuals,
        next_hc: "GatedResidual",
        shared_output: Optional[torch.Tensor] = None,
        shared_gate: Optional[torch.Tensor] = None,
        fused_attr: str = "_apply_mix_fused",
        gate_stream: Optional[torch.cuda.Stream] = None,
    ):
        """Combine this boundary and norm/mix the next one in one launch.

        `shared_output`/`shared_gate` carry R6's deferred shared-expert join,
        which the fused prologue folds in the way `hc_combine_apply` would.
        `fused_attr` names the flag that authorises the fold: R7's
        `_apply_mix_fused` for the attention->MoE seam inside a layer, H2's
        `_layer_apply_fused` for the layer->layer one. `gate_stream` is as in `mix`.
        """
        hyper_input, hyper_input_normed = residuals[0], residuals[1]
        gate_partials = residuals[2] if len(residuals) > 2 else None
        inject_w = self.block_inject_weight.weight
        shared_ok = shared_output is None or (
            shared_gate is not None
            and shared_output.shape == (hyper_input.shape[0], self.hidden_size)
            and shared_output.dtype == hyper_input.dtype
            and shared_output.is_cuda
            and shared_output.is_contiguous()
            and shared_gate.dtype == torch.float32
            and shared_gate.is_contiguous()
        )
        if (
            gate_partials is not None
            and shared_ok
            and getattr(self, fused_attr, False)
            and next_hc._mix2_supported(hyper_input)
        ):
            from sglang.srt.layers.hc_mix2_triton import (
                hc_apply_norm_mix2_supported,
                hc_norm_mix2,
            )

            w_down, w_up, s_down, s_up = next_hc._mix2_weights()
            if (
                next_hc._gate_early_ok(hyper_input)
                and self.hc_count == next_hc.hc_count
                and self.hidden_size == next_hc.hidden_size
                and hc_apply_norm_mix2_supported(self.hidden_size, w_down)
                and block_output.shape == (hyper_input.shape[0], self.hidden_size)
                and block_output.dtype == hyper_input.dtype
                and block_output.is_cuda
                and block_output.is_contiguous()
            ):
                # R7: this boundary's apply is the next K0's prologue -- the
                # branch CTA that norms the row is the one that would have
                # written it, so the apply launch and the residual round trip
                # both go away.
                side_gate, side_partials = next_hc._side_gate(hyper_input, gate_stream)
                mixed, normed, next_partials, applied = hc_norm_mix2(
                    hyper_input,
                    next_hc.hc_norm.weight,
                    next_hc.hc_norm.variance_epsilon,
                    w_down,
                    w_up,
                    next_hc.hc_count,
                    next_hc.hidden_size,
                    None,
                    s_down,
                    s_up,
                    inject_weight=(
                        next_hc.block_inject_weight.weight.data
                        if next_hc._gate_early == 1
                        else None
                    ),
                    apply_inputs=(
                        (block_output, gate_partials)
                        if shared_output is None
                        else (
                            block_output,
                            gate_partials,
                            shared_output,
                            shared_gate,
                        )
                    ),
                    after_normed=side_gate,
                )
                assert applied is not None
                if side_partials is not None:
                    return mixed, (applied, normed, side_partials)
                if next_partials is None:
                    return mixed, next_hc._early_gate(applied, normed)
                return mixed, (applied, normed, next_partials)
        if (
            shared_output is None
            and (gate_partials is None or self._gate_early)
            and next_hc._fused_mix_supported(hyper_input)
            and self.hc_count == next_hc.hc_count
            and self.hidden_size == next_hc.hidden_size
            and block_output.shape == (hyper_input.shape[0], self.hidden_size)
            and hyper_input_normed.shape == hyper_input.shape
            and block_output.is_cuda
            and block_output.device == hyper_input.device
            and hyper_input_normed.device == hyper_input.device
            and inject_w.device == hyper_input.device
            and block_output.dtype == torch.bfloat16
            and hyper_input_normed.dtype == torch.bfloat16
            and inject_w.dtype == torch.bfloat16
            and block_output.is_contiguous()
            and hyper_input_normed.is_contiguous()
            and inject_w.is_contiguous()
        ):
            from sglang.srt.layers.hc_fused_triton import hc_fused_combine_norm_mix

            mixed, new_residual, normed = hc_fused_combine_norm_mix(
                block_output,
                hyper_input,
                hyper_input_normed,
                inject_w,
                next_hc.hc_norm.weight,
                next_hc.hc_norm.variance_epsilon,
                next_hc.input_mix_weight_down.weight,
                next_hc.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            )
            return mixed, (new_residual, normed, None)
        return next_hc.mix(
            self.combine(block_output, residuals, shared_output, shared_gate),
            gate_stream=gate_stream,
        )


HYPERCONNECTION_CLASS_DICT = {
    "hyperconnection_average": HyperConnectionBase,
    "gated_residual_simple": GatedResidual,
}
