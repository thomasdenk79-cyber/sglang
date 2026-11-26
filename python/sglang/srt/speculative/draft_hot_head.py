"""Hot-token slicing of an FP8 target lm_head for a reduced-vocabulary draft."""

from __future__ import annotations

from typing import Tuple

import torch

FP8_HEAD_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)


def is_fp8_head(head: torch.Tensor) -> bool:
    return head.dtype in FP8_HEAD_DTYPES


def slice_hot_fp8_head(
    head: torch.Tensor,
    weight_scale: torch.Tensor,
    hot_token_id: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather the hot vocabulary rows of an FP8 lm_head.

    Fp8LinearMethod stores the weight transposed, ``[hidden, vocab]``, so the
    vocabulary is axis 1: indexing axis 0 with token ids, as the dense path
    does, reads the wrong axis. The result keeps the target's memory layout
    (``[hot, hidden]`` storage viewed as ``[hidden, hot]``) and the target's
    weight-scale shape convention, so the target's quant method applies as is.
    """
    if head.dim() != 2:
        raise ValueError(f"FP8 lm_head must be 2-D, got shape {tuple(head.shape)}")
    vocab_size = head.shape[1]
    num_hot = hot_token_id.numel()
    if num_hot and (
        int(hot_token_id.min()) < 0 or int(hot_token_id.max()) >= vocab_size
    ):
        raise ValueError(
            "speculative token map does not fit the FP8 lm_head vocabulary axis "
            f"(weight shape {tuple(head.shape)}, expected [hidden, vocab])"
        )

    hot_head = head.t()[hot_token_id].contiguous().t()

    if weight_scale.numel() == 1:
        hot_scale = weight_scale
    elif weight_scale.numel() == vocab_size:
        hot_shape = [
            num_hot if size == vocab_size else size for size in weight_scale.shape
        ]
        hot_scale = (
            weight_scale.reshape(-1)[hot_token_id].reshape(hot_shape).contiguous()
        )
    else:
        raise ValueError(
            "FP8 lm_head weight_scale must be per-tensor or per-vocabulary-row, got "
            f"shape {tuple(weight_scale.shape)} for weight shape {tuple(head.shape)}"
        )
    return hot_head, hot_scale
