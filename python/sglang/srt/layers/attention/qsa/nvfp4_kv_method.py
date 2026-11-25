# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""NVFP4 KV recipe for Qwen QSA pools.

PORT SOURCE: donor ``sglang-donor-lkg-base`` @
``f9bf31ad1a7336e075f3965d9b1f45fee8ffb4b0``, class
``QSANVFP4KVCacheMethod`` in
``python/sglang/srt/layers/quantization/fp4_kv_cache_quant_method.py``
(Apache-2.0). Defined in a separate SGLang-side module: upstream pin
``0fde0356cc44bca9a7727a3a2e2c2d10cd5bd30f`` keeps its own
``fp4_kv_cache_quant_method.py`` and ``KV_CACHE_ATTENTION_ACCESS_REGISTRY``
unchanged. Only the QSA allocators consult this factory.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    NVFP4KVCacheMethod,
)


class QSANVFP4KVCacheMethod(NVFP4KVCacheMethod):
    """NVFP4 KV for Qwen QSA pools.

    QSA never hands the pool to a full-attention kernel: its top-k and prefix
    gathers dequantize NVFP4 rows on the way (``nvfp4_kv.py``). The pool stores
    packed E2M1 data plus token-linear E4M3 block scales only, without the
    full-size dequant workspace or the SM100 native scale layout that the
    generic recipe allocates for FlashInfer/TRT-LLM MHA.
    """

    def attention_accesses(self):
        # QSA owns every pool read. The upstream registry describes MHA access
        # kinds; none of them applies to this pool, so intentionally select no
        # access (this also empties needs_dequant_workspace/has_native_fp4_access).
        return ()

    def configure_attention_backends(
        self, prefill_backend: str, decode_backend: str
    ) -> None:
        self._active_attention_accesses = ()

    def has_native_fp4_access(self) -> bool:
        return False

    def needs_native_fp4_scales(self) -> bool:
        return False

    def needs_linear_scale_buffer(self) -> bool:
        return True

    def needs_dequant_workspace(self) -> bool:
        return False

    def dequant_workspace_dtype(self) -> Optional[torch.dtype]:
        return None

    def needs_plain_kv_dequant_read(self) -> bool:
        # Route every plain key()/value() read to dequantize_kv_tensor, which
        # fails loudly instead of handing packed bytes to a kernel.
        return True

    def dequantize_kv_tensor(self, fp4_tensor, scales, layer_id, dtype=None):
        raise NotImplementedError(
            "QSA NVFP4 KV has no plain key()/value() read; read it through the "
            "dequantizing gathers in layers/attention/qsa/nvfp4_kv.py."
        )

    def ensure_global_scale_rows(self, num_rows: int) -> None:
        """Global scales are indexed by model layer id, which can exceed the
        number of full-attention layers this method was sized for."""
        if num_rows <= len(self.k_scales_gpu):
            return
        extra = num_rows - len(self.k_scales_gpu)
        ones = torch.ones(extra, dtype=torch.float32, device=self.k_scales_gpu.device)
        self.k_scales_gpu = torch.cat([self.k_scales_gpu, ones])
        self.v_scales_gpu = torch.cat([self.v_scales_gpu, ones.clone()])
        self.k_scales_float.extend([1.0] * extra)
        self.v_scales_float.extend([1.0] * extra)


QSA_KV_CACHE_QUANT_REGISTRY = {"nvfp4": QSANVFP4KVCacheMethod}


def get_qsa_kv_cache_quant_method(name: str, **kwargs) -> QSANVFP4KVCacheMethod:
    """The KV quant method of a Qwen QSA pool for ``--kv-cache-dtype=name``."""
    cls = QSA_KV_CACHE_QUANT_REGISTRY.get(name)
    if cls is None:
        raise ValueError(
            f"--kv-cache-dtype={name} is not supported for Qwen QSA models; "
            f"supported recipes: {sorted(QSA_KV_CACHE_QUANT_REGISTRY)}."
        )
    return cls(**kwargs)


__all__ = ["QSANVFP4KVCacheMethod", "get_qsa_kv_cache_quant_method"]
