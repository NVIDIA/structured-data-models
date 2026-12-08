# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import torch
from torch import Tensor

_triton_sage_attention: Callable[..., Tensor] | None = None
try:
    from sdm._kernels.triton.attn_fwd__qk_i8__pv_e4m3__scale_block import (
        attn_fwd__qk_i8__pv_e4m3__scale_block as _triton_sage_attention_impl,
    )
except ImportError:
    pass
else:
    _triton_sage_attention = _triton_sage_attention_impl


@torch.library.custom_op("sdm::sage_attention", mutates_args=())
def sage_attention(
    q: Tensor,  # [B, Hq, Q, C]
    k: Tensor,  # [B, Hkv, KV, C]
    v: Tensor,  # [B, Hkv, C, KV]
    ks: Tensor,  # [B, Hkv, KV / 64]
    vs: Tensor,  # [B, Hkv, C]
    dtype: torch.dtype,
    scale: float | None,
    context_tile: int,
) -> Tensor:  # [B, Hq, Q, C]
    """Run the INT8/FP8 kernel as one operator, which `torch.compile` calls
    without tracing it.
    """
    assert _triton_sage_attention is not None
    return _triton_sage_attention(
        q=q,
        k=k,
        v=v,
        ks=ks,
        vs=vs,
        dtype=dtype,
        scale=scale,
        context_tile=context_tile,
    )


@sage_attention.register_fake
def _sage_attention_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    ks: Tensor,
    vs: Tensor,
    dtype: torch.dtype,
    scale: float | None,
    context_tile: int,
) -> Tensor:
    return q.new_empty(q.size(), dtype=dtype)
