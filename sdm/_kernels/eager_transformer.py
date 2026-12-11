# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional eager inference kernels with ordinary PyTorch fallbacks."""

from __future__ import annotations

from types import ModuleType

import torch
import torch.nn.functional as F
from torch import Tensor

_native: ModuleType | None = None
try:
    from sdm._kernels.triton import eager_transformer as _implementation
except ImportError:
    pass
else:
    _native = _implementation


def supported(x: Tensor) -> bool:
    """Whether the strided input can use the inference kernels."""
    if (
        _native is None
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not x.is_cuda
        or x.dtype not in {torch.float16, torch.float32}
        or x.numel() == 0
        or x.stride(-1) != 1
    ):
        return False
    shape, strides = tuple(x.shape), x.stride()
    while len(shape) > 4:
        if shape[0] != 1 and strides[0] != shape[1] * strides[1]:
            return False
        shape = (shape[0] * shape[1], *shape[2:])
        strides = strides[1:]
    return x.dim() >= 2


def layer_norm_cast(
    x: Tensor, weight: Tensor, bias: Tensor | None, eps: float
) -> Tensor:
    """Normalize the final dimension and cast for the following projection."""
    dtype = (
        torch.get_autocast_dtype(x.device.type)
        if x.dtype != torch.float64
        and torch.is_autocast_enabled(x.device.type)
        else x.dtype
    )
    if (
        supported(x)
        and x.size(-1) in {128, 512}
        and weight.device == x.device
        and weight.dtype in {torch.float16, torch.float32}
        and weight.shape == x.shape[-1:]
        and weight.is_contiguous()
        and (
            bias is None
            or (
                bias.device == x.device
                and bias.dtype in {torch.float16, torch.float32}
                and bias.shape == weight.shape
                and bias.is_contiguous()
            )
        )
    ):
        assert _native is not None
        return _native.layer_norm(x, weight, bias, eps, dtype=dtype)
    return F.layer_norm(x, (x.size(-1),), weight, bias, eps).to(dtype)


def linear_gelu(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """Fuse the projection and exact GELU, preserving FP16 rounding points."""
    if (
        supported(x)
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.float16
        and x.is_contiguous()
        and weight.size(1) in {128, 512}
        and x.size(-1) == weight.size(1)
        and weight.device == x.device
        and weight.dtype in {torch.float16, torch.float32}
        and weight.is_contiguous()
        and bias is not None
        and bias.device == x.device
        and bias.dtype in {torch.float16, torch.float32}
        and bias.shape == weight.shape[:1]
        and bias.is_contiguous()
    ):
        assert _native is not None
        return _native.linear_gelu(x, weight, bias)
    return F.gelu(F.linear(x, weight, bias))


def rotary(
    x: Tensor, inv_freq: Tensor, table: Tensor | None
) -> tuple[Tensor, Tensor]:
    """Apply split-half RoPE, reusing prefixes of the supplied angle table."""
    assert _native is not None
    if table is None or table.size(1) < x.size(-3):
        table = _native.rotary_tables(inv_freq, x.size(-3))
    return _native.rotary(x, table), table


def qass(
    query: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    scale: Tensor,
) -> Tensor:
    """Fuse the gate MLP and query scaling with FP16 intermediate rounding."""
    assert _native is not None
    return _native.qass(query, w1, b1, w2, b2, scale)
