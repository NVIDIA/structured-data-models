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


def rotary_tables(inv_freq: Tensor, length: int) -> Tensor:
    """Build cached split-half rotation tables."""
    assert _native is not None
    return _native.rotary_tables(inv_freq, length)


def rotary(x: Tensor, table: Tensor) -> Tensor:
    """Rotate query or key heads with cached angles."""
    assert _native is not None
    return _native.rotary(x, table)


def qass(
    query: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    scale: Tensor | None,
    scale_weights: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    log_key_len: float = 0.0,
) -> Tensor:
    """Fuse the gate MLP and query scaling with FP16 intermediate rounding."""
    assert _native is not None
    return _native.qass(
        query, w1, b1, w2, b2, scale, scale_weights, log_key_len
    )


def short_attention(
    query: Tensor, key: Tensor, value: Tensor, scale: float | None = None
) -> Tensor | None:
    """Use one softmax tile for short FP16 sequences and narrow heads."""
    if (
        not supported(query)
        or query.dim() != 4
        or (scale is not None and scale <= 0)
        or query.dtype != torch.float16
        or key.dtype != query.dtype
        or value.dtype != query.dtype
        or query.size(-1) != 16
        or query.size(1) < 1
        or not 1 <= key.size(1) <= 512
        or (key.size(1) > 128 and query.size(1) > 8)
        or (query.size(0) < 64 and query.size(1) <= 512)
        or (query.size(0) <= 128 and key.size(1) <= 32)
        or key.shape != value.shape
        or query.size(0) != key.size(0)
        or query.shape[-2:] != key.shape[-2:]
        or key.device != query.device
        or value.device != query.device
        or key.stride(-1) != 1
        or value.stride(-1) != 1
    ):
        return None
    assert _native is not None
    tile = 32 if key.size(1) <= 32 else 64 if key.size(1) <= 128 else 16
    return _native.short_attention(query, key, value, bm=tile, scale=scale)


def scalar_mlp(
    x: Tensor, w1: Tensor, b1: Tensor | None, w2: Tensor, b2: Tensor | None
) -> Tensor | None:
    """Fuse the two projections and exact GELU for a scalar input."""
    if (
        x.numel() != 1
        or not supported(x)
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.float16
        or w1.shape != (64, 1)
        or w2.dim() != 2
        or w2.size(1) != 64
        or b1 is None
        or b2 is None
        or b1.shape != (64,)
        or b2.shape != w2.shape[:1]
        or any(
            t.device != x.device
            or t.dtype not in {torch.float16, torch.float32}
            or not t.is_contiguous()
            for t in (w1, b1, w2, b2)
        )
    ):
        return None
    assert _native is not None
    return _native.scalar_mlp(x, w1, b1, w2, b2)


def _parameters(x: Tensor, *values: Tensor | None) -> bool:
    return all(
        t is None
        or (
            t.device == x.device
            and t.dtype in {torch.float16, torch.float32}
            and t.is_contiguous()
        )
        for t in values
    )


def norm_qkv_rope(
    x: Tensor,
    nw: Tensor,
    nb: Tensor | None,
    w: Tensor,
    b: Tensor | None,
    table: Tensor,
    eps: float,
) -> Tensor | None:
    """Normalize and project packed 128-channel QKV, then rotate Q and K."""
    if (
        not supported(x)
        or x.size(-1) != 128
        or w.shape != (384, 128)
        or nw.shape != (128,)
        or (nb is not None and nb.shape != (128,))
        or (b is not None and b.shape != (384,))
        or table.shape[0] != 2
        or table.size(1) < x.size(-2)
        or table.size(-1) != 8
        or not _parameters(x, nw, nb, w, b, table)
    ):
        return None
    assert _native is not None
    return _native.norm_qkv_rope(x, nw, nb, w, b, table, eps)


def project_add_norm(
    attention: Tensor,
    query: Tensor,
    w: Tensor,
    b: Tensor | None,
    nw: Tensor,
    nb: Tensor | None,
    eps: float,
    out: Tensor | None = None,
) -> tuple[Tensor, Tensor] | None:
    """Project attention, add the residual, and normalize for the MLP."""
    n = attention.size(-1)
    if (
        not supported(query)
        or attention.dtype != torch.float16
        or not attention.is_contiguous()
        or attention.device != query.device
        or n not in {128, 512}
        or (n == 512 and attention.numel() // n > 512)
        or w.shape != (n, n)
        or nw.shape != (n,)
        or (b is not None and b.shape != (n,))
        or (nb is not None and nb.shape != (n,))
        or (
            out is not None
            and (out.shape != attention.shape or not supported(out))
        )
        or not _parameters(query, w, b, nw, nb)
    ):
        return None
    assert _native is not None
    return _native.project_add_norm(attention, query, w, b, nw, nb, eps, out)


def linear_add(
    x: Tensor,
    w: Tensor,
    b: Tensor | None,
    residual: Tensor,
    out: Tensor | None = None,
) -> Tensor:
    """Add the residual in the projection epilogue with FP16 rounding."""
    n, k = w.shape
    if (
        supported(residual)
        and x.dtype == torch.float16
        and x.device == residual.device
        and x.is_contiguous()
        and n in {128, 512}
        and (n == 128 or x.numel() // k <= 512)
        and x.size(-1) == k
        and residual.shape == (*x.shape[:-1], n)
        and (b is None or b.shape == (n,))
        and (out is None or (out.shape == residual.shape and supported(out)))
        and _parameters(x, w, b)
    ):
        assert _native is not None
        return _native.linear_add(x, w, b, residual, out)
    return torch.add(F.linear(x, w, b), residual, out=out)


def cross_attention_block(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    qkv_weight: Tensor,
    qkv_bias: Tensor | None,
    projection_weight: Tensor,
    projection_bias: Tensor | None,
    mlp_norm_weight: Tensor,
    mlp_norm_bias: Tensor | None,
    first_weight: Tensor,
    first_bias: Tensor | None,
    last_weight: Tensor,
    last_bias: Tensor | None,
    eps: float,
    mlp_eps: float,
    out: Tensor | None = None,
) -> Tensor | None:
    """Fuse the 128-channel block for long queries and 128 cached keys."""
    if (
        not supported(query)
        or query.dtype != torch.float16
        or query.size(-1) != 128
        or query.size(-2) < 8192
        or not query.is_contiguous()
        or key.shape != (*query.shape[:-2], 128, 128)
        or value.shape != key.shape
        or key.stride() != value.stride()
        or key.stride(-1) != 1
        or key.dtype != query.dtype
        or value.dtype != query.dtype
        or key.device != query.device
        or value.device != query.device
        or norm_weight.shape != (128,)
        or mlp_norm_weight.shape != (128,)
        or qkv_weight.shape != (384, 128)
        or projection_weight.shape != (128, 128)
        or first_weight.shape != (256, 128)
        or last_weight.shape != (128, 256)
        or any(
            bias is not None and bias.shape != (size,)
            for bias, size in (
                (norm_bias, 128),
                (qkv_bias, 384),
                (projection_bias, 128),
                (mlp_norm_bias, 128),
                (first_bias, 256),
                (last_bias, 128),
            )
        )
        or not _parameters(
            query,
            norm_weight,
            norm_bias,
            qkv_weight,
            qkv_bias,
            projection_weight,
            projection_bias,
            mlp_norm_weight,
            mlp_norm_bias,
            first_weight,
            first_bias,
            last_weight,
            last_bias,
        )
        or (
            out is not None
            and (
                out.shape != query.shape
                or out.dtype != query.dtype
                or out.device != query.device
                or not out.is_contiguous()
            )
        )
    ):
        return None
    assert _native is not None
    return _native.cross_attention_block(
        query=query,
        key=key,
        value=value,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        qkv_weight=qkv_weight,
        qkv_bias=qkv_bias,
        projection_weight=projection_weight,
        projection_bias=projection_bias,
        mlp_norm_weight=mlp_norm_weight,
        mlp_norm_bias=mlp_norm_bias,
        first_weight=first_weight,
        first_bias=first_bias,
        last_weight=last_weight,
        last_bias=last_bias,
        eps=eps,
        mlp_eps=mlp_eps,
        out=out,
    )
