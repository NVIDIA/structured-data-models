# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import TypeAlias

import torch
import torch.nn.functional as F
from torch import Tensor

_RMSNormCast: TypeAlias = Callable[..., Tensor]

_triton_rms_norm_cast: _RMSNormCast | None = None
try:
    from sdm._kernels.triton.rms_norm_cast import (
        rms_norm_cast as _triton_rms_norm_cast_impl,
    )
except ImportError:
    pass
else:
    _triton_rms_norm_cast = _triton_rms_norm_cast_impl


def rms_norm_cast(
    x: Tensor,
    weight: Tensor | None,
    eps: float,
    rope: tuple[Tensor, Tensor] | None = None,
    rotation: tuple[Tensor, Tensor] | None = None,
    factor: Tensor | None = None,
) -> Tensor:
    """Apply RMSNorm over the last dimension and cast to the autocast dtype.

    The output uses the autocast dtype of the input device while autocast is
    enabled, and the input dtype otherwise.

    Args:
        x: Input tensor with shape ``[..., C]``, where ``C`` is the number
            of channels.
        weight: Scale tensor with shape ``[C]``, or ``None`` for no scaling.
        eps: Constant added to the mean square before normalization.
        rope: Optional cosine and sine tables with shape ``[S, C // 2]``
            for split-half rotary embeddings. The input then has shape
            ``[..., S, H, C]``, where ``S`` is the sequence length and ``H``
            is the number of heads. Rotation rounds in the input dtype.
        rotation: Optional cosine and sine tables with shape broadcastable
            to ``[..., R]`` that rotate the normalized channel pairs
            ``(i, i + R)`` for ``R <= C // 2``. Channels from ``2 * R`` on
            are not rotated.
        factor: Optional factor with shape broadcastable to ``[..., 1]``
            that multiplies the normalized output.
    """
    out_dtype = (
        torch.get_autocast_dtype(x.device.type)
        if torch.is_autocast_enabled(x.device.type)
        else x.dtype
    )
    if (
        _triton_rms_norm_cast is not None
        and x.is_cuda
        and x.dtype in {torch.float16, torch.bfloat16, torch.float32}
        and x.size(-1) in {32, 64, 128, 256, 512}
        and (
            weight is None
            or (
                weight.dtype in {torch.float16, torch.bfloat16, torch.float32}
                and weight.device == x.device
                and weight.shape == x.shape[-1:]
            )
        )
        and (rope is None or rotation is None)
        and (
            rope is None
            or (
                x.dim() >= 3
                and all(
                    table.shape == (x.size(-3), x.size(-1) // 2)
                    and table.dtype == x.dtype
                    and table.device == x.device
                    for table in rope
                )
            )
        )
        and x.numel() > 0
        and not (
            (
                x.requires_grad
                or (weight is not None and weight.requires_grad)
                or any(
                    table.requires_grad
                    for tables in (rope, rotation)
                    if tables is not None
                    for table in tables
                )
                or (factor is not None and factor.requires_grad)
            )
            and torch.is_grad_enabled()
        )
    ):
        return _triton_rms_norm_cast(
            x,
            weight,
            eps,
            rope,
            out_dtype,
            rotation=rotation,
            factor=factor,
        )
    if rope is not None:
        cos, sin = (table.unsqueeze(-2) for table in rope)
        x1, x2 = x.chunk(2, dim=-1)
        x = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    x = F.rms_norm(x, (x.size(-1),), weight, eps)
    if rotation is not None:
        cos, sin = (table.to(x.dtype) for table in rotation)
        width = cos.size(-1)
        x1, x2, rest = x.split([width, width, x.size(-1) - 2 * width], dim=-1)
        x = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest), dim=-1)
    if factor is not None:
        x = x * factor.to(x.dtype)
    return x.to(out_dtype)
