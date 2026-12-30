# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import Tensor


def _ndtri(x: Tensor) -> Tensor:
    # MPS does not implement 'torch.special.ndtri', so use 'erfinv' instead.
    if x.device.type == "mps":
        return x.mul(2.0).sub_(1.0).erfinv_().mul_(math.sqrt(2.0))
    return torch.special.ndtri(x)


def _isfinite(x: Tensor) -> Tensor:
    # Equal to 'x.isfinite()', which allocates 'x.abs()' on the way.
    return x.gt(-math.inf).logical_and_(x.lt(math.inf))


def _constant_feature_mask(
    var: Tensor,
    mean: Tensor,
    num_samples: int | Tensor,
) -> Tensor:
    # Match scikit-learn's error bound regardless of the storage dtype.
    n_eps = num_samples * torch.finfo(torch.float64).eps
    upper_bound = n_eps * var + (n_eps * mean) ** 2
    return var <= upper_bound


def _mean_std(
    x: Tensor, count: Tensor, *, correction: int = 0
) -> tuple[Tensor, Tensor]:
    """Fit column statistics ignoring NaNs, given counts clamped to one."""
    unit = None
    if x.device.type == "mps":
        # MPS lacks float64. Normalize before squaring so even variances
        # outside float32 range yield a representable standard deviation.
        x = x.float()
        if x.size(-2) == 0:
            mean = x.sum(-2, keepdim=True)
            return mean, torch.zeros_like(mean)
        unit = x.abs().nan_to_num_().amax(dim=-2, keepdim=True)
        unit.masked_fill_(unit == 0, 1.0)
        mean = (x / unit).nansum(-2, keepdim=True).div_(count).mul_(unit)
        centered = (x - mean).div_(unit)
        # Correct rounding of the mean for columns with large offsets.
        residual = centered.nansum(-2, keepdim=True).div_(count)
        mean.addcmul_(residual, unit)
        centered.sub_(residual)
    else:
        mean = x.nansum(-2, keepdim=True, dtype=torch.float64).div_(count)
        centered = x - mean

    var = centered.square_().nansum(-2, keepdim=True)
    if correction:
        var /= (count - correction).clamp_(min=1)
    else:
        var /= count
        offset = mean if unit is None else mean / unit
        var.masked_fill_(_constant_feature_mask(var, offset, count), 0.0)
    std = var.sqrt_()
    if unit is not None:
        std.mul_(unit)
    return mean, std
