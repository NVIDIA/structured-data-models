# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor


def _nanstd(
    x: Tensor,
    dim: int,
    keepdim: bool,
    ddof: int = 0,
) -> Tensor:
    valid = ~torch.isnan(x)
    n = valid.sum(dim=dim, keepdim=True)
    mean = torch.nansum(x, dim=dim, keepdim=True) / n.clamp(min=1)
    var = torch.nansum((x - mean) ** 2, dim=dim, keepdim=True) / (
        n - ddof
    ).clamp(min=1)
    std = var.sqrt()
    return std if keepdim else std.squeeze(dim)


def _standardize(x: Tensor, clip: float = 100.0) -> Tensor:
    dim = -2
    ddof = 1 if x.shape[dim] > 1 else 0
    mean = torch.nanmean(x, dim=dim, keepdim=True)
    std = _nanstd(x, dim=dim, keepdim=True, ddof=ddof).clamp(min=1e-6)
    return ((x - mean) / std).clamp(-clip, clip)
