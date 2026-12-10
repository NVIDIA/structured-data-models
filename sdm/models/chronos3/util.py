# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import Tensor


def instance_norm(
    x: Tensor,  # [N, T]
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:  # [N, 1]
    """The location and scale of each row over its observed values."""
    x = x.float()
    loc = x.nanmean(dim=-1, keepdim=True).nan_to_num(0.0)
    scale = (x - loc).square().nanmean(dim=-1, keepdim=True).sqrt()
    scale = scale.nan_to_num(1.0)
    # Constant rows normalize to exactly zero:
    observed = ~x.isnan()
    high = x.where(observed, -torch.inf).amax(dim=-1, keepdim=True)
    low = x.where(observed, torch.inf).amin(dim=-1, keepdim=True)
    constant = high == low
    loc = torch.where(constant, high, loc)
    scale = torch.where(constant | (scale == 0), eps, scale)
    return loc, scale


def frame_features(
    context: Tensor,  # [N, T]
    loc: Tensor,  # [N, 1]
    scale: Tensor,  # [N, 1]
) -> Tensor:  # [N, 11]
    """The level and scale of each row, and the spread of its last windows."""
    degenerate = (scale < 1e-3).float()
    scale = scale.clamp(min=1e-3)
    features = [
        (loc / scale).asinh(),
        loc.sign() * loc.abs().log1p(),
        scale.log(),
        degenerate,
    ]

    x = context.float()
    num_rows, length = x.size()
    finite = x.isfinite()
    first = torch.where(
        finite.any(-1),
        finite.int().argmax(-1),
        torch.full((num_rows,), length, device=x.device),
    )
    num_steps = (length - first).double()
    spreads = []
    for fraction in (1.0, 0.5, 0.25, 0.125):
        window = (num_steps * fraction).floor().long()
        width = min(length, math.ceil(fraction * length))
        values, observed = x[:, -width:], finite[:, -width:]
        from_end = torch.arange(width - 1, -1, -1, device=x.device)
        in_window = (from_end < window[:, None]) & observed
        count = in_window.sum(-1)
        mean = values.where(in_window, 0.0).sum(-1) / count.clamp(min=1)
        var = (values - mean[:, None]).where(in_window, 0.0).square().sum(-1)
        var = var / count.clamp(min=1)
        enough = count >= 2
        ordered = values.where(in_window, torch.inf).sort(dim=-1).values
        last = (count - 1).clamp(min=0)

        def quantile(p: float, ordered: Tensor, last: Tensor) -> Tensor:
            pos = p * last.float()
            lo = pos.floor().long()
            hi = torch.minimum(lo + 1, last)
            v_lo = ordered.gather(1, lo[:, None]).squeeze(1)
            v_hi = ordered.gather(1, hi[:, None]).squeeze(1)
            return v_lo + (v_hi - v_lo) * (pos - lo.float())

        if fraction < 1.0:
            spreads.append(torch.where(enough, var.sqrt(), 0.0))
        spreads.append(
            torch.where(
                enough,
                quantile(0.75, ordered, last) - quantile(0.25, ordered, last),
                0.0,
            )
        )
    ratios = torch.stack(spreads, dim=-1) / scale.clamp(min=1e-12)
    features.append(ratios.clamp(min=1e-3).log())
    return torch.cat(features, dim=-1)


def first_observed(
    patch_mask: Tensor,  # [G, V, N] (bool)
) -> Tensor:  # [G]
    """The first observed context patch of each group.

    Groups without observed patches use their last patch.
    """
    num_patches = patch_mask.size(-1)
    first = patch_mask.int().argmax(dim=-1)  # [G, V]
    first = first.where(patch_mask.any(dim=-1), num_patches)
    first = first.amin(dim=-1)
    return first.where(first < num_patches, num_patches - 1)
