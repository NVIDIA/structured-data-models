# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import Tensor

QUANTILES = (
    0.001,
    0.005,
    *[i / 100 for i in range(1, 100)],
    0.995,
    0.999,
)


def quantile_increments() -> Tensor:  # [Q]
    """Scales of the softplus increments from the median quantile.

    The scales are gaps of standard normal quantiles, and positive increments
    keep predicted quantiles from crossing.
    """
    levels = torch.tensor(QUANTILES, dtype=torch.float64)
    gaps = torch.special.ndtri(levels).diff() / math.log(2.0)
    median = QUANTILES.index(0.5)
    return torch.cat([gaps[:median], gaps.new_zeros(1), gaps[median:]]).float()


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
    length = x.size(-1)
    finite = x.isfinite()
    first = finite.int().argmax(-1).where(finite.any(-1), length)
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
        if fraction < 1.0:
            spreads.append(var.sqrt().where(enough, 0.0))
        iqr = _quantile(ordered, last, 0.75) - _quantile(ordered, last, 0.25)
        spreads.append(iqr.where(enough, 0.0))
    ratios = torch.stack(spreads, dim=-1) / scale.clamp(min=1e-12)
    features.append(ratios.clamp(min=1e-3).log())
    return torch.cat(features, dim=-1)


def _quantile(
    ordered: Tensor,  # [N, T]
    last: Tensor,  # [N]
    p: float,
) -> Tensor:  # [N]
    # Linear interpolation between the sorted values up to index ``last``:
    pos = p * last.float()
    lo = pos.floor().long()
    hi = (lo + 1).minimum(last)
    v_lo = ordered.gather(1, lo[:, None]).squeeze(1)
    v_hi = ordered.gather(1, hi[:, None]).squeeze(1)
    return v_lo + (v_hi - v_lo) * (pos - lo.float())
