# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch


def log_uniform(
    low: float,
    high: float,
    size: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Draw values whose logarithms are uniformly distributed."""
    return (
        torch.empty(size, device=device)
        .uniform_(math.log(low), math.log(high), generator=generator)
        .exp()
    )


def draw_regime(
    size: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Draw rates in ``[0, 1]`` that share regimes along the last axis."""
    mean = torch.rand(
        size[:-1], device=device, dtype=torch.float64, generator=generator
    ).clamp(1e-6, 1 - 1e-6)
    concentration = log_uniform(
        1e-1, 1e4, size[:-1], device=device, generator=generator
    ).double()
    alpha = (concentration * mean).unsqueeze(-1).expand(size)
    beta = (concentration * (1 - mean)).unsqueeze(-1).expand(size)
    # PyTorch has no public generator-aware gamma sampler.
    a = torch._standard_gamma(alpha, generator=generator)
    b = torch._standard_gamma(beta, generator=generator)
    return (a / (a + b)).float()


def draw_count(
    total: torch.Tensor,
    bounds: tuple[float, float],
    *,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Draw an integer count between two fractions of ``total``."""
    low, high = bounds
    total_float = total.to(torch.float64)
    lower = (total_float * low).ceil().clamp(min=1)
    upper = torch.maximum(
        lower,
        torch.minimum(total_float, (total_float * high).floor()),
    )
    draw = torch.rand(total.shape, device=total.device, generator=generator)
    return (lower + draw * (upper - lower + 1)).floor().long().minimum(total)


def rank(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Return the stable rank of each entry along ``dim``."""
    dim %= x.dim()
    order = x.argsort(dim=dim, stable=True)
    shape = [1] * x.dim()
    shape[dim] = x.size(dim)
    position = torch.arange(x.size(dim), device=x.device).view(shape)
    return torch.empty_like(order).scatter_(
        dim, order, position.expand_as(order)
    )


def sample_subset(
    eligible: torch.Tensor,
    count: torch.Tensor,
    *,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Select ``count`` random entries from a boolean vector."""
    score = torch.rand(
        eligible.shape, device=eligible.device, generator=generator
    )
    position = rank(score.masked_fill(~eligible, 2.0))
    return (position < count.unsqueeze(-1)) & eligible
