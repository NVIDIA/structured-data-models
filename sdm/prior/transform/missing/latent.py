# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import TableTensor
from sdm.prior.transform._random import (
    draw_count,
    draw_regime,
    log_uniform,
    rank,
    sample_subset,
)
from sdm.prior.transform._table import cell_values, mask_cells


class MaskLatent:
    """Mask column blocks under a latent-factor MAR mechanism.

    Args:
        num_proxies: Inclusive range for the number of proxy columns.
        columns: Range for the fraction of non-proxy columns to mask.
        prevalence: Range for the fraction of rows with the latent factor.
        rate_off: Missing-rate range when the latent factor is inactive.
        rate_on: Missing-rate range when the latent factor is active.
    """

    def __init__(
        self,
        *,
        num_proxies: tuple[int, int] = (1, 3),
        columns: tuple[float, float] = (0.2, 0.6),
        prevalence: tuple[float, float] = (0.1, 0.5),
        rate_off: tuple[float, float] = (0.0, 0.1),
        rate_on: tuple[float, float] = (0.3, 0.9),
    ) -> None:
        self.num_proxies = num_proxies
        self.columns = columns
        self.prevalence = prevalence
        self.rate_off = rate_off
        self.rate_on = rate_on

    def __call__(
        self,
        x: TableTensor,
        y: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[TableTensor, TableTensor]:
        """Mask cells in ``x`` and leave ``y`` unchanged."""
        values = cell_values(x)
        num_rows, num_columns = values.shape
        if num_rows == 0 or num_columns < 2:
            return x, y

        device = x.device
        min_proxies, max_proxies = self.num_proxies
        max_proxies = max(min_proxies, min(max_proxies, num_columns - 1))
        num_proxies = torch.randint(
            min_proxies,
            max_proxies + 1,
            (),
            device=device,
            generator=generator,
        )
        well_observed = values.isfinite().float().mean(dim=-2) >= 0.5
        has_enough = well_observed.sum() >= num_proxies
        is_proxy = sample_subset(
            well_observed | ~has_enough,
            num_proxies,
            generator=generator,
        )
        num_driven = draw_count(
            (~is_proxy).sum(), self.columns, generator=generator
        )
        is_driven = sample_subset(~is_proxy, num_driven, generator=generator)
        max_active_blocks = (is_driven.sum() // 4).clamp(min=1)
        num_blocks = (
            (
                1
                + torch.rand((), device=device, generator=generator)
                * max_active_blocks
            )
            .floor()
            .long()
        )
        block = (
            (
                torch.rand(num_columns, device=device, generator=generator)
                * num_blocks
            )
            .floor()
            .long()
        )
        block = block.masked_fill(~is_driven, -1)
        weight = (
            torch.randn(num_columns, device=device, generator=generator)
            * is_proxy
        )

        max_blocks = max(1, num_columns // 4)
        lower, upper = torch.tensor(
            [self.rate_off, self.rate_on], device=device
        ).unbind(-1)
        rate = (
            draw_regime((2, max_blocks), device=device, generator=generator)
            * (upper - lower)[:, None]
            + lower[:, None]
        )
        noise_scale = log_uniform(
            0.25, 1.0, (), device=device, generator=generator
        )
        prevalence = torch.empty((), device=device).uniform_(
            *self.prevalence, generator=generator
        )

        mean = values.nanmean(dim=-2, keepdim=True)
        std = (values - mean).square().nanmean(dim=-2, keepdim=True).sqrt()
        normalized = ((values - mean) / std.clamp(min=1e-6)).nan_to_num(0.0)
        score = normalized @ weight[:, None]
        score = score.squeeze(-1)
        score = (score - score.mean()) / score.std(correction=0).clamp(
            min=1e-6
        )
        score += noise_scale * torch.randn(
            num_rows, device=device, generator=generator
        )
        expected_on = prevalence * num_rows
        num_on = (
            (expected_on + torch.rand((), device=device, generator=generator))
            .floor()
            .long()
        )
        factor_on = rank(score) >= num_rows - num_on

        block_rate = torch.where(
            factor_on[:, None], rate[1][None, :], rate[0][None, :]
        )
        missing_by_block = (
            torch.rand(block_rate.shape, device=device, generator=generator)
            < block_rate
        )
        missing = missing_by_block.gather(
            -1, block.clamp(min=0)[None, :].expand_as(values)
        )
        return mask_cells(x, missing & (block >= 0)[None, :]), y
