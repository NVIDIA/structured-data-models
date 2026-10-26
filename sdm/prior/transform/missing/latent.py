# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior import Correlated, CorrelatedContext, LogUniform, Uniform
from sdm.prior.transform.missing._base import _Mask


class MaskLatent(_Mask):
    """Mask column blocks under an unobserved row factor.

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

    def _latent_regimes(
        self,
        dataset: Tensor,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]:
        r"""Return an unobserved binary row factor and the columns it drives.

        The factor thresholds a noisy random projection of 1-3 well-observed
        proxy columns at a 10-50% prevalence; the driven columns are 20-60%
        of the remaining ones.
        """
        num_rows, num_columns = dataset.shape
        device = dataset.device
        proxy_count = int(
            torch.randint(
                self.num_proxies[0],
                min(self.num_proxies[1], num_columns - 1) + 1,
                (),
                device=device,
                generator=generator,
            ).item()
        )
        observed = dataset.isfinite().float().mean(dim=0) >= 0.5
        candidates = observed.nonzero().flatten()
        if candidates.numel() < proxy_count:
            candidates = torch.arange(num_columns, device=device)
        proxies = candidates[
            self._sample_indices(
                candidates.numel(),
                proxy_count,
                device=device,
                generator=generator,
            )
        ]
        is_proxy = torch.zeros(num_columns, dtype=torch.bool, device=device)
        is_proxy[proxies] = True
        remaining = (~is_proxy).nonzero().flatten()
        column_count = self._sample_count(
            remaining.numel(),
            *self.columns,
            device=device,
            generator=generator,
        )
        columns = remaining[
            self._sample_indices(
                remaining.numel(),
                column_count,
                device=device,
                generator=generator,
            )
        ]

        weight = torch.randn(
            proxy_count,
            device=device,
            dtype=dataset.dtype,
            generator=generator,
        )
        score = dataset[:, proxies].nan_to_num(0.0) @ weight
        score = (score - score.mean()) / score.std().clamp_min(1e-6)
        noise_scale = (
            LogUniform(0.25, 1.0)
            .sample(1, device=device, generator=generator)
            .to(dataset.dtype)
        )
        score = score + noise_scale * torch.randn(
            num_rows, device=device, dtype=dataset.dtype, generator=generator
        )
        prevalence = (
            Uniform(*self.prevalence)
            .sample(1, device=device, generator=generator)
            .to(dataset.dtype)
        )
        threshold = score.quantile(1.0 - prevalence)
        return score > threshold, columns

    def _apply(
        self,
        dataset: Tensor,
        target: Tensor,
        cat_mask: Tensor,
        generator: torch.Generator | None,
    ) -> None:
        if dataset.size(1) < 2:
            return
        factor, columns = self._latent_regimes(dataset, generator)
        num_rows = dataset.size(0)
        device = dataset.device
        block_count = int(
            torch.randint(
                1,
                max(1, columns.numel() // 4) + 1,
                (),
                device=device,
                generator=generator,
            ).item()
        )
        block = torch.randint(
            block_count, (columns.numel(),), device=device, generator=generator
        )
        with CorrelatedContext(generator=generator, device=device):
            low = Correlated(
                Uniform(*self.rate_off), key="Missingness.low_rate"
            ).sample(block_count, device=device)
            high = Correlated(
                Uniform(*self.rate_on), key="Missingness.high_rate"
            ).sample(block_count, device=device)
        rate = torch.where(
            factor.unsqueeze(0), high.unsqueeze(1), low.unsqueeze(1)
        )
        missing = (
            torch.rand(
                block_count, num_rows, device=device, generator=generator
            )
            < rate
        )
        dataset[:, columns] = dataset[:, columns].masked_fill(
            missing[block].t(), torch.nan
        )
