# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior import HP, Correlated, CorrelatedContext, LogUniform, Uniform
from sdm.prior.transform.missing._base import _Mask


class MaskLatent(_Mask):
    """Mask column blocks under an unobserved row factor.

    Args:
        num_proxies: Inclusive range for the number of proxy columns.
        columns: Range for the fraction of non-proxy columns to mask.
        prevalence: Fixed or sampled fraction of rows with the latent factor.
            Defaults to ``Uniform(0.1, 0.5)``.
        rate_off: Sampled missing rate per column block when the latent
            factor is inactive. The blocks share a correlated rate.
            Defaults to ``Uniform(0.0, 0.1)``.
        rate_on: Sampled missing rate per column block when the latent
            factor is active. The blocks share a correlated rate.
            Defaults to ``Uniform(0.3, 0.9)``.
    """

    def __init__(
        self,
        *,
        num_proxies: tuple[int, int] = (1, 3),
        columns: tuple[float, float] = (0.2, 0.6),
        prevalence: HP[float] | float | None = None,
        rate_off: HP[float] | None = None,
        rate_on: HP[float] | None = None,
    ) -> None:
        self.num_proxies = num_proxies
        self.columns = columns
        self.prevalence = HP.from_value(
            Uniform(0.1, 0.5) if prevalence is None else prevalence
        )
        self.rate_off = Uniform(0.0, 0.1) if rate_off is None else rate_off
        self.rate_on = Uniform(0.3, 0.9) if rate_on is None else rate_on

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
                low=self.num_proxies[0],
                high=min(self.num_proxies[1], num_columns - 1) + 1,
                size=(),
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
                total=candidates.numel(),
                count=proxy_count,
                device=device,
                generator=generator,
            )
        ]
        is_proxy = torch.zeros(num_columns, dtype=torch.bool, device=device)
        is_proxy[proxies] = True
        remaining = (~is_proxy).nonzero().flatten()
        column_count = self._sample_count(
            total=remaining.numel(),
            low=self.columns[0],
            high=self.columns[1],
            device=device,
            generator=generator,
        )
        columns = remaining[
            self._sample_indices(
                total=remaining.numel(),
                count=column_count,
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
        noise_scale = LogUniform(0.25, 1.0).sample(generator=generator)
        score = score + noise_scale * torch.randn(
            num_rows, device=device, dtype=dataset.dtype, generator=generator
        )
        prevalence = self.prevalence.sample(generator=generator)
        threshold = score.quantile(1.0 - prevalence)
        return score > threshold, columns

    def _apply(
        self,
        dataset: Tensor,
        target: Tensor,
        cat_mask: Tensor,
        generator: torch.Generator | None,
    ) -> None:
        if dataset.size(1) < max(2, self.num_proxies[0] + 1):
            return
        factor, columns = self._latent_regimes(dataset, generator)
        num_rows = dataset.size(0)
        device = dataset.device
        block_count = int(
            torch.randint(
                low=1,
                high=max(1, columns.numel() // 4) + 1,
                size=(),
                device=device,
                generator=generator,
            ).item()
        )
        block = torch.randint(
            high=block_count,
            size=(columns.numel(),),
            device=device,
            generator=generator,
        )
        with CorrelatedContext(generator=generator):
            low = Correlated(
                self.rate_off, key="Missingness.low_rate"
            ).sample_batch(size=block_count)
            high = Correlated(
                self.rate_on, key="Missingness.high_rate"
            ).sample_batch(size=block_count)
        rate = torch.where(
            condition=factor.unsqueeze(0),
            input=high.unsqueeze(1),
            other=low.unsqueeze(1),
        )
        missing = (
            torch.rand(
                size=(block_count, num_rows),
                device=device,
                generator=generator,
            )
            < rate
        )
        dataset[:, columns] = dataset[:, columns].masked_fill(
            mask=missing[block].t(), value=torch.nan
        )
