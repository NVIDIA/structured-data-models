# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm import TableTensor
from sdm.prior import (
    HP,
    Correlated,
    CorrelatedContext,
    LogUniform,
    LogUniformInt,
    Uniform,
)
from sdm.prior.transform import PriorTransform
from sdm.prior.transform._scale import _standardize
from sdm.prior.transform._table import (
    block_order,
    category_values,
    feature_order,
    recode_columns,
)


class Coarsen(PriorTransform):
    """Reduce selected feature columns to a few ordered levels.

    Args:
        columns: Fixed or sampled fraction of eligible columns to coarsen
            per dataset. A value above one selects all columns. Defaults to
            ``Uniform(0.3, 1.3)``.
        num_levels: Sampled number of output levels per column. The columns
            of one dataset share a correlated distribution. Defaults to
            ``LogUniformInt(2, 8)``.
        step: Sampled regular-grid spacing per column. The columns of one
            dataset share a correlated distribution. Defaults to
            ``LogUniform(0.25, 2.0)``.
        grid_probability: Probability of using a regular grid.
        categorical: Whether categorical columns are eligible.
        standardize: Whether to standardize coarsened values.
        probability: Probability of applying coarsening to the task.
    """

    def __init__(
        self,
        *,
        columns: HP[float] | float | None = None,
        num_levels: HP[int] | None = None,
        step: HP[float] | None = None,
        grid_probability: float = 0.5,
        categorical: bool = False,
        standardize: bool = False,
        probability: float = 1.0,
    ) -> None:
        self.columns = HP.from_value(
            Uniform(0.3, 1.3) if columns is None else columns
        )
        self.num_levels = (
            LogUniformInt(2, 8) if num_levels is None else num_levels
        )
        self.step = LogUniform(0.25, 2.0) if step is None else step
        self.grid_probability = grid_probability
        self.categorical = categorical
        self.standardize = standardize
        self.probability = probability

    def _apply(self, x: Tensor, generator: torch.Generator | None) -> Tensor:
        num_rows, num_cols = x.shape
        device = x.device
        if (
            self.probability <= 0.0
            or torch.rand((), device=device, generator=generator)
            >= self.probability
        ):
            return x

        with CorrelatedContext(generator=generator):
            # Stretched past one so a share of fires coarsens every column.
            frac = self.columns.sample_batch(size=(), generator=generator)
            count = (frac.clamp(max=1.0) * num_cols).round().clamp(min=1)
            col_rank = torch.argsort(
                torch.rand(num_cols, device=device, generator=generator)
            )
            selected = col_rank < count
            bins = Correlated(
                self.num_levels, key="FeatureCoarsening.bins"
            ).sample_batch(size=num_cols)
            grid = (
                Correlated(
                    Uniform(0.0, 1.0), key="FeatureCoarsening.mode"
                ).sample_batch()
                < self.grid_probability
            )
            step = (
                Correlated(self.step, key="FeatureCoarsening.step")
                .sample_batch(size=num_cols)
                .to(x.dtype)
            )
        num_bins = int(bins.max())

        # Equal-frequency bins by rank, each replaced by its mean:
        noise = torch.randn(
            size=(num_cols, num_rows),
            dtype=torch.float64,
            device=device,
            generator=generator,
        )
        order = (x.mT.double() + 1e-6 * noise).argsort(dim=-1)
        rank = order.argsort(dim=-1).mT
        bin_index = rank * bins // num_rows
        flat = bin_index + num_bins * torch.arange(num_cols, device=device)
        flat = flat.flatten()
        values = x.flatten()
        sums = torch.zeros(
            num_bins * num_cols, dtype=x.dtype, device=device
        ).scatter_add_(dim=0, index=flat, src=values)
        counts = torch.zeros_like(sums).scatter_add_(
            dim=0, index=flat, src=torch.ones_like(values)
        )
        quantile = (sums / counts.clamp(min=1)).gather(0, flat).view_as(x)

        # Round to a step and censor to ``bins`` consecutive integers. Adding
        # zero turns ``-0.0`` into ``0.0``, so zero gives one category:
        low = -(bins // 2)
        grid_values = (x / step).round()
        grid_values = torch.maximum(grid_values, low)
        grid_values = torch.minimum(grid_values, low + bins - 1) + 0.0

        # Censoring can leave one value; that column keeps its quantiles.
        single = (grid_values == grid_values[:1]).all(dim=0)
        coarse = torch.where(grid & ~single, grid_values, quantile)
        if self.standardize:
            coarse = _standardize(coarse)
        apply = selected & x.isfinite().all(dim=0)
        return torch.where(apply, coarse, x)

    def __call__(
        self,
        x: TableTensor,
        y: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[TableTensor, TableTensor]:
        """Reduce selected feature columns to ordered levels.

        Args:
            x: Feature table of shape ``[R, C]``.
            y: Target table of shape ``[R, 1]``.
            generator: Generator on the tables' device.
        """
        values = x.numerical
        if self.categorical:
            values = torch.cat(
                (values, category_values(x.categorical, values.dtype)),
                dim=-1,
            )[..., feature_order(x)]
        if values.size(-1) == 0 or values.size(-2) < 2:
            return x, y
        output = self._apply(values, generator)
        if self.categorical:
            output = output[:, block_order(x)]
            values = values[:, block_order(x)]
        num_numerical = x.numerical.size(-1)
        if not self.categorical or x.categorical.size(-1) == 0:
            return x.replace_blocks(numerical=output), y
        changed = ((output != values) & values.isfinite()).any(dim=0)
        categorical = recode_columns(
            categorical=x.categorical,
            values=output[:, num_numerical:],
            columns=changed[num_numerical:].tolist(),
        )
        return x.replace_blocks(
            numerical=output[:, :num_numerical],
            categorical=categorical,
        ), y
