# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import TableTensor
from sdm.prior import Uniform
from sdm.prior.tabular.functions import RandomFunction
from sdm.prior.transform import (
    Coarsen,
    CorrelateColumns,
    MaskLatent,
    MaskNearEmpty,
    MaskRandom,
    MaskStructured,
    PriorTransform,
    RecodeHighCardinality,
    Relabel,
    ScaleFeatures,
    ScaleTarget,
    ShuffleClasses,
    ShuffleColumns,
    WarpTargetTails,
)
from sdm.prior.transform._table import category_values


class Postprocess(PriorTransform):
    """Compose the Kumo IID task transformations before the training split.

    Args:
        random_fn: Function pool for target relabeling.
        correlated_block_prob: Probability of correlated feature blocks.
        relabel_prob: Probability of replacing the target.
        coarsen_prob: Probability of coarsening feature values.
        high_cardinality_prob: Probability of high-cardinality recoding.
        y_heavy_tail_prob: Probability of target warping instead of clipping.
        structured_missingness_prob: Structured masking probability when
            near-empty masking does not run.
        mcar_missingness_prob: Probability of masking 1-8% of cells randomly.
        near_empty_missingness_prob: Probability of near-empty families.
        latent_driver_missingness_prob: Probability of latent-factor masking.
    """

    def __init__(
        self,
        random_fn: RandomFunction,
        *,
        correlated_block_prob: float = 0.3,
        relabel_prob: float = 0.1,
        coarsen_prob: float = 0.1,
        high_cardinality_prob: float = 0.05,
        y_heavy_tail_prob: float = 0.2,
        structured_missingness_prob: float = 0.2,
        mcar_missingness_prob: float = 0.01,
        near_empty_missingness_prob: float = 0.05,
        latent_driver_missingness_prob: float = 0.03,
    ) -> None:
        self.transforms = (
            CorrelateColumns(probability=correlated_block_prob),
            ScaleFeatures(),
            ShuffleColumns(),
            Relabel(random_fn, probability=relabel_prob),
            Coarsen(
                categorical=True, standardize=True, probability=coarsen_prob
            ),
            RecodeHighCardinality(
                categorical=True,
                standardize=True,
                probability=high_cardinality_prob,
            ),
        )
        self.y_heavy_tail_prob = y_heavy_tail_prob
        self.structured_missingness_prob = structured_missingness_prob
        self.mcar_missingness_prob = mcar_missingness_prob
        self.near_empty_missingness_prob = near_empty_missingness_prob
        self.latent_driver_missingness_prob = latent_driver_missingness_prob
        self.scale_target = ScaleTarget()
        self.shuffle_classes = ShuffleClasses()
        self.warp_target = WarpTargetTails()
        self.near_empty = MaskNearEmpty()
        self.structured = MaskStructured()
        self.random = MaskRandom(Uniform(0.01, 0.08))
        self.latent = MaskLatent()

    def __call__(
        self,
        x: TableTensor,
        y: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[TableTensor, TableTensor] | None:
        for transform in self.transforms:
            x, y = transform(x, y, generator=generator)
        if y.numerical.size(-1):
            target = (
                self.warp_target
                if _fires(self.y_heavy_tail_prob, x.device, generator)
                else self.scale_target
            )
            x, y = target(x, y, generator=generator)
        else:
            x, y = self.shuffle_classes(x, y, generator=generator)

        # Check actual cells, not unused category levels, before adding NaNs.
        if not all(
            table.numerical.isfinite().all()
            & category_values(table.categorical, table.numerical.dtype)
            .isfinite()
            .all()
            for table in (x, y)
        ):
            return None

        if _fires(self.near_empty_missingness_prob, x.device, generator):
            x, y = self.near_empty(x, y, generator=generator)
        elif _fires(self.structured_missingness_prob, x.device, generator):
            x, y = self.structured(x, y, generator=generator)
        if _fires(self.mcar_missingness_prob, x.device, generator):
            x, y = self.random(x, y, generator=generator)
        if _fires(self.latent_driver_missingness_prob, x.device, generator):
            x, y = self.latent(x, y, generator=generator)
        return x, y


def _fires(
    probability: float,
    device: torch.device,
    generator: torch.Generator | None,
) -> bool:
    return probability > 0 and bool(
        torch.rand((), device=device, generator=generator) < probability
    )
