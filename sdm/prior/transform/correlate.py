# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm import CategoricalTensor, TableTensor
from sdm.prior import HP, Choice, Uniform
from sdm.prior.transform import PriorTransform
from sdm.prior.transform._table import (
    block_order,
    categorical_mask,
    category_values,
    feature_order,
)


def _correlate_block(
    dataset: Tensor,
    cat_mask: Tensor,
    columns: Tensor,
    rho: Tensor,
    generator: torch.Generator | None,
) -> None:
    latent = torch.randn(
        size=(dataset.size(-2), 1),
        device=dataset.device,
        dtype=dataset.dtype,
        generator=generator,
    )
    categorical = cat_mask[columns]
    numerical_columns = columns[~categorical]
    if numerical_columns.numel() > 0:
        dataset[:, numerical_columns] = (1 - rho) * dataset[
            :, numerical_columns
        ] + rho * latent
    for column in columns[categorical].tolist():
        observed = ~dataset[:, column].isnan()
        dataset[observed, column] = _discretize_correlated_column(
            column=dataset[observed, column],
            latent=latent[observed, 0],
            rho=rho,
            generator=generator,
        )


def _discretize_correlated_column(
    column: Tensor,
    latent: Tensor,
    rho: Tensor,
    generator: torch.Generator | None,
) -> Tensor:
    r"""Blend a categorical column in latent space and restore its levels.

    Randomly rank nominal levels, mix with the shared latent, then map score
    quantiles back to the original levels and counts.
    """
    values, inverse, counts = torch.unique(
        column,
        sorted=True,
        return_inverse=True,
        return_counts=True,
    )
    num_categories = values.numel()
    if num_categories < 2:
        return column

    category_order = torch.randperm(
        num_categories,
        device=column.device,
        generator=generator,
    )
    category_rank = torch.empty_like(category_order)
    category_rank[category_order] = torch.arange(
        num_categories,
        device=column.device,
    )
    original_score = category_rank[inverse].to(column.dtype)
    original_score = original_score - original_score.mean()
    scale = original_score.std(correction=0).clamp(min=1e-6)
    original_score = original_score / scale

    independent_scale = (1 - rho.square()).clamp(min=0).sqrt()
    score = rho * latent + independent_scale * original_score
    row_order = torch.argsort(score, stable=True)
    ordered_values = torch.repeat_interleave(
        input=values[category_order],
        repeats=counts[category_order],
    )
    out = torch.empty_like(column)
    out[row_order] = ordered_values
    return out


class CorrelateColumns(PriorTransform):
    """Blend random feature blocks toward shared Gaussian factors.

    Categorical columns retain their values, counts, and missing cells.

    Args:
        num_blocks: Fixed or sampled number of latent blocks per dataset.
            Defaults to ``Choice(1, 2, 3, 4)``.
        rho: Fixed or sampled correlation strength per block. Defaults to
            ``Uniform(0.2, 0.7)``.
        probability: Probability of correlating the columns of a dataset.
    """

    def __init__(
        self,
        *,
        num_blocks: HP[int] | int | None = None,
        rho: HP[float] | float | None = None,
        probability: float = 1.0,
    ) -> None:
        self.num_blocks = HP.from_value(
            Choice(1, 2, 3, 4) if num_blocks is None else num_blocks
        )
        self.rho = HP.from_value(Uniform(0.2, 0.7) if rho is None else rho)
        self.probability = probability

    def __call__(
        self,
        x: TableTensor,
        y: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[TableTensor, TableTensor]:
        """Correlate feature columns in one task.

        Args:
            x: Feature table of shape ``[R, C]``.
            y: Target table of shape ``[R, 1]``.
            generator: Generator on the tables' device.
        """
        values = torch.cat(
            (x.numerical, category_values(x.categorical, x.numerical.dtype)),
            dim=-1,
        )[..., feature_order(x)]
        num_columns = values.size(-1)
        if num_columns < 2 or self.probability <= 0.0:
            return x, y
        if (
            torch.rand((), device=x.device, generator=generator)
            >= self.probability
        ):
            return x, y

        num_numerical = x.numerical.size(-1)
        cat_mask = categorical_mask(x)
        output = values.clone()
        k = int(
            torch.randint(
                low=2,
                high=num_columns + 1,
                size=(),
                device=x.device,
                generator=generator,
            )
        )
        columns = torch.randperm(
            num_columns,
            device=x.device,
            generator=generator,
        )[:k]
        num_blocks = self.num_blocks.sample(generator=generator)
        block_ids = torch.randint(
            high=num_blocks,
            size=(k,),
            device=x.device,
            generator=generator,
        )
        for block_id in range(num_blocks):
            block = columns[block_ids == block_id]
            if block.numel() >= 2:
                _correlate_block(
                    dataset=output,
                    cat_mask=cat_mask,
                    columns=block,
                    rho=(
                        output.new_empty(()).uniform_(
                            self.rho.low, self.rho.high, generator=generator
                        )
                        if isinstance(self.rho, Uniform)
                        else output.new_tensor(
                            self.rho.sample(generator=generator)
                        )
                    ),
                    generator=generator,
                )

        output = output[:, block_order(x)]
        values = values[:, block_order(x)]
        if not x.categorical.size(-1):
            return x.replace_blocks(numerical=output), y
        order = values[:, num_numerical:].argsort(dim=0, stable=True)
        sorted_values = values[:, num_numerical:].gather(0, order)
        indices = torch.searchsorted(
            sorted_sequence=sorted_values.mT.contiguous(),
            input=output[:, num_numerical:].mT.contiguous(),
        ).mT.clamp(max=x.size(-2) - 1)
        code = x.categorical.code.gather(0, order).gather(0, indices)
        code = code.masked_fill(output[:, num_numerical:].isnan(), -1)
        return x.replace_blocks(
            numerical=output[:, :num_numerical],
            categorical=CategoricalTensor(
                code=code, categories=x.categorical.categories
            ),
        ), y
