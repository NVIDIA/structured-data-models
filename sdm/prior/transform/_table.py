# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from itertools import accumulate

import torch

from sdm import CategoricalTensor, TableTensor, VarLenTensor


def _unique_values(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not values.dtype.is_floating_point:
        return values.unique(return_inverse=True)
    keys = torch.stack((values, values.signbit().to(values.dtype)), dim=-1)
    unique, inverse = keys.unique(dim=0, return_inverse=True)
    return unique[:, 0], inverse


def category_values(
    categorical: CategoricalTensor, dtype: torch.dtype
) -> torch.Tensor:
    """Return numerical category values, or codes for string categories."""
    code = categorical.code
    categories = tuple(
        torch.arange(len(category), device=code.device)
        if isinstance(category, VarLenTensor)
        else category
        for category in categorical.categories
    )
    if not categories:
        return code.to(dtype)

    nan = torch.full((1,), torch.nan, dtype=dtype, device=code.device)
    values = torch.cat(
        [
            value
            for category in categories
            for value in (
                nan,
                category.to(device=code.device, dtype=dtype),
            )
        ]
    )
    sizes = (len(category) + 1 for category in categories)
    start = torch.tensor(
        [*accumulate(sizes, initial=1)][:-1], device=code.device
    )
    index = code.clamp_min(-1) + start
    return values[index].masked_fill(code < 0, torch.nan)


def mask_cells(table: TableTensor, missing: torch.Tensor) -> TableTensor:
    """Mask numerical and categorical cells in a table."""
    num_numerical = table.numerical.size(-1)
    categorical = CategoricalTensor(
        code=table.categorical.code.masked_fill(
            mask=missing[..., num_numerical:], value=-1
        ),
        categories=table.categorical.categories,
    )
    return table.replace_blocks(
        numerical=table.numerical.masked_fill(
            mask=missing[..., :num_numerical], value=torch.nan
        ),
        categorical=categorical,
    )


def recode_columns(
    categorical: CategoricalTensor,
    values: torch.Tensor,
    columns: Sequence[bool],
) -> CategoricalTensor:
    """Recode selected categorical columns from new cell values."""
    categories, codes = zip(
        *(_unique_values(column) for column in values.unbind(dim=-1)),
        strict=True,
    )
    recoded = CategoricalTensor(
        code=torch.stack(codes, dim=-1), categories=categories
    )
    selected = torch.tensor(columns, device=categorical.device)
    return CategoricalTensor(
        code=torch.where(selected, recoded.code, categorical.code).to(
            categorical.code.dtype
        ),
        categories=tuple(
            new if keep else old
            for new, old, keep in zip(
                recoded.categories,
                categorical.categories,
                columns,
                strict=True,
            )
        ),
    )
