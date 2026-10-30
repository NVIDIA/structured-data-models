# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from itertools import accumulate

import torch

from sdm import CategoricalTensor, TableTensor, VarLenTensor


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
