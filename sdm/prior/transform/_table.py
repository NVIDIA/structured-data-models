# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import CategoricalTensor, TableTensor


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
