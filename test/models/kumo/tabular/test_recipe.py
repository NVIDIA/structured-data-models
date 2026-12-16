# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import CategoricalTensor, EnsembleTable, TableTensor
from sdm.models.kumo.tabular.recipe import default_recipe
from sdm.testing import withCUDA


@withCUDA
def test_default_recipe_preserves_missing_values(device: torch.device) -> None:
    features = TableTensor(
        numerical=torch.tensor(
            [
                [1.0, 1.0, float("inf")],
                [2.0, float("nan"), 5.0],
                [3.0, 3.0, 7.0],
                [4.0, 4.0, 9.0],
                [5.0, 5.0, 11.0],
            ],
            device=device,
        ),
        categorical=CategoricalTensor(
            code=torch.tensor([[0], [-1], [1], [0], [1]], device=device),
            categories=(torch.arange(2, device=device),),
        ),
    )
    recipe = default_recipe()

    output = recipe.features.fit_transform_ensemble(
        EnsembleTable.from_table(features, num_members=2)
    )
    missing_by_column = {
        "num_0": [False, False, False, False, False],
        "num_1": [False, True, False, False, False],
        "num_2": [False, False, False, False, False],
        "cat_0": [False, False, False, False, False],
    }

    for member_id in range(len(output)):
        member = output[member_id]
        expected_missing = torch.tensor(
            [missing_by_column[column] for column in member.numerical_columns],
            device=device,
        ).T
        assert torch.equal(member.numerical.isnan(), expected_missing)
        assert not member.numerical.isinf().any()


def test_default_recipe_keeps_values_distinct_beside_outliers() -> None:
    numerical = torch.arange(100.0).unsqueeze(-1)
    numerical[0] = 1e12

    output = default_recipe().features.fit_transform_ensemble(
        EnsembleTable.from_table(
            TableTensor.from_tensor(numerical),
            num_members=8,
        )
    )

    members = [output[member_id] for member_id in range(len(output))]
    assert all(member.numerical.dtype == torch.float32 for member in members)
    num_unique = [member.numerical[1:].unique().numel() for member in members]
    assert max(num_unique) == 99
