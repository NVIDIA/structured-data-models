# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

import sdm.processing as sp
from sdm import CategoricalTensor, StringTensor, TableTensor
from sdm.testing import withCUDA


def _table(
    values: list[list[int]] | list[list[list[int]]],
    *,
    categories: tuple[tuple[str, ...], ...] = (
        ("a", "b", "c"),
        ("x", "y"),
    ),
    device: torch.device | None = None,
) -> TableTensor:
    return TableTensor(
        categorical=CategoricalTensor(
            code=torch.tensor(values, dtype=torch.int32, device=device),
            categories=tuple(
                StringTensor.from_list(category, device=device)
                for category in categories
            ),
        ),
    )


@withCUDA
def test_impute_mode_uses_most_frequent_category(
    device: torch.device,
) -> None:
    context = _table(
        [
            [[0, 1], [0, -1], [1, 1], [-1, 0]],
            [[2, 0], [2, 0], [1, 1], [-1, 1]],
        ],
        device=device,
    )
    query = _table(
        [
            [[-1, -1], [2, 0]],
            [[-1, -1], [0, 1]],
        ],
        device=device,
    )
    processor = sp.ImputeMode().fit(context)

    output = processor.transform(query)

    assert torch.equal(
        processor._fill_values,
        torch.tensor([[[0, 1]], [[2, 0]]], device=device),
    )
    assert torch.equal(
        output.categorical.code,
        torch.tensor(
            [[[0, 1], [2, 0]], [[2, 0], [0, 1]]],
            dtype=torch.int32,
            device=device,
        ),
    )
    assert output.categorical_columns == ("cat_0", "cat_1")
    for actual, expected in zip(
        output.categorical.categories,
        query.categorical.categories,
    ):
        assert torch.equal(actual, expected)


@withCUDA
def test_impute_mode_tie_uses_lowest_code(
    device: torch.device,
) -> None:
    table = _table([[1, 0], [0, 1], [-1, -1]], device=device)

    output = sp.ImputeMode().fit_transform(table)

    assert torch.equal(
        output.categorical.code,
        torch.tensor(
            [[1, 0], [0, 1], [0, 0]],
            dtype=torch.int32,
            device=device,
        ),
    )


def test_impute_mode_composes_before_to_numerical() -> None:
    table = _table([[0, 0], [0, -1], [1, 1], [-1, 1]])
    processor = sp.StypeDispatch(
        categorical=[sp.ImputeMode(), sp.ToNumerical()],
    )

    output = processor.fit_transform(table)

    assert output.numerical_columns == ("cat_0", "cat_1")
    assert output.categorical_columns == ()
    assert torch.equal(
        output.numerical,
        torch.tensor(
            [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 1.0]],
        ),
    )
