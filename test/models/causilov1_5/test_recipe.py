# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm import CategoricalTensor, EnsembleTable, TableTensor
from sdm.models.causilov1_5.recipe import default_recipe
from sdm.processing.execution import RecipeExecution
from sdm.testing import withCUDA


@pytest.mark.parametrize(
    "views",
    [
        (0,),
        (0, 1),
        (0, 1, 1, 0),
        (0, 1, 1, 0, 0, 0, 2, 2),
    ],
)
def test_default_recipe_assigns_feature_views(views: tuple[int, ...]) -> None:
    context = TableTensor.from_tensor(
        torch.tensor(
            [0.0, -1.0, 0.7, 2.0, 2.0, 4.0, -3.0, 0.7, 9.0],
            dtype=torch.float64,
        ).unsqueeze(-1)
    )
    query = TableTensor.from_tensor(torch.tensor([[3.0]], dtype=torch.float64))
    features = default_recipe().features.fit_ensemble(
        EnsembleTable.from_table(context, num_members=len(views))
    )
    output = features.transform_ensemble(
        EnsembleTable.from_table(query, num_members=len(views))
    )

    # Base, robust, and rank views of the query from the pinned reference.
    expected = torch.tensor([0.43566012, 1.07380807, 0.72981292])
    actual = torch.stack(
        [output[i].numerical.squeeze() for i in range(len(output))]
    )
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual.abs(), expected[list(views)])


@withCUDA
def test_default_recipe_preserves_missing_values(device: torch.device) -> None:
    context = TableTensor(
        numerical=torch.tensor(
            [[1.0], [2.0], [torch.nan], [4.0], [5.0]], device=device
        ),
        categorical=CategoricalTensor(
            code=torch.tensor([[0], [1], [-1], [0], [1]], device=device),
            categories=(torch.tensor([10, 20], device=device),),
        ),
    )
    query = TableTensor(
        numerical=torch.tensor([[torch.nan], [3.0], [4.0]], device=device),
        categorical=CategoricalTensor(
            code=torch.tensor([[-1], [1], [0]], device=device),
            categories=(torch.tensor([10, 99], device=device),),
        ),
    )
    features = default_recipe().features
    fitted = features.fit_transform_ensemble(
        EnsembleTable.from_table(context, num_members=8)
    )
    output = features.transform_ensemble(
        EnsembleTable.from_table(query, num_members=8)
    )

    for member_id in range(len(output)):
        member = output[member_id]
        context_missing = fitted[member_id]["num_0"].numerical[:, 0].isnan()
        query_missing = member["num_0"].numerical[:, 0].isnan()
        assert context_missing.tolist() == [False, False, True, False, False]
        assert query_missing.tolist() == [True, False, False]
        # Missing and unseen categories share a numerical encoding.
        category = member["cat_0"].numerical[:, 0]
        assert category.isfinite().all()
        torch.testing.assert_close(category[0], category[1])
        assert category[0] != category[2]


def test_default_recipe_can_flip_numbers_and_encoded_categories() -> None:
    rows = torch.arange(12).unsqueeze(-1)
    context = TableTensor(
        numerical=rows.float(),
        categorical=CategoricalTensor.from_tensor(rows // 4),
    )
    output = default_recipe().features.fit_transform_ensemble(
        EnsembleTable.from_table(context, num_members=8),
        generator=torch.Generator().manual_seed(42),
    )

    assert set(output[0].numerical_columns) == {"num_0", "cat_0"}
    deltas = torch.stack(
        [
            output[i].numerical[-1] - output[i].numerical[0]
            for i in range(len(output))
        ]
    )
    assert (deltas[0] > 0).all()
    assert (deltas[1:] < 0).any(dim=0).all()


def test_default_recipe_keeps_values_distinct_beside_outliers() -> None:
    numerical = torch.arange(100.0).unsqueeze(-1)
    numerical[0] = 1e12
    context = TableTensor.from_tensor(numerical)
    output = default_recipe().features.fit_transform_ensemble(
        EnsembleTable.from_table(context, num_members=8)
    )

    members = [output[i].numerical for i in range(len(output))]
    assert all(member.dtype == torch.float32 for member in members)
    assert max(member[1:].unique().numel() for member in members) == 99


@pytest.mark.parametrize(
    ("cardinality", "expected_columns"),
    [(50, {"category"}), (51, {"category", "category__count"})],
)
def test_default_recipe_adds_category_counts(
    cardinality: int, expected_columns: set[str]
) -> None:
    values = torch.cat(
        (torch.arange(cardinality), torch.zeros(12, dtype=torch.long))
    )
    context = TableTensor.from_tensor(
        values.unsqueeze(-1), columns=("category",)
    )
    query = TableTensor.from_tensor(
        torch.tensor([[0], [1], [cardinality]]), columns=("category",)
    )
    features = default_recipe().features.fit_ensemble(
        EnsembleTable.from_table(context, num_members=2)
    )
    output = features.transform_ensemble(
        EnsembleTable.from_table(query, num_members=2)
    )

    for member_id in range(len(output)):
        assert set(output[member_id].numerical_columns) == expected_columns


def test_default_recipe_fits_feature_views_on_context_only() -> None:
    columns = ("number", "constant")
    context = TableTensor.from_tensor(
        torch.tensor([[1.0, 5.0], [2.0, 5.0], [4.0, 5.0], [8.0, 5.0]]),
        columns=columns,
    )
    query = TableTensor.from_tensor(
        torch.tensor([[3.0, 6.0], [1e12, -1e12]]), columns=columns
    )
    execution = RecipeExecution(default_recipe())
    execution.fit_transform(
        x=context,
        y=torch.arange(4.0).unsqueeze(-1),
        related_tables=None,
        num_members=8,
    )

    alone = execution.transform(query[:1], related_tables=None)
    with_outlier = execution.transform(query, related_tables=None)

    for single, batch in zip(alone, with_outlier, strict=True):
        assert single.x.numerical_columns == ("number",)
        assert batch.x.numerical_columns == ("number",)
        torch.testing.assert_close(single.x.numerical, batch.x.numerical[:1])


def test_default_recipe_aligns_shifted_class_logits() -> None:
    execution = RecipeExecution(default_recipe())
    members = execution.fit_transform(
        x=torch.arange(3.0).unsqueeze(-1),
        y=torch.tensor([[20], [10], [30]]),
        related_tables=None,
        num_members=4,
        generator=torch.Generator().manual_seed(42),
    )
    orders = [
        tuple(member.y.categorical.categories[0].tolist())
        for member in members
    ]
    assert orders[0] == (10, 20, 30)
    assert len(set(orders)) > 1

    logits = [
        TableTensor.from_tensor(
            torch.tensor([order], dtype=torch.float32) / 10,
            columns=tuple(map(str, order)),
        )
        for order in orders
    ]
    output = execution.transform_output(logits)

    assert output.numerical_columns == ("10", "20", "30")
    torch.testing.assert_close(
        output.numerical, torch.tensor([[1.0, 2.0, 3.0]]).softmax(dim=-1)
    )


def test_default_recipe_restores_flipped_quantiles_before_averaging() -> None:
    execution = RecipeExecution(default_recipe())
    members = execution.fit_transform(
        x=torch.tensor([[0.0], [1.0]]),
        y=torch.tensor([[1.0], [3.0]]),
        related_tables=None,
        num_members=2,
    )
    standardized = torch.tensor([[-1.0], [1.0]])
    torch.testing.assert_close(members[0].y.numerical, standardized)
    torch.testing.assert_close(members[1].y.numerical, -standardized)

    predictions = (
        TableTensor.from_tensor(torch.tensor([[0.0, 3.0, 1.0]])),
        TableTensor.from_tensor(torch.tensor([[-4.0, -2.0, -1.0]])),
    )
    output = execution.transform_output(
        execution.inverse_transform_target(predictions)
    )

    torch.testing.assert_close(
        output.numerical, torch.tensor([[2.5, 3.5, 5.5]])
    )


@pytest.mark.parametrize(
    ("predictions", "expected"),
    [
        ((-100.0, 1.0, 3.0, 20.0), 2.0),
        ((-100.0, -80.0, 1.0, 2.0, 3.0, 4.0, 20.0, 30.0), 2.5),
    ],
)
def test_default_recipe_trims_regression_quantiles(
    predictions: tuple[float, ...], expected: float
) -> None:
    execution = RecipeExecution(default_recipe())
    execution.fit_transform(
        x=torch.tensor([[0.0], [1.0]]),
        y=torch.tensor([[1.0], [3.0]]),
        related_tables=None,
        num_members=len(predictions),
    )
    quantiles = [
        TableTensor.from_tensor(torch.tensor([[value, value + 1.0]]))
        for value in predictions
    ]

    output = execution.transform_output(quantiles)

    torch.testing.assert_close(
        output.numerical, torch.tensor([[expected, expected + 1.0]])
    )
