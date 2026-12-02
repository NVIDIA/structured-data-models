# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import pytest
import torch
from torch._dynamo.testing import CompileCounter

import sdm.processing as sp
from sdm import (
    CategoricalTensor,
    EnsembleTable,
    StringTensor,
    Stype,
    TableTensor,
)
from sdm.models.base.compile import compile_features
from sdm.models.kumo.tabular.recipe import default_recipe
from sdm.processing.execution import RecipeExecution


def _table(rows: int, numerical: int, prefix: str = "") -> TableTensor:
    return TableTensor(
        columns={
            Stype.numerical: tuple(f"{prefix}n{i}" for i in range(numerical)),
            Stype.categorical: (f"{prefix}c0", f"{prefix}c1"),
            Stype.text: (f"{prefix}t0",),
        },
        numerical=torch.randn(rows, numerical),
        categorical=CategoricalTensor.from_tensor(torch.randint(3, (rows, 2))),
        text=StringTensor.from_list([[f"row {i}"] for i in range(rows)]),
    )


def _check_transform(
    recipe: sp.Recipe,
    features: Callable[..., EnsembleTable],
    x: TableTensor,
    rows: int,
) -> None:
    # Fits `recipe` on the first `rows` rows of `x`, and transforms the other
    # rows with `features` and without.
    execution = RecipeExecution(recipe)
    execution.fit_transform(
        x[:rows], torch.randn(rows, 1), None, num_members=4
    )
    with torch.inference_mode():  # As in predict.
        actual = execution.transform(x[rows:], None, features=features)
        expected = execution.transform(x[rows:], None)
    for actual_member, expected_member in zip(actual, expected, strict=True):
        assert actual_member.x.columns == expected_member.x.columns
        torch.testing.assert_close(
            actual_member.x.numerical, expected_member.x.numerical
        )
        assert actual_member.x.text.equal(expected_member.x.text)


@pytest.mark.usefixtures("compilation")
def test_compile_features() -> None:
    counter = CompileCounter()
    features = compile_features(backend=counter, fullgraph=True)
    # Fits on tables with other names of columns, another number of rows and
    # another number of numerical columns share three graphs: one of the
    # numerical route and one of the categorical route, as each has at least
    # two columns, and one of the processors after the routes. The text
    # column has no route and passes through.
    tables = (
        (_table(48, 3), 40),
        (_table(48, 3, prefix="other_"), 40),
        (_table(36, 3), 30),
        (_table(48, 5), 40),
    )
    for x, rows in tables:
        _check_transform(default_recipe(), features, x, rows)
        assert counter.frame_count == 3


@pytest.mark.usefixtures("compilation")
def test_compile_features_fallback() -> None:
    counter = CompileCounter()
    features = compile_features(backend=counter, fullgraph=True)
    # Without a stype dispatch, the processors transform the query
    # themselves.
    recipe = sp.Recipe(features=[sp.Standardize()])
    _check_transform(recipe, features, _table(48, 3), 40)
    assert counter.frame_count == 0
