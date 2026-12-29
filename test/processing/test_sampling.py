# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native stochastic processors may draw on the caller's generator device."""

import copy

import pytest
import torch

import sdm.processing as sp
from sdm import CategoricalTensor, TableTensor
from sdm.processing.execution import RecipeExecution


@pytest.fixture
def recipe():
    """Nondefault options expose accidental loss of processor settings."""
    return sp.Recipe(
        features=[
            sp.StypeDispatch(
                numerical=sp.FlipSign(probability=0.25),
                categorical=sp.ShuffleCategories(method="random"),
            ),
            sp.ToNumerical(),
            sp.ShuffleColumns(method="random"),
        ],
        target=sp.FlipSign(probability=0.75),
    )


@pytest.fixture
def table():
    return TableTensor(
        columns={"numerical": ("value",), "categorical": ("category",)},
        numerical=torch.arange(12, dtype=torch.float32).view(12, 1),
        categorical=CategoricalTensor(
            code=torch.arange(12).remainder(3).view(12, 1),
            categories=(torch.tensor([10, 20, 30]),),
        ),
    )


def _fit(execution, table, generator):
    return execution.fit_transform(
        x=table,
        y=torch.arange(12, dtype=torch.float32, device=table.device).view(
            12, 1
        ),
        related_tables=None,
        num_members=3,
        generator=generator,
    )


@pytest.mark.parametrize(
    ("table_device", "generator_device"),
    [("cpu", "cpu"), ("cpu", "cuda:0"), ("cuda:0", "cpu")],
)
def test_sampling_preserves_values_state_and_replay(
    recipe, table, table_device, generator_device
):
    """Only fitted random state needs to move between the two devices."""
    if (
        "cuda:0" in (table_device, generator_device)
        and not torch.cuda.is_available()
    ):
        pytest.skip("Requires CUDA")
    original = repr(recipe)
    native = RecipeExecution(copy.deepcopy(recipe))
    other = RecipeExecution(copy.deepcopy(recipe))
    # The reference fits data on the sampling device. Comparing the same RNG
    # device avoids assuming CPU and CUDA draw identical random sequences.
    reference_generator = torch.Generator(device=generator_device).manual_seed(
        37
    )
    generator = torch.Generator(device=generator_device).manual_seed(37)
    expected = _fit(native, table.to(generator_device), reference_generator)
    actual = _fit(other, table.to(table_device), generator)
    torch.testing.assert_close(
        reference_generator.get_state(), generator.get_state(), rtol=0, atol=0
    )
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(
            left.x.numerical.cpu(), right.x.numerical.cpu(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            left.y.numerical.cpu(), right.y.numerical.cpu(), rtol=0, atol=0
        )
        assert left.x.schema == right.x.schema
        assert right.x.device == torch.device(table_device)
        assert right.y.device == torch.device(table_device)
    for left, right in zip(
        native.transform(table[:2].to(generator_device), None),
        other.transform(table[:2].to(table_device), None),
        strict=True,
    ):
        torch.testing.assert_close(
            left.x.numerical.cpu(), right.x.numerical.cpu(), rtol=0, atol=0
        )
    assert repr(recipe) == original
