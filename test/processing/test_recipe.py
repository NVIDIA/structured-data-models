# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

import sdm.processing as sp
from sdm import TableTensor
from sdm.models.kumo.tabular.recipe import default_recipe as kumo_recipe


def _table(numerical: torch.Tensor | None = None) -> TableTensor:
    if numerical is None:
        numerical = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    return TableTensor.from_tensor(numerical)


def test_recipe_normalizes_empty_roles() -> None:
    recipe = sp.Recipe(features=[sp.Standardize()], target=None, output=[])

    assert isinstance(recipe.features, sp.Sequential)
    assert isinstance(recipe.output, sp.Sequential)
    assert len(recipe.features) == 1
    assert len(recipe.output) == 0


def test_recipe_initialization_compiles(compilation: None) -> None:
    def initialize(value: torch.Tensor) -> torch.Tensor:
        recipe = kumo_recipe()
        return value + recipe.features.requires_fit

    compiled = torch.compile(initialize, backend="eager", fullgraph=True)
    value = torch.ones(1)
    torch.testing.assert_close(compiled(value), value + 1)


def test_target_forward_then_inverse_round_trips() -> None:
    recipe = sp.Recipe(target=[sp.Standardize()])
    table = _table()

    assert isinstance(recipe.target, sp.Sequential)
    transformed = recipe.target.fit_transform(table)
    restored = recipe.target.inverse_transform(transformed)

    assert not torch.equal(transformed.numerical, table.numerical)
    assert torch.allclose(restored.numerical, table.numerical, atol=1e-6)


def test_recipe_roles_fit_transform_features_and_target() -> None:
    recipe = sp.Recipe(
        features=[sp.Standardize()],
        target=[sp.Standardize()],
    )
    features = _table()
    target = _table(torch.tensor([[10.0, 20.0], [30.0, 40.0]]))

    out_features = recipe.features.fit_transform(features)
    out_target = recipe.target.fit_transform(target)

    assert torch.allclose(
        out_features.numerical.mean(dim=0),
        torch.zeros(2),
        atol=1e-6,
    )
    assert torch.allclose(
        out_target.numerical.mean(dim=0),
        torch.zeros(2),
        atol=1e-6,
    )


def test_recipe_role_fit_accepts_table() -> None:
    recipe = sp.Recipe(features=[sp.Standardize()])
    features = _table()

    fitted = recipe.features.fit(features)
    transformed = recipe.features.transform(features)

    assert fitted is recipe.features
    assert torch.allclose(
        transformed.numerical.mean(dim=0),
        torch.zeros(2),
        atol=1e-6,
    )


def test_remove_from_features_drops_root_processor() -> None:
    table = _table()
    recipe = sp.Recipe(features=sp.Standardize()).remove_from_features(
        sp.Standardize
    )

    torch.testing.assert_close(
        recipe.features.fit_transform(table).numerical,
        table.numerical,
    )


class _SubStandardize(sp.Standardize):
    pass


def test_remove_from_features_matches_subclasses() -> None:
    table = _table()
    recipe = sp.Recipe(features=[_SubStandardize(), sp.Asinh()])

    recipe.remove_from_features(sp.Standardize)

    expected = sp.Recipe(features=[sp.Asinh()]).features
    torch.testing.assert_close(
        recipe.features.fit_transform(table).numerical,
        expected.fit_transform(table).numerical,
    )


def test_remove_from_features_reaches_nested_processors() -> None:
    table = _table()
    recipe = sp.Recipe(
        features=[sp.Sequential(sp.Standardize(), sp.Asinh()), sp.Asinh()]
    )

    assert recipe.remove_from_features(sp.Asinh) is recipe

    expected = sp.Recipe(features=[sp.Standardize()]).features
    torch.testing.assert_close(
        recipe.features.fit_transform(table).numerical,
        expected.fit_transform(table).numerical,
    )
