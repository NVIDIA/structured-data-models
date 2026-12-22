# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import Any

import pytest
import torch
from torch import Tensor

import sdm.processing as sp
from sdm import CategoricalTensor, EnsembleTable, TableTensor
from sdm.models.kumo.tabular.recipe import default_recipe
from sdm.processing._packed import compile_query
from sdm.processing.base import _TensorProcessor
from sdm.processing.execution import RecipeExecution


def _fit(recipe: sp.Recipe, x: Tensor, *, pack: bool) -> RecipeExecution:
    execution = RecipeExecution(deepcopy(recipe), pack_queries=pack)
    execution.fit_transform(
        x,
        None,
        None,
        num_members=5,
        generator=torch.Generator().manual_seed(123),
    )
    return execution


@pytest.mark.parametrize(
    "recipe",
    [
        sp.Recipe(features=[sp.Standardize(), sp.Clip(-1, 1)]),
        sp.Recipe(
            features=[
                sp.Choice(
                    sp.Identity(),
                    [sp.RobustScale(), sp.Clip(-2, 2)],
                    method="round_robin",
                ),
                sp.Standardize(),
                sp.ShuffleColumns(),
                sp.Choice(
                    sp.Choice(
                        sp.PowerTransform(),
                        sp.Identity(),
                        method="round_robin",
                    ),
                    sp.Standardize(),
                    method="round_robin",
                ),
                sp.RankGaussian(),
            ]
        ),
        default_recipe(),
    ],
)
def test_packed_refit(recipe: sp.Recipe) -> None:
    captures = 0
    executions = 0

    def backend(graph: torch.fx.GraphModule, inputs: list[Any]) -> Any:
        nonlocal captures
        captures += 1

        def run(*args: Any) -> Any:
            nonlocal executions
            executions += 1
            return graph(*args)

        return run

    compiled = compile_query(backend=backend)
    with torch.inference_mode():
        for i, rows in enumerate((23, 25, 23)):
            names = [f"fit{i}_{j}" for j in range(8)]
            values = torch.randn(rows, 8) + i
            values[:, : i + 1] = 0
            x = TableTensor.from_tensor(values, columns=names)
            reference = _fit(recipe, x, pack=False)
            packed = _fit(recipe, x, pack=True)
            for size in (7, 11):
                q = TableTensor.from_tensor(
                    torch.randn(size, 8), columns=names
                )
                expected = torch.stack(
                    [m.x.numerical for m in reference.transform(q, None)]
                )
                for transform in (None, compiled):
                    actual = packed.query(q, None, transform)
                    assert isinstance(actual, Tensor)
                    torch.testing.assert_close(
                        actual, expected, equal_nan=True
                    )
        assert captures == 1
        assert executions == 6


def test_packed_fallback() -> None:
    class Offset(sp.Standardize):
        def _transform(self, table: TableTensor) -> TableTensor:
            result = super()._transform(table)
            return result.replace_blocks(numerical=result.numerical + 1)

    x = torch.randn(12, 3)
    mixed = TableTensor(
        numerical=x,
        categorical=CategoricalTensor(
            code=(torch.arange(12) % 2)[:, None],
            categories=(torch.arange(2),),
        ),
    )
    for recipe, table in [
        (sp.Recipe(features=sp.Choice(sp.Standardize(), sp.Identity())), x),
        (sp.Recipe(features=Offset()), x),
        (sp.Recipe(features=sp.Callable(lambda t: t)), x),
        (
            sp.Recipe(features=sp.StypeDispatch(numerical=sp.Standardize())),
            mixed,
        ),
    ]:
        ref = _fit(recipe, table, pack=False).transform(table, None)
        actual = _fit(recipe, table, pack=True).query(table, None, None)
        assert isinstance(actual, tuple)
        assert len(actual) == 5
        for a, b in zip(actual, ref, strict=True):
            torch.testing.assert_close(a.x.numerical, b.x.numerical)
            torch.testing.assert_close(
                a.x.categorical.code, b.x.categorical.code
            )


def test_processor_supplies_its_own_tensor_math() -> None:
    class Center(_TensorProcessor):
        requires_fit = True
        mean: Tensor

        def _fit(
            self,
            table: TableTensor,
            *,
            generator: torch.Generator | None = None,
        ) -> None:
            self._set_buffer("mean", table.numerical.mean(-2, keepdim=True))

        def _tensor_state(self) -> tuple[Tensor]:
            return (self.mean,)

        def _transform_values(self, x: Tensor, state: tuple[Tensor]) -> Tensor:
            return x - state[0]

    x = torch.tensor([[1.0, 4.0], [7.0, 8.0]])
    query = torch.tensor([[9.0, 6.0], [0.0, 2.0]])
    execution = _fit(sp.Recipe(features=[Center()]), x, pack=True)
    expected = (query - x.mean(0)).expand(5, -1, -1)
    for run in (None, compile_query(backend="eager")):
        result = execution.query(query, None, run)
        assert isinstance(result, Tensor)
        torch.testing.assert_close(result, expected)
    for member in execution.transform(query, None):
        torch.testing.assert_close(member.x.numerical, expected[0])


def test_packed_boundary() -> None:
    x = TableTensor.from_tensor(torch.randn(12, 3), columns=["a", "b", "c"])
    fitted = _fit(sp.Recipe(features=[sp.Standardize()]), x, pack=True)
    single = fitted.query(x[:1], None, None)
    assert isinstance(single, Tensor)
    assert single.shape == (5, 1, 3)
    selected = _fit(sp.Recipe(features=sp.SelectColumns(1)), x, pack=True)
    narrower = selected.query(x.select_columns(["a"]), None, None)
    assert isinstance(narrower, tuple)
    for member in narrower:
        torch.testing.assert_close(member.x.numerical, x.numerical[:, :1])
    distinct = EnsembleTable.from_tables([x[:1], x[:2]], [0, 1, 0, 1, 0])
    queries = fitted.query(distinct, None, None)
    assert isinstance(queries, tuple)
    assert [q.x.size(0) for q in queries] == [1, 2, 1, 2, 1]


@pytest.mark.parametrize(
    "recipe",
    [
        sp.Recipe(
            features=[
                sp.Choice(
                    sp.Identity(),
                    sp.DropConstantColumns(),
                    method="round_robin",
                ),
                sp.ShuffleColumns(),
                sp.SelectColumns(1),
            ]
        ),
        sp.Recipe(
            features=[
                sp.Choice(
                    sp.Cast(torch.float16),
                    sp.Cast(torch.float64),
                    method="round_robin",
                ),
                sp.Clip(-3, 3, method="saturate"),
                sp.Cast(torch.float32),
            ]
        ),
    ],
)
def test_heterogeneous_intermediates(recipe: sp.Recipe) -> None:
    x = torch.tensor([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
    expected = _fit(recipe, x, pack=False).transform(x, None)
    actual = _fit(recipe, x, pack=True).query(x, None, None)
    assert isinstance(actual, tuple)
    for member, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(member.x.numerical, ref.x.numerical)
