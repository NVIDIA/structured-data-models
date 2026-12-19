# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prototype: a shared numerical input, one fitted state per step and fit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, Protocol

import torch
from torch import Tensor

import sdm.processing as sp
from sdm import EnsembleTable, Stype, TableTensor
from sdm.processing import EnsembleProcessor
from sdm.processing.numerical._stats import _ndtri
from sdm.processing.numerical.power import _yeojohnson_transform
from sdm.processing.numerical.quantile import _batched_interp


class Step(Protocol):
    """Only fit sees context rows. The same transform serves both phases."""

    def fit(self, x: Tensor) -> Any: ...
    def transform(self, x: Tensor, state: Any) -> Tensor: ...


@dataclass(frozen=True)
class Sequential:
    steps: tuple[Step, ...]

    def fit_transform(self, x: Tensor) -> tuple[Tensor, tuple[Any, ...]]:
        states = []
        for step in self.steps:
            state = step.fit(x)
            x = step.transform(x, state)
            states.append(state)
        return x, tuple(states)

    def transform(self, x: Tensor, states: tuple[Any, ...]) -> Tensor:
        for step, state in zip(self.steps, states, strict=True):
            x = step.transform(x, state)
        return x


# Reuse SDM's fit algorithms, including power search and knot compression.
# Only their tensor results survive the fit, not the temporary processors.
class Standardize:
    def fit(self, x: Tensor) -> tuple[Tensor, Tensor]:
        scaler = sp.Standardize(eps=1e-6).fit(TableTensor.from_tensor(x))
        return scaler.mean, scaler.scale

    def transform(self, x: Tensor, state: tuple[Tensor, Tensor]) -> Tensor:
        mean, scale = state
        return (x - mean) / scale


@dataclass(frozen=True)
class Clip:
    bound: float

    def fit(self, x: Tensor) -> None:
        return None

    def transform(self, x: Tensor, state: None) -> Tensor:
        return x.clamp(-self.bound, self.bound)


class PowerTransform:
    def fit(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        power = sp.PowerTransform().fit(TableTensor.from_tensor(x))
        return power.lambdas, power.mean, power.scale

    def transform(
        self, x: Tensor, state: tuple[Tensor, Tensor, Tensor]
    ) -> Tensor:
        lambdas, mean, scale = state
        bound = torch.finfo(x.dtype).max
        y = _yeojohnson_transform(x, lambdas)
        return ((y - mean) / scale).clamp(-bound, bound)


class RobustScale(Standardize):
    def fit(self, x: Tensor) -> tuple[Tensor, Tensor]:
        scaler = sp.RobustScale().fit(TableTensor.from_tensor(x))
        return scaler.median, scaler.scale


class Saturate(Clip):
    def transform(self, x: Tensor, state: None) -> Tensor:
        limit = torch.finfo(x.dtype).max ** 0.5 / 2
        unit = (x / self.bound).clamp(-limit, limit)
        return (unit.square() + 1).rsqrt() * unit * self.bound


class RankGaussian:
    def fit(self, x: Tensor) -> tuple[Tensor, Tensor]:
        rank = sp.RankGaussian(max_knots=8192).fit(TableTensor.from_tensor(x))
        return rank._values, rank._probabilities

    def transform(self, x: Tensor, state: tuple[Tensor, Tensor]) -> Tensor:
        quantiles = _batched_interp(x.T.contiguous(), *state)
        return _ndtri(quantiles).T.masked_fill(x.isnan(), torch.nan)


class ClipSigma:
    def fit(self, x: Tensor) -> tuple[Tensor, Tensor]:
        clip = sp.ClipSigma(method="log").fit(TableTensor.from_tensor(x))
        return clip.lower_bound, clip.upper_bound

    def transform(self, x: Tensor, state: tuple[Tensor, Tensor]) -> Tensor:
        lower, upper = state
        extra = x.abs().log1p()
        return torch.minimum(upper + extra, torch.maximum(lower - extra, x))


class Routes(NamedTuple):
    active: tuple[int, ...]
    states: tuple[tuple[Any, ...], ...]
    members: Tensor


@dataclass(frozen=True)
class Choice:
    options: tuple[Sequential, ...]
    method: Literal["round_robin", "random"]

    def fit_transform(
        self, x: Tensor, members: int, generator: torch.Generator | None
    ) -> tuple[Tensor, Routes]:
        if self.method == "round_robin":
            ids = [i % len(self.options) for i in range(members)]
        else:
            ids = torch.randint(
                len(self.options),
                (members,),
                generator=generator,
                device=x.device if generator is None else generator.device,
            ).tolist()
        active = tuple(sorted(set(ids)))
        outputs, states = zip(
            *(self.options[i].fit_transform(x) for i in active), strict=True
        )
        indices = torch.tensor([active.index(i) for i in ids], device=x.device)
        return torch.stack(outputs)[indices], Routes(active, states, indices)

    def transform(self, x: Tensor, routes: Routes) -> Tensor:
        views = [
            self.options[i].transform(x, state)
            for i, state in zip(routes.active, routes.states, strict=True)
        ]
        return torch.stack(views)[routes.members]


class State(NamedTuple):
    keep: Tensor
    before: tuple[Any, ...]
    routes: Routes
    after: tuple[Any, ...]
    signs: Tensor
    order: Tensor


@dataclass(frozen=True)
class NumericalPipeline:
    before: Sequential
    choice: Choice
    after: Sequential

    def transform(self, x: Tensor, state: State) -> Tensor:
        """The entire compiled query boundary. No table or cache access."""
        x = self.prefix(x, state.keep, state.before)
        x = self.choice.transform(x, state.routes)
        return self.suffix(x, state.after, state.signs, state.order)

    def prefix(
        self, x: Tensor, keep: Tensor, before: tuple[Any, ...]
    ) -> Tensor:
        return self.before.transform(x.index_select(-1, keep).double(), before)

    def suffix(
        self, x: Tensor, after: tuple[Any, ...], signs: Tensor, order: Tensor
    ) -> Tensor:
        return self.pack(self.after.transform(x, after), signs, order)

    @staticmethod
    def pack(x: Tensor, signs: Tensor, order: Tensor) -> Tensor:
        # [members, rows, columns], one saved permutation per member.
        indices = order[:, None, :].expand(-1, x.size(1), -1)
        return (x * signs).gather(-1, indices).float()


Transform = Callable[[NumericalPipeline, Tensor, State], Tensor]


def compile_query(**kwargs: Any) -> Transform:
    """Wrap functions once. PyTorch traces only the path actually used."""
    kwargs.update(dynamic=True, fullgraph=False)
    together = torch.compile(NumericalPipeline.transform, **kwargs)
    prefix = torch.compile(NumericalPipeline.prefix, **kwargs)
    suffix = torch.compile(NumericalPipeline.suffix, **kwargs)

    def run(pipeline: NumericalPipeline, x: Tensor, state: State) -> Tensor:
        if pipeline.choice.method == "round_robin":
            return together(pipeline, x, state)

        # Even passing variable-length routes to a disabled helper inside
        # a graph can specialize its caller. Keep them out of both calls.
        x = prefix(pipeline, x, state.keep, state.before)
        x = pipeline.choice.transform(x, state.routes)
        return suffix(pipeline, x, state.after, state.signs, state.order)

    return run


class NumericalFeatures(EnsembleProcessor):
    """Bridge a shared 2-D numerical table to the tensor pipeline."""

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    def __init__(self, pipeline: NumericalPipeline) -> None:
        super().__init__()
        self.pipeline = pipeline

    @staticmethod
    def _shared(tables: EnsembleTable) -> TableTensor:
        table = tables[0]
        if (
            table.dim() != 2
            or table.size(-1) != table.numerical.size(-1)
            or tables._locations != ((0, 0),) * len(tables)
        ):
            raise ValueError("Expected one shared numerical table")
        return table

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        table = self._shared(ensemble_table)
        self.columns = table.numerical_columns
        drop = sp.DropConstantColumns().fit(table)
        keep = torch.tensor(
            drop._kept_indices[0], device=table.device, dtype=torch.long
        )
        selected = drop.transform(table)
        x = selected.numerical.double()
        if x.size(-1) == 0:
            raise ValueError(
                "The numerical prototype needs a nonconstant column"
            )
        x, before = self.pipeline.before.fit_transform(x)
        x, routes = self.pipeline.choice.fit_transform(
            x, members=len(ensemble_table), generator=generator
        )
        x, after = self.pipeline.after.fit_transform(x)

        # Keep the existing random draw order and column naming at fit time.
        shared = EnsembleTable.from_table(
            selected.replace_blocks(numerical=x[0]),
            num_members=len(ensemble_table),
        )
        flip = sp.FlipSign().fit_ensemble(shared, generator=generator)
        shuffle = sp.ShuffleColumns(method="latin").fit_ensemble(
            shared, generator=generator
        )
        signs = torch.stack(list(flip._signs))
        order = torch.stack(list(shuffle._permutations))[:, :500]
        self.output_columns = tuple(
            tuple(selected.numerical_columns[i] for i in permutation[:500])
            for permutation in shuffle._host_permutations
        )
        self.state = State(keep, before, routes, after, signs, order)
        return self._tables(self.pipeline.pack(x, signs, order))

    def _tables(self, values: Tensor) -> EnsembleTable:
        tables = [
            TableTensor.from_tensor(x, columns=names)
            for x, names in zip(values, self.output_columns, strict=True)
        ]
        return EnsembleTable.from_tables(tables, range(len(tables)))

    def _transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        return self.query(ensemble_table, NumericalPipeline.transform)

    def query(self, tables: EnsembleTable, run: Transform) -> EnsembleTable:
        table = self._shared(tables)
        if table.numerical_columns != self.columns or len(tables) != len(
            self.output_columns
        ):
            raise ValueError("Query columns and members must match this fit")
        values = run(self.pipeline, table.numerical, self.state)
        return self._tables(values)
