# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay the fitted feature tree on [member, row, column] tensors."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch
from torch import Tensor

import sdm.processing as sp
from sdm import EnsembleTable, TableTensor
from sdm.processing import EnsembleProcessor


class Branch(NamedTuple):
    option: int
    members: Tensor
    state: Any


class Routes(NamedTuple):
    branches: tuple[Branch, ...]
    restore: Tensor


# Only these exact built-ins have a shape-preserving tensor transform.
_FIELDS = {
    sp.Identity: (),
    sp.Cast: (),
    sp.Clip: (),
    sp.Standardize: ("mean", "scale"),
    sp.RobustScale: ("median", "scale"),
    sp.PowerTransform: ("lambdas", "mean", "scale"),
    sp.RankGaussian: ("_values", "_probabilities"),
    sp.ClipSigma: ("lower_bound", "upper_bound"),
}


def _statistics(adapter: sp.EnsembleProcessorAdapter, name: str) -> Tensor:
    locations = adapter._fitted_locations
    if not locations or len(set(locations)) == 1:
        return getattr(adapter.processor, name)
    # Storage order can differ from logical order after Choice or a shuffle.
    return torch.stack(
        [
            getattr(adapter._processors[group], name)[position]
            for group, position in locations
        ]
    )


def _state(
    step: EnsembleProcessor, device: torch.device, *, branch: bool = False
) -> Any:
    """Snapshot data, not operations. None declines the entire fast path."""
    if type(step) is sp.Sequential:
        children = []
        for child in step:
            saved = _state(child, device, branch=branch)
            if saved is None:
                return None
            children.append(saved)
        return tuple(children)
    if type(step) is sp.StypeDispatch:
        if step._active_routes != ("numerical",):
            return None
        return _state(step.processors["numerical"], device, branch=branch)
    if type(step) is sp.Choice:
        if step.method != "round_robin" or not step._option_ids:
            return None
        branches = []
        order = []
        for i in sorted(set(step._option_ids)):
            members = [
                j for j, option in enumerate(step._option_ids) if option == i
            ]
            child = _state(step.options[i], device, branch=True)
            if child is None:
                return None
            branches.append(
                Branch(i, torch.tensor(members, device=device), child)
            )
            order.extend(members)
        restore = sorted(range(len(order)), key=order.__getitem__)
        return Routes(tuple(branches), torch.tensor(restore, device=device))
    if type(step) is sp.EnsembleProcessorAdapter:
        # Joining branches would promote mixed dtypes before the next step.
        if branch and type(step.processor) is sp.Cast:
            return None
        fields = _FIELDS.get(type(step.processor))
        if fields is not None:
            return tuple(_statistics(step, name) for name in fields)
    if type(step) is sp.FlipSign:
        return torch.stack(list(step._signs))
    if type(step) is sp.ShuffleColumns:
        return torch.stack(list(step._permutations))
    if (
        not branch
        and type(step) is sp.SelectColumns
        and step.method == "first"
    ):
        return ()
    if not branch and type(step) is sp.DropConstantColumns:
        kept = step._kept_indices
        if kept and kept[0] and len(set(kept)) == 1:
            return torch.tensor(kept[0], device=device)
    return None


def _transform(step: EnsembleProcessor, x: Tensor, state: Any) -> Tensor:
    if isinstance(step, sp.Sequential):
        for child, saved in zip(step, state, strict=True):
            x = _transform(child, x, saved)
        return x
    if isinstance(step, sp.StypeDispatch):
        return _transform(step.processors["numerical"], x, state)
    if isinstance(step, sp.Choice):
        outputs = []
        for route in state.branches:
            values = x if x.size(0) == 1 else x.index_select(0, route.members)
            y = _transform(step.options[route.option], values, route.state)
            outputs.append(y.expand(route.members.numel(), -1, -1))
        return torch.cat(outputs).index_select(0, state.restore)
    if isinstance(step, sp.FlipSign):
        return x * state
    if isinstance(step, sp.ShuffleColumns):
        order = state[:, None, :].expand(-1, x.size(1), -1)
        return x.expand_as(order).gather(-1, order)
    if isinstance(step, sp.SelectColumns):
        return x[..., : step.max_columns]
    if isinstance(step, sp.DropConstantColumns):
        return x.index_select(-1, state)
    assert isinstance(step, sp.EnsembleProcessorAdapter)
    if isinstance(step.processor, sp.Identity):
        return x
    if isinstance(step.processor, sp.RankGaussian):
        state = tuple(t.expand(x.size(0), -1, -1) for t in state)
    return step.processor._transform_values(x, *state)


Transform = Callable[[EnsembleProcessor, Tensor, Any], Tensor]


def compile_query(**kwargs: Any) -> Transform:
    kwargs.update(dynamic=True, fullgraph=False)
    return torch.compile(_transform, **kwargs)


class PackedQuery(NamedTuple):
    columns: tuple[str, ...]
    members: int
    state: Any

    @classmethod
    def from_fit(
        cls,
        features: EnsembleProcessor,
        inputs: EnsembleTable,
        outputs: EnsembleTable,
    ) -> PackedQuery | None:
        if inputs._locations != ((0, 0),) * len(inputs):
            return None
        table = inputs[0]
        if (
            table.dim() != 2
            or not table.size(-1)
            or table.size(-1) != table.numerical.size(-1)
        ):
            return None
        if (
            len(
                {
                    (group.size(-1), group.numerical.dtype)
                    for group in outputs._iter_groups()
                }
            )
            != 1
        ):
            return None
        state = _state(features, table.device)
        if state is None:
            return None
        return cls(table.numerical_columns, len(inputs), state)

    def accepts(self, table: TableTensor) -> bool:
        return table.numerical_columns == self.columns and table.size(
            -1
        ) == len(self.columns)

    def transform(
        self,
        features: EnsembleProcessor,
        table: TableTensor,
        run: Transform | None,
    ) -> Tensor:
        x = table.numerical.unsqueeze(0)
        if run is not None and x.size(1) > 1:
            # Avoid tying row count to an initially equal feature width.
            torch._dynamo.mark_dynamic(x, 1)
        values = (run or _transform)(features, x, self.state)
        return values.expand(self.members, -1, -1)
