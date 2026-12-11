# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from sdm import EnsembleTable, RelatedTables, TableTensor, TaskLike
from sdm.cache import Cache, _mark_dynamic

_ALL_DYNAMIC_DIMS: frozenset[str] = frozenset(
    {"estimators", "rows", "columns"}
)

_CompiledModels = Callable[
    [frozenset[str], frozenset[str]],
    Mapping[TaskLike, Callable[..., Tensor]],
]

_SUPPORTS_ISOLATE_RECOMPILES = (
    "isolate_recompiles" in inspect.signature(torch.compile).parameters
)


@dataclass(frozen=True)
class _DynamicPolicy:
    """Resolved dynamic dimensions for a compiled model call."""

    context: frozenset[str]
    query: frozenset[str]
    pad_single_row: bool
    schema: bool = False


_DEFAULT_POLICY = _DynamicPolicy(
    context=_ALL_DYNAMIC_DIMS,
    query=_ALL_DYNAMIC_DIMS,
    pad_single_row=True,
    schema=True,
)
_TORCH_DYNAMIC_POLICY = _DynamicPolicy(
    context=frozenset(),
    query=frozenset(),
    pad_single_row=True,
    schema=False,
)
_STATIC_POLICY = _DynamicPolicy(
    context=frozenset(),
    query=frozenset(),
    pad_single_row=False,
    schema=False,
)


def _tensor_marked_offsets(tensor: Tensor) -> set[int]:
    rank = tensor.dim()
    offsets: set[int] = set()
    for attr in ("_dynamo_dynamic_indices", "_dynamo_weak_dynamic_indices"):
        for index in getattr(tensor, attr, ()):
            offset = index if index < 0 else index - rank
            if -rank <= offset < 0:
                offsets.add(offset)
    return offsets


def _collect_table_dims(
    value: Tensor | TableTensor | EnsembleTable,
    dims: set[str],
    *,
    include_columns: bool = True,
) -> None:
    if isinstance(value, EnsembleTable):
        for group in value._iter_groups():
            _collect_table_dims(group, dims, include_columns=include_columns)
        return

    tensors: list[Tensor] = [value]
    if isinstance(value, TableTensor):
        tensors.extend(
            (
                value.numerical,
                value.categorical,
                value.categorical.code,
                value.datetime,
                value.text,
                value.id,
            )
        )
        for column in value.id._columns:
            for offset in _tensor_marked_offsets(column):
                if offset == -1:
                    dims.add("rows")
                elif offset <= -2:
                    dims.add("estimators")

    for tensor in tensors:
        for offset in _tensor_marked_offsets(tensor):
            if offset == -1:
                if include_columns:
                    dims.add("columns")
            elif offset == -2:
                dims.add("rows")
            elif offset <= -3:
                dims.add("estimators")


def _marked_dims(
    x: Tensor | TableTensor | EnsembleTable,
    y: Tensor | TableTensor | EnsembleTable | None = None,
    related_tables: RelatedTables | None = None,
) -> frozenset[str]:
    """Collect data dimensions marked dynamic on user inputs."""
    dims: set[str] = set()
    _collect_table_dims(x, dims)
    if y is not None:
        _collect_table_dims(y, dims, include_columns=False)
    if related_tables is not None:
        for table in related_tables.tables.values():
            _collect_table_dims(table, dims)
    return frozenset(dims)


def _resolve_dynamic_policy(
    fit_dims: frozenset[str],
    query_dims: frozenset[str],
) -> _DynamicPolicy:
    """Resolve dynamic context and query dimensions from marked inputs."""
    marked = fit_dims | query_dims
    if not marked:
        return _STATIC_POLICY
    shared = marked & {"estimators", "columns"}
    return _DynamicPolicy(
        context=frozenset(shared | (fit_dims & {"rows"})),
        query=frozenset(shared | (query_dims & {"rows"})),
        pad_single_row="rows" in query_dims,
        schema=False,
    )


def _bind_dynamic_policy(
    dynamic: bool | None,
    bind: Callable[[_DynamicPolicy], Mapping[TaskLike, Callable[..., Tensor]]],
) -> _CompiledModels:
    """Bind ``bind`` once for uniform policies or per mark pair."""
    if dynamic is None:
        models = bind(_DEFAULT_POLICY)
        return lambda _fit_dims, _query_dims: models
    if dynamic:
        models = bind(_TORCH_DYNAMIC_POLICY)
        return lambda _fit_dims, _query_dims: models
    cached = functools.cache(bind)
    return lambda fit_dims, query_dims: cached(
        _resolve_dynamic_policy(fit_dims, query_dims)
    )


def compile_model(
    model: Callable[..., Tensor],
    **kwargs: Any,
) -> Callable[..., Tensor]:
    r"""Compile the model of one task using :func:`torch.compile`.

    The compiled code specializes on the Python values among its inputs and
    on sizes of zero and one.

    Args:
        model: The model.
        kwargs: Keyword arguments passed to :func:`torch.compile`.
            ``dynamic`` defaults to ``False`` unless specified.
            ``isolate_recompiles`` defaults to ``True``, so that the models
            of the tasks do not share one limit on the number of
            compilations.
    """
    # TODO: Revisit SDM's default `isolate_recompiles=True` and Inductor
    # `allow_buffer_reuse=False` overrides as upstream `torch.compile`
    # defaults evolve.
    defaults: dict[str, Any] = {"dynamic": False}
    if _SUPPORTS_ISOLATE_RECOMPILES:
        defaults["isolate_recompiles"] = True
    kwargs = defaults | kwargs
    backend = kwargs.get("backend")
    if backend is None:
        backend = getattr(
            torch.compiler, "get_default_backend", lambda: "inductor"
        )()
        kwargs["backend"] = backend
    # A copy, as `torch.compile` removes entries of the options, which the
    # models of all tasks share.
    if backend == "inductor" and kwargs.get("mode") is None:
        kwargs["options"] = {"allow_buffer_reuse": False} | dict(
            kwargs.get("options") or {}
        )
    elif kwargs.get("options") is not None:
        kwargs["options"] = dict(kwargs["options"])
    return torch.compile(model, **kwargs)


def _call_compiled_model(
    model: Callable[..., Tensor],
    compiled_model: Callable[..., Tensor],
    x: Tensor,  # [..., R, C]
    y: Tensor,  # [..., R_context]
    cache: Cache | None = None,
    *,
    policy: _DynamicPolicy = _DEFAULT_POLICY,
    **kwargs: Any,
) -> Tensor:  # [..., R, *]
    r"""Call the model of one task compiled by :func:`compile_model`.

    Marks the sizes specified by ``policy`` as dynamic on query inputs and
    on ``cache`` entries so that the compiled model can reuse graphs across
    queries and refits.

    Args:
        model: The model, which runs a query without rows.
        compiled_model: The compiled model.
        x: The rows.
        y: The targets of the context rows.
        cache: The cache of the fitted context.
        policy: The resolved dynamic-dimension policy for this call.
        kwargs: Further keyword arguments of the model. Tensors among them
            hold one value per column, ``[..., C]``; the compiled model
            specializes on the other values.
    """
    # Compiled code assumes sizes of zero and one: a query without rows runs
    # uncompiled, and a single dynamic query row runs as two copies of it, as
    # each query row attends to the context only.
    rows = x.size(-2)
    if rows == 0:
        return model(x=x, y=y, cache=cache, **kwargs)
    if (
        rows == 1
        and policy.pad_single_row
        and cache is not None
        and cache.is_replaying
    ):
        x = torch.cat([x, x], dim=-2)

    batch = x.size()[:-2]
    # Compiled code guards strides, views, and dispatch keys: ECOC expands the
    # query with zero strides, slices may carry a base view, and fitted
    # per-column tensors are not inference tensors.
    x = x.contiguous().detach()
    y = y.detach()
    columns = {
        key: value.expand(*batch, -1).clone()
        for key, value in kwargs.items()
        if isinstance(value, Tensor)
    }
    if len(batch) > 1:
        # ECOC adds a dimension of subtasks before the estimators. Merge them,
        # so that the model compiled for `[E, R, D]` serves it as well.
        def flatten(tensor: Tensor) -> Tensor:
            if tensor.size()[: len(batch)] == batch:
                tensor = tensor.flatten(0, len(batch) - 1)
            return tensor.detach()

        x, y = flatten(x), flatten(y)
        columns = {key: flatten(value) for key, value in columns.items()}
        if cache is not None:
            cache = cache._apply_tensor(flatten)
    # `[E, R, C]`
    _mark_dynamic(
        tensor=x,
        dims={"estimators": -3, "rows": -2, "columns": -1},
        dynamic_dims=policy.query,
    )
    # `[E, 0]` on replay, `[E, R_context]` on recording:
    _mark_dynamic(
        tensor=y,
        dims={"estimators": -2, "rows": -1},
        dynamic_dims=policy.context,
    )
    # `[E, C]`
    for value in columns.values():
        _mark_dynamic(
            tensor=value,
            dims={"estimators": -2, "columns": -1},
            dynamic_dims=policy.query,
        )
    if cache is not None:
        cache = cache._mark_dynamic(policy.context)
    out = compiled_model(x=x, y=y, cache=cache, **(kwargs | columns))
    return out.reshape(*batch, *out.size()[-2:])[..., :rows, :]
