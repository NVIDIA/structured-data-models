# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The compiled model of :meth:`~sdm.models.ICLModel.predict`."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from sdm.cache import Cache, _mark_dynamic


@dataclass(frozen=True, kw_only=True)
class CompilationConfig:
    r"""The settings to compile an :class:`~sdm.models.ICLModel` with.

    Experimental: only :meth:`~sdm.models.ICLModel.predict` runs compiled for
    now, and only the model: it sees tensors only, not the names of the
    columns or of the classes, so later fits on other tables reuse it. Fits,
    training and predictions with gradients run uncompiled, and so do copies
    and loaded models, as compiling is a runtime choice.

    .. code-block:: python

        from sdm.models import CompilationConfig, KumoTabular

        model = KumoTabular(compilation_config=CompilationConfig())

        model = KumoTabular(
            compilation_config=CompilationConfig(
                dynamic_dims=("rows",),
                torch_compile_kwargs={"mode": "max-autotune-no-cudagraphs"},
            )
        )

    Args:
        torch_compile_kwargs: Keyword arguments passed to
            :func:`torch.compile`. ``dynamic`` defaults to ``False``, so that
            only the sizes of ``dynamic_dims`` may change without compiling
            again. ``isolate_recompiles`` defaults to ``True``, so that the
            models of the tasks do not share one limit on the number of
            compilations.
        dynamic_dims: The names of the dimensions whose sizes may change
            without compiling again, among those the model supports, see
            :attr:`~sdm.models.ICLModel.supported_dynamic_dims`, *e.g.*,
            ``"rows"`` or ``"columns"`` of the query. With them, so may the
            number of estimators of a batch. If ``None``, all supported
            dimensions are dynamic; ``()`` makes all sizes static.
    """

    torch_compile_kwargs: Mapping[str, Any] | None = None
    dynamic_dims: tuple[str, ...] | None = None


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
            ``dynamic`` defaults to ``False``, so that only the sizes that
            are marked, *e.g.*, by :func:`torch._dynamo.maybe_mark_dynamic`,
            may change without compiling again. ``isolate_recompiles``
            defaults to ``True``, so that the models of the tasks do not
            share one limit on the number of compilations.
    """
    kwargs = {"dynamic": False, "isolate_recompiles": True} | kwargs
    # A copy, as `torch.compile` removes entries of the options, which the
    # models of all tasks share.
    if (
        kwargs.get("backend", "inductor") == "inductor"
        and kwargs.get("mode") is None
    ):
        kwargs["options"] = {"allow_buffer_reuse": False} | dict(
            kwargs.get("options") or {}
        )
    elif kwargs.get("options") is not None:
        kwargs["options"] = dict(kwargs["options"])
    return torch.compile(model, **kwargs)


def _call_compiled_model(
    model: Callable[..., Tensor],
    compiled_model: Callable[..., Tensor],
    dynamic_dims: tuple[int, ...],
    x: Tensor,  # [..., R, C]
    y: Tensor,  # [..., R_context]
    cache: Cache | None = None,
    **kwargs: Any,
) -> Tensor:  # [..., R, *]
    r"""Call the model of one task compiled by :func:`compile_model`.

    Marks the sizes that follow ``dynamic_dims`` as dynamic, on the inputs
    and on the entries of ``cache``, so that the compiled model serves fits
    on other tables.

    Args:
        model: The model, which runs a query without rows.
        compiled_model: The compiled model.
        dynamic_dims: The dimensions of the table, ``[E, R, D]``, counted from
            its last one, whose sizes are dynamic.
        x: The rows.
        y: The targets of the context rows.
        cache: The cache of the fitted context.
        kwargs: Further keyword arguments of the model. Tensors among them
            hold one value per column, ``[..., C]``; the compiled model
            specializes on the other values.
    """
    # Compiled code assumes sizes of zero and one: a query without rows runs
    # uncompiled, and a single row runs as two copies of it, as each row
    # attends to the context only.
    rows = x.size(-2)
    if rows == 0:
        return model(x=x, y=y, cache=cache, **kwargs)
    if rows == 1 and -2 in dynamic_dims:
        x = torch.cat([x, x], dim=-2)

    batch = x.size()[:-2]
    columns = {
        key: value.expand(*batch, -1)
        for key, value in kwargs.items()
        if isinstance(value, Tensor)
    }
    if len(batch) > 1:
        # ECOC adds a dimension of subtasks before the estimators. Merge them,
        # so that the model compiled for `[E, R, D]` serves it as well.
        def flatten(tensor: Tensor) -> Tensor:
            if tensor.size()[: len(batch)] == batch:
                tensor = tensor.flatten(0, len(batch) - 1)
            # Not a view, as compiled code depends on the tensor that a view
            # was made from.
            return tensor.detach()

        x, y = flatten(x), flatten(y)
        columns = {key: flatten(value) for key, value in columns.items()}
        if cache is not None:
            cache = cache._apply_tensor(flatten)
    # Compiled code guards strides and dispatch keys: ECOC expands the query
    # of a single estimator with zero strides, and fitted tensors per column
    # are no inference tensors.
    x = x.contiguous()
    columns = {key: value.clone() for key, value in columns.items()}
    # Each input marks the dimensions of the table it has, so that fits with
    # other numbers of estimators (-3), rows (-2) or columns (-1) reuse the
    # compiled model. The query is `[E, R, C]`:
    _mark_dynamic(x, {-3: -3, -2: -2, -1: -1}, dynamic_dims)
    # Its targets are empty, `[E, 0]`, as the cache holds the context:
    _mark_dynamic(y, {-3: -2}, dynamic_dims)
    # Tensors per column are `[E, C]`:
    for value in columns.values():
        _mark_dynamic(value, {-3: -2, -1: -1}, dynamic_dims)
    # Cache entries mark the dimensions they were recorded with:
    if cache is not None:
        cache._mark_dynamic(dynamic_dims)
    out = compiled_model(x=x, y=y, cache=cache, **(kwargs | columns))
    return out.reshape(*batch, *out.size()[-2:])[..., :rows, :]
