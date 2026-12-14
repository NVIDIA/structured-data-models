# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The call of a compiled model in :meth:`~sdm.models.ICLModel.predict`."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from sdm.cache import Cache, _mark_dynamic

# The dimensions of a table, `[E, R, D]`, counted from its last one.
_DYNAMIC_DIMS = (-3, -2, -1)


def _compile_kwargs(**kwargs: Any) -> dict[str, Any]:
    kwargs = {"dynamic": False, "isolate_recompiles": True} | kwargs
    # A copy, as `torch.compile` removes entries of the options, which the
    # compiled models share.
    if (
        kwargs.get("backend") in (None, "inductor")
        and kwargs.get("mode") is None
    ):
        kwargs["options"] = {"allow_buffer_reuse": False} | dict(
            kwargs.get("options") or {}
        )
    elif kwargs.get("options") is not None:
        kwargs["options"] = dict(kwargs["options"])
    return kwargs


def _call_compiled_model(
    model: torch.nn.Module,
    x: Tensor,  # [..., R, C]
    y: Tensor,  # [..., R_context]
    cache: Cache | None = None,
    **kwargs: Any,
) -> Tensor:  # [..., R, *]
    # Compiled code assumes sizes of zero and one: a query without rows runs
    # uncompiled, and a single row runs as two copies of it, as each row
    # attends to the context only.
    rows = x.size(-2)
    if rows == 0:
        return model.forward(x=x, y=y, cache=cache, **kwargs)
    if rows == 1:
        x = torch.cat([x, x], dim=-2)

    batch = x.size()[:-2]
    columns = {
        key: value.expand(*batch, -1)
        for key, value in kwargs.items()
        if isinstance(value, Tensor)
        and key not in {"seqused_train", "seqused_cols"}
    }
    seqused_train = kwargs.get("seqused_train")
    if isinstance(seqused_train, Tensor):
        seqused_train = seqused_train.expand(batch)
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
        if isinstance(seqused_train, Tensor):
            seqused_train = flatten(seqused_train)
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
    _mark_dynamic(x, {-3: -3, -2: -2, -1: -1}, _DYNAMIC_DIMS)
    # Its targets are empty, `[E, 0]`, as the cache holds the context:
    _mark_dynamic(y, {-3: -2}, _DYNAMIC_DIMS)
    # Tensors per column are `[E, C]`:
    for value in columns.values():
        _mark_dynamic(value, {-3: -2, -1: -1}, _DYNAMIC_DIMS)
    if isinstance(seqused_train, Tensor):
        seqused_train = seqused_train.clone()
        _mark_dynamic(seqused_train, {-3: -1}, _DYNAMIC_DIMS)
        kwargs["seqused_train"] = seqused_train
    # Cache entries mark the dimensions they were recorded with:
    if cache is not None:
        cache._mark_dynamic(_DYNAMIC_DIMS)
    out = model(x=x, y=y, cache=cache, **(kwargs | columns))
    return out.reshape(*batch, *out.size()[-2:])[..., :rows, :]
