# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor inputs for compiled one-shot and cached inference."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import Tensor

from sdm.cache import Cache

# The dimensions of a table, `[E, R, D]`, counted from its last one.
_DYNAMIC_DIMS = (-3, -2, -1)


def _compile_kwargs(**kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("dynamic", False)
    if "isolate_recompiles" in inspect.signature(torch.compile).parameters:
        kwargs.setdefault("isolate_recompiles", True)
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
) -> Tensor:  # [..., R_query, *]
    # One-shot inputs start with the context. On replay y is empty.
    query_rows = x.size(-2) - y.size(-1)
    if query_rows == 0:
        return model.forward(x=x, y=y, cache=cache, **kwargs)
    if query_rows == 1:
        # Avoid specializing on one query. Only duplicate the query row,
        # which attends to the context but not to other queries.
        x = torch.cat([x, x[..., -1:, :]], dim=-2)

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

    x = x.contiguous()
    columns = {key: value.clone() for key, value in columns.items()}

    for tensor in (x, *columns.values()):
        torch._dynamo.maybe_mark_dynamic(tensor, list(range(tensor.ndim)))
    if y.ndim == 2:
        torch._dynamo.maybe_mark_dynamic(y, 0)
    if y.size(-1) > 0:
        torch._dynamo.maybe_mark_dynamic(y, y.ndim - 1)
    if cache is not None:
        cache._mark_dynamic(_DYNAMIC_DIMS)
    out = model(x=x, y=y, cache=cache, **(kwargs | columns))
    return out.reshape(*batch, *out.size()[-2:])[..., :query_rows, :]
