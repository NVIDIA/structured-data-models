# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The compiled model of :meth:`~sdm.models.ICLModel.predict`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor


def compile_model(
    model: Callable[..., Tensor],
    **kwargs: Any,
) -> Callable[..., Tensor]:
    r"""Compile the model of one task using :func:`torch.compile`.

    Compiled predict calls it once per estimator batch, see
    :meth:`~sdm.models.ICLModel._predict`, and runs the rest of predict as
    plain Python: the checks of the input, the feature processors, the loop
    over estimator batches, the copy of the fitted cache to the device and the
    output step.

    The compiled code assumes the Python values among its inputs and sizes of
    zero and one, and compiles again when they change. The model sees
    tensors only, so fits on other data reuse the compiled code.

    Args:
        model: The model.
        kwargs: Keyword arguments passed to :func:`torch.compile`.
            ``dynamic`` defaults to ``False``, so that only the sizes that
            are marked, *e.g.*, by :func:`torch._dynamo.maybe_mark_dynamic`,
            may change without compiling again. ``isolate_recompiles``
            defaults to ``True``, as the models of two tasks, compiled from
            one function, would otherwise share one limit on the number of
            compilations.
    """
    kwargs = {"dynamic": False, "isolate_recompiles": True} | kwargs
    # A copy, as `torch.compile` removes some entries of the options.
    if kwargs.get("options") is not None:
        kwargs["options"] = dict(kwargs["options"])
    # Each size on its own: sizes that are equal in the first call, e.g., 8
    # rows and 8 columns, would otherwise be one variable of the compiled
    # code, which compiles again once they differ.
    return torch.fx.experimental._config.patch(use_duck_shape=False)(
        torch.compile(model, **kwargs)
    )
