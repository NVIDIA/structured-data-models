# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from typing import Any, TypeVar, cast

from sdm.models.base import ICLModel, Model

T = TypeVar("T", bound=Model)


def compile(
    model: T,
    *,
    dynamic_dims: tuple[str, ...] | None = None,
    **kwargs: Any,
) -> T:
    """Compile a :class:`~sdm.models.Model` with :func:`torch.compile`.

    Experimental: only :meth:`~sdm.models.ICLModel.predict` runs compiled for
    now, and only the model: it sees tensors only, not the names of the
    columns or of the classes, so later fits on other tables or relational
    schemas reuse it. Fits, training, predictions with gradients, and
    hierarchical classification (:class:`~sdm.models.TabICLv2` and
    :class:`~sdm.models.KumoRelational` above 10 classes) run uncompiled, and
    so do ``model``, further copies and loaded models, as compiling is a
    runtime choice.

    .. code-block:: python

        import sdm
        from sdm.models import KumoTabular

        model = sdm.compile(KumoTabular())

        model = sdm.compile(
            KumoTabular(),
            dynamic_dims=("rows",),
            mode="max-autotune-no-cudagraphs",
        )

    Args:
        model: The model to compile.
        dynamic_dims: The names of the dimensions whose sizes may change
            without compiling again, *e.g.*, ``"rows"`` or ``"columns"`` of
            the query (or of each table for
            :class:`~sdm.models.KumoRelational`). If ``None``, all supported
            dimensions are dynamic.
        kwargs: Keyword arguments passed to :func:`torch.compile`.
            ``dynamic`` defaults to ``False``, so that only the sizes of
            ``dynamic_dims`` may change without compiling again.
            ``isolate_recompiles`` defaults to ``True``, so that the models
            of the tasks do not share one limit on the number of
            compilations.

    Returns:
        A compiled copy of ``model`` sharing its parameters, leaving ``model``
        uncompiled.
    """
    if not isinstance(model, Model):
        raise TypeError(f"Expected a 'Model', got '{type(model).__name__}'.")
    if not isinstance(model, ICLModel) or not model._supports_compile:
        raise NotImplementedError(
            f"{type(model).__name__!r} does not support 'sdm.compile'."
        )
    if dynamic_dims is None:
        names = model.supported_dynamic_dims
    else:
        unknown = set(dynamic_dims) - set(model.supported_dynamic_dims)
        if unknown:
            raise ValueError(
                f"Unknown dynamic dimensions {sorted(unknown)}. Valid "
                f"dimensions are {list(model.supported_dynamic_dims)}."
            )
        names = dynamic_dims

    compiled = copy.copy(model)
    compiled._compiled_models = compiled._compile_models(
        dynamic_dims=tuple(
            model.supported_dynamic_dims[name] for name in names
        ),
        **kwargs,
    )
    return cast(T, compiled)
