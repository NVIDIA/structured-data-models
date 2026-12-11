# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any, TypeVar, cast

from sdm.models.base import ICLModel, Model

T = TypeVar("T", bound=Model)


def compile(
    model: T,
    *,
    fullgraph: bool = False,
    dynamic: bool | None = None,
    backend: str | Callable[..., Any] | None = None,
    mode: str | None = None,
    options: dict[str, str | int | bool | Callable[..., Any]] | None = None,
    disable: bool = False,
    **kwargs: Any,
) -> T:
    """Compile a :class:`~sdm.models.Model` with :func:`torch.compile`.

    Experimental: only :meth:`~sdm.models.ICLModel.predict` runs compiled for
    now, and only the model: it sees tensors only, not the names of the
    columns or of the classes, so later fits on other tables or relational
    schemas can reuse the compiled graph. Fits, training, predictions with
    gradients, and hierarchical classification (:class:`~sdm.models.TabICLv2`
    and :class:`~sdm.models.KumoRelational` above 10 classes) run uncompiled,
    and so do ``model``, further copies, and loaded models, as compiling is a
    runtime choice.

    .. code-block:: python

        import torch

        import sdm
        from sdm.models import KumoTabular

        # Dynamic rows and columns across queries and refits by default:
        model = sdm.compile(KumoTabular())

        # Static columns and context, dynamic query batch size:
        model = sdm.compile(KumoTabular(), dynamic=False)
        model.fit(x_train, y_train)
        torch._dynamo.mark_dynamic(x_test, 0)
        pred = model.predict(x_test)

    Args:
        model: The :class:`sdm.models.Model` to compile.
        fullgraph: Whether to require capturing each compiled model component
            as a single graph without graph breaks.
        dynamic: Dynamic shape policy:

            - ``None`` (default): Unlike :func:`torch.compile` (which starts
              static and recompiles when shapes change), ``sdm.compile``
              passes ``dynamic=False`` to :func:`torch.compile` and marks the
              data dimensions (rows, columns, estimator batches, and
              relational schema sizes) dynamic from the first call while
              keeping model widths static.
            - ``False``: Keeps dimensions static unless marked on inputs to
              :meth:`sdm.models.ICLModel.fit` or
              :meth:`sdm.models.ICLModel.predict` via
              ``torch._dynamo.mark_dynamic`` or
              ``torch._dynamo.maybe_mark_dynamic`` (converted internally to
              weak dynamic hints).
            - ``True``: Passes ``dynamic=True`` directly to
              :func:`torch.compile`.
        backend: Compiler backend passed to :func:`torch.compile`. If ``None``,
            uses PyTorch's default compiler backend.
        mode: Optimization preset passed to :func:`torch.compile` (*e.g.*,
            ``"max-autotune-no-cudagraphs"``).
        options: Backend option dictionary passed to :func:`torch.compile`.
            When using Inductor with ``mode=None``, ``allow_buffer_reuse``
            defaults to ``False`` unless overridden.
        disable: If ``True``, returns an uncompiled shallow copy of ``model``.
        kwargs: Additional keyword arguments forwarded to
            :func:`torch.compile`. ``isolate_recompiles`` defaults to ``True``
            when supported by PyTorch.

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

    compiled = copy.copy(model)
    compiled._compiled_models = (
        None
        if disable
        else compiled._compile_models(
            fullgraph=fullgraph,
            dynamic=dynamic,
            backend=backend,
            mode=mode,
            options=options,
            **kwargs,
        )
    )
    return cast(T, compiled)
