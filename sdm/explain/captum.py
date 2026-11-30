# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor

from sdm import TableTensor
from sdm.explain.saliency import TrackOutputGradients
from sdm.models import ICLModel
from sdm.processing.execution import RecipeExecution

if TYPE_CHECKING:
    from captum.attr import Attribution


class CaptumExplainer:
    """Compute attributions of preprocessed feature cells with Captum.

    Gradient methods explain raw model outputs before target inversion and
    output postprocessing. Perturbation methods explain processed predictions.
    The fitted context is held fixed.

    Only one estimator and numerical preprocessed features are supported.
    Query rows must be independent because Captum batches their evaluations.
    Related tables and methods requiring a module or layer are not supported.

    .. note::
        :class:`CaptumExplainer` requires ``captum>=0.9``.
        See `here <https://captum.ai>`_ on how to install.

    Args:
        method: Captum input attribution class accepting a prediction callable,
            *e.g.*, `IntegratedGradients
            <https://captum.ai/api/integrated_gradients.html>`_ or
            `FeatureAblation <https://captum.ai/api/feature_ablation.html>`_.
        kwargs: Additional keyword arguments passed to the attribution class,
            *e.g.*, ``multiply_by_inputs``.
    """

    def __init__(self, method: type[Attribution], **kwargs: Any) -> None:
        self.method = method
        self.kwargs = kwargs

    def __call__(
        self,
        model: ICLModel,
        x: Tensor | TableTensor,
        *,
        output: str,
        **kwargs: Any,
    ) -> TableTensor | tuple[TableTensor, Tensor]:
        """Explain a named prediction column with the chosen Captum method.

        Args:
            model: The fitted model.
            x: The feature tensor of independent query examples with shape
                ``[R, D]`` with ``R`` rows and ``D`` columns.
            output: The name of the raw model output column for gradient
                methods, or the processed prediction column for perturbation
                methods.
            kwargs: Additional keyword arguments passed to ``attribute``,
                *e.g.*, ``baselines``, ``n_steps`` or ``internal_batch_size``.
                Baselines and feature masks refer to preprocessed features.
                The baseline defaults to zero for methods that accept one.

        Returns:
            Attributions with the preprocessed feature names and shape
            ``[R, D_processed]``. If ``return_convergence_delta=True`` is
            passed, also returns Captum's convergence delta for each row.
        """
        from captum.attr import GradientAttribution

        if model._cache is None:
            raise RuntimeError(
                f"{model.__class__.__name__!r} not yet fitted. Make sure to "
                f"call '{model.__class__.__name__}.fit()' before."
            )
        recipe_execution = cast(
            RecipeExecution,
            model._cache["recipe_execution"],
        )
        if recipe_execution.num_members != 1:
            raise RuntimeError(
                f"{self.__class__.__name__!r} requires exactly one estimator "
                f"in {model.__class__.__name__!r}"
            )

        with torch.no_grad():
            x = recipe_execution.transform(x, related_tables=None)[0].x
        if x.ndim != 2 or x.size(-1) != x.numerical.size(-1):
            raise ValueError(
                f"{self.__class__.__name__!r} requires two-dimensional "
                "numerical preprocessed features"
            )

        callback = (
            TrackOutputGradients()
            if issubclass(self.method, GradientAttribution)
            else None
        )

        def predict(values: Tensor) -> Tensor:
            table = TableTensor.from_tensor(
                values, columns=x.numerical_columns
            )
            processor = recipe_execution.recipe.features
            try:
                recipe_execution.recipe.features = None
                out = model.predict(
                    table,
                    callbacks=[] if callback is None else [callback],
                )
            finally:
                recipe_execution.recipe.features = processor
            out = (out if callback is None else callback.out)[output].numerical
            if out.shape != (values.size(0), 1):
                raise ValueError("Expected one scalar output per query row")
            return out.squeeze(-1)

        attribution = self.method(predict, **self.kwargs)
        values = attribution.attribute(x.numerical, **kwargs)
        if isinstance(values, tuple):
            values, delta = values
            return x.replace_blocks(numerical=values), delta
        return x.replace_blocks(numerical=values)

    def __repr__(self) -> str:
        args = ", ".join(
            [self.method.__name__]
            + [f"{key}={value!r}" for key, value in self.kwargs.items()]
        )
        return f"{self.__class__.__name__}({args})"
