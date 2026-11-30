# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from torch import Tensor

from sdm import TableTensor
from sdm.models import Callback, ICLModel
from sdm.processing.execution import RecipeExecution

if TYPE_CHECKING:
    from captum.attr import Attribution


class CaptumExplainer:
    """Compute attributions of preprocessed feature cells with Captum.

    By default, all methods explain raw model outputs before target inversion
    and output postprocessing. The fitted context is held fixed.

    Only one estimator and numerical preprocessed features are supported.

    .. note::
        :class:`CaptumExplainer` requires ``captum>=0.9``.
        See `here <https://captum.ai>`_ on how to install.

    Args:
        method: Captum input attribution class accepting a prediction callable,
            *e.g.*, `IntegratedGradients
            <https://captum.ai/api/integrated_gradients.html>`_ or
            `FeatureAblation <https://captum.ai/api/feature_ablation.html>`_.
        output_mode: Whether to explain raw model outputs (``"raw"``) or
            predictions after target inversion and output postprocessing
            (``"prediction"``). Prediction gradients require differentiable
            postprocessing.
        kwargs: Additional keyword arguments passed to the attribution class,
            *e.g.*, ``multiply_by_inputs``.
    """

    def __init__(
        self,
        method: type[Attribution],
        *,
        output_mode: Literal["raw", "prediction"] = "raw",
        **kwargs: Any,
    ) -> None:
        self.method = method
        self.output_mode = output_mode
        self.kwargs = kwargs

    def __call__(
        self,
        model: ICLModel,
        x: Tensor | TableTensor,
        *,
        output: str,
        baselines: Tensor | TableTensor | None = None,
        **kwargs: Any,
    ) -> TableTensor | tuple[TableTensor, Tensor]:
        """Explain a named prediction column with the chosen Captum method.

        Args:
            model: The fitted model.
            x: The feature tensor of query examples with shape
                ``[R, D]`` with ``R`` rows and ``D`` columns.
            output: The name of the output column in the selected
                ``output_mode``.
            baselines: Reference rows in the original feature space with shape
                ``[R_baseline, D]``. Transformed with the fitted feature
                recipe, like ``x``. The number of rows must satisfy Captum
                method. If omitted, methods accepting baselines use zero in
                preprocessed feature space.
            kwargs: Additional keyword arguments passed to ``attribute``,
                *e.g.*, ``n_steps`` or ``internal_batch_size``. Feature masks
                and noise scales refer to preprocessed features.

        Returns:
            Attributions with the preprocessed feature names and shape
            ``[R, D_processed]``. If ``return_convergence_delta=True`` is
            passed, also returns Captum's convergence delta for each row.
        """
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
            if baselines is not None:
                kwargs["baselines"] = recipe_execution.transform(
                    baselines, related_tables=None
                )[0].x.numerical
        if x.ndim != 2 or x.size(-1) != x.numerical.size(-1):
            raise ValueError(
                f"{self.__class__.__name__!r} requires two-dimensional "
                "numerical preprocessed features"
            )

        if self.output_mode == "raw":
            callback = TrackModelOutput()
        elif self.output_mode == "prediction":
            callback = None
        else:
            raise ValueError(f"Unknown output mode: {self.output_mode!r}")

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
            + (
                [f"output_mode={self.output_mode!r}"]
                if self.output_mode != "raw"
                else []
            )
            + [f"{key}={value!r}" for key, value in self.kwargs.items()]
        )
        return f"{self.__class__.__name__}({args})"


class TrackModelOutput(Callback):  # noqa: D101
    out: TableTensor

    def on_model_forward_end(  # noqa: D102
        self,
        model: torch.nn.Module,
        out: TableTensor,
    ) -> TableTensor:
        self.out = out
        return out.replace_blocks(numerical=out.numerical.detach().clone())
