# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from torch import Tensor

from sdm import TableTensor
from sdm.models import ICLModel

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
        x_query = model.preprocess(x)
        if len(x_query) != 1:
            raise RuntimeError(
                f"{self.__class__.__name__!r} requires exactly one estimator "
                f"in {model.__class__.__name__!r}"
            )
        x = x_query[0]
        if baselines is not None:
            baselines = model.preprocess(baselines)[0]
            # Copy out of inference mode so Captum can track gradients:
            kwargs["baselines"] = baselines.numerical.clone()
        if x.ndim != 2 or x.size(-1) != x.numerical.size(-1):
            raise ValueError(
                f"{self.__class__.__name__!r} requires two-dimensional "
                "numerical preprocessed features"
            )

        def predict(values: Tensor) -> Tensor:
            table = TableTensor.from_tensor(
                values, columns=x.numerical_columns
            )
            out = model.predict_preprocessed(table)
            if self.output_mode == "raw":
                out = out[0]
            elif self.output_mode == "prediction":
                out = model.postprocess(out)
            else:
                raise ValueError(f"Unknown output mode: {self.output_mode!r}")
            out = out[output].numerical
            if out.shape != (values.size(0), 1):
                raise ValueError("Expected one scalar output per query row")
            return out.squeeze(-1)

        attribution = self.method(predict, **self.kwargs)
        values = attribution.attribute(x.numerical.clone(), **kwargs)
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
