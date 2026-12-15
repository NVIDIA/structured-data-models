# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from __future__ import annotations

from collections.abc import Callable
from functools import cache, partial
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

import numpy as np
import torch
from torch import Tensor

from sdm import CategoricalTensor, Stype, TableTensor
from sdm.cache import Cache
from sdm.models import ICLModel

if TYPE_CHECKING:
    from shapiq import InteractionValues


class ShapleyExplainer:
    r"""Compute Shapley values of feature columns from the `"A Unified
    Approach to Interpreting Model Predictions"
    <https://arxiv.org/abs/1705.07874>`_ paper.

    A fitted model is evaluated on subsets of the columns of each query row,
    and the columns outside a subset are removed by imputation.
    The resulting attributions describe each feature's contribution to the
    difference between the row's prediction and the baseline prediction.

    The features are either the preprocessed numerical features of a model
    with a single estimator (``space="preprocessed"``), or the raw numerical
    and categorical input columns, whose predictions run through the full
    recipe and all estimators (``space="raw"``).

    .. note::
        :class:`ShapleyExplainer` requires ``shapiq>=1.8``.
        See `here <https://shapiq.readthedocs.io>`_ on how to install.

    .. code:: python

        import sdm
        import torch

        x_context = sdm.TableTensor.from_tensor(
            torch.tensor([
                [-3., 0.],
                [-2., 1.],
                [-1., 2.],
                [ 1., 0.],
                [ 2., 1.],
                [ 3., 2.],
            ], device="cuda"),
            columns=["signal", "noise"],
        )
        y_context = sdm.TableTensor.from_tensor(
            2 * x_context["signal"].numerical,
            columns=["target"],
        )
        x_query = sdm.TableTensor.from_tensor(
            torch.tensor([[-0.5, 1.], [0., 1.], [0.5, 1.]], device="cuda"),
            columns=["signal", "noise"],
        )

        model = sdm.models.TabICLv2(device="cuda")
        model.fit(x_context, y_context)

        explainer = sdm.explain.ShapleyExplainer()
        out = explainer(
            model,
            x_query,
            output="q500",
            background=x_context,
            budget=4,
        )

        # Feature attributions for the first query row:
        dict(zip(out[0].feature_names, out[0].get_n_order_values(1)))
        # {"signal": -1.7216, "noise": -0.0402}
        out[0].plot_waterfall(out[0].feature_names)

    Args:
        space: Whether to explain the preprocessed features of a single
            estimator (``"preprocessed"``) or the raw input columns
            (``"raw"``).
        kwargs: Additional keyword arguments passed to
            :class:`shapiq.explainer.TabularExplainer`, *e.g.*, ``imputer``,
            ``index`` or ``max_order``.
            With ``space="raw"``, ``imputer="missing"`` removes columns by
            setting them to missing values, which the recipe handles.
    """

    def __init__(
        self,
        space: Literal["preprocessed", "raw"] = "preprocessed",
        **kwargs: Any,
    ) -> None:
        if "model" in kwargs:
            raise ValueError(
                "'model' should be supplied by 'explainer(model=...)'"
            )
        if "data" in kwargs:
            raise ValueError(
                "'data' should be supplied by 'explainer(background=...)'"
            )
        if "categorical_features" in kwargs:
            raise ValueError(
                "'categorical_features' is supplied automatically"
            )
        if "random_state" in kwargs:
            raise ValueError(
                "'random_state' should be supplied by "
                "'explainer(generator=...)'"
            )
        self.space = space
        self.kwargs = kwargs

    def __call__(
        self,
        model: ICLModel,
        x: TableTensor,
        *,
        output: str,
        background: TableTensor | None = None,
        budget: int,
        generator: torch.Generator | None = None,
    ) -> list[InteractionValues]:
        r"""Explain the contributions of features.

        Args:
            model: The fitted model.
            x: The feature tensor of query examples with shape ``[R, D]``
                with ``R`` rows and ``D`` columns.
            output: The name of the predicted column to explain.
            background: The feature tensor of reference rows with shape
                ``[R_background, D]``, *e.g.*, the in-context examples.
                Not used by ``imputer="missing"``.
            budget: The budget to use for the approximation.
            generator: Pseudorandom number generator used for sampling column
                subsets and reference rows.

        Returns:
            The :class:`~shapiq.interaction_values.InteractionValues` of each
            query row.
        """
        from shapiq import TabularExplainer

        kwargs: dict[str, Any] = dict(self.kwargs)
        missing = kwargs.get("imputer") == "missing"
        if missing:
            if self.space != "raw":
                raise ValueError("imputer='missing' requires space='raw'")
            kwargs["imputer"] = "baseline"
        elif background is None:
            raise ValueError(
                f"'background' is required for "
                f"imputer={kwargs.get('imputer', 'marginal')!r}"
            )

        random_state: int | None = None
        if generator is not None:
            random_state = int(
                torch.randint(2**31, (), generator=generator, device=x.device)
            )

        if self.space == "preprocessed":
            assert background is not None
            features = _preprocessed(model, x, background, output)
        elif self.space == "raw":
            features = _raw(model, x, background, output)
        else:
            raise ValueError(f"Unknown space {self.space!r}")

        if missing:
            data = np.full((1, len(features.names)), np.nan)
        else:
            assert features.background is not None
            data = features.background
        if len(data) == 1:
            # `shapiq` skips the empty prediction for a single row.
            data = data.repeat(2, axis=0)

        explainer = TabularExplainer(
            model=features.predict,
            data=data,
            categorical_features=features.categorical,
            random_state=random_state,
            **kwargs,
        )
        values = list(explainer.explain_X(features.inputs, budget=budget))
        for value in values:
            value.feature_names = features.names  # type: ignore
        return values

    def __repr__(self) -> str:
        args = ", ".join(
            f"{key}={value!r}" if isinstance(value, str) else f"{key}={value}"
            for key, value in {"space": self.space, **self.kwargs}.items()
        )
        return f"{self.__class__.__name__}({args})"


class RecontextualizedShapleyExplainer:
    r"""Compute Shapley values of preprocessed feature columns via
    recontextualization from the `"Interpretable Machine Learning for TabPFN"
    <https://arxiv.org/abs/2403.10923>`_ paper.

    The columns outside a subset are dropped from both the in-context and the
    query examples, so that the model predicts as if it had never seen them.

    .. note::
        :class:`ShapleyExplainer` requires ``shapiq>=1.8``.
        See `here <https://shapiq.readthedocs.io>`_ on how to install.

    .. code:: python

        import sdm
        import torch

        x_context = sdm.TableTensor.from_tensor(
            torch.tensor([
                [-3., 0.],
                [-2., 1.],
                [-1., 2.],
                [ 1., 0.],
                [ 2., 1.],
                [ 3., 2.],
            ], device="cuda"),
            columns=["signal", "noise"],
        )
        y_context = sdm.TableTensor.from_tensor(
            2 * x_context["signal"].numerical,
            columns=["target"],
        )
        x_query = sdm.TableTensor.from_tensor(
            torch.tensor([[-0.5, 1.], [0., 1.], [0.5, 1.]], device="cuda"),
            columns=["signal", "noise"],
        )

        model = sdm.models.TabICLv2(device="cuda")

        explainer = sdm.explain.RecontextualizedShapleyExplainer()
        out = explainer(
            model,
            x_context,
            y_context,
            x_query,
            output="q500",
            budget=4,
        )

        # Feature attributions for the first query row:
        dict(zip(out[0].feature_names, out[0].get_n_order_values(1)))
        # {"signal": -1.6604, "noise": -0.5296}
        out[0].plot_waterfall(out[0].feature_names)

    Args:
        kwargs: Additional keyword arguments passed to
            :class:`shapiq.explainer.AgnosticExplainer`, *e.g.*, ``index`` or
            ``max_order``.
    """

    def __init__(self, **kwargs: Any) -> None:
        if "game" in kwargs:
            raise ValueError("'game' is supplied automatically")
        if "n_players" in kwargs:
            raise ValueError("'n_players' is supplied automatically")
        if "random_state" in kwargs:
            raise ValueError(
                "'random_state' should be supplied by "
                "'explainer(generator=...)'"
            )
        self.kwargs = kwargs

    def __call__(
        self,
        model: ICLModel,
        x_context: TableTensor,
        y_context: TableTensor,
        x_query: TableTensor,
        *,
        output: str,
        budget: int,
        **kwargs: Any,
    ) -> list[InteractionValues]:
        r"""Explain the contributions of feature columns.

        Args:
            model: The model.
            x_context: The feature tensor of in-context examples with shape
                ``[R_context, D]`` with ``R_context`` rows and ``D``
                columns.
            y_context: The targets of in-context examples with shape
                ``[R_context, 1]``.
            x_query: The feature tensor of query examples with shape
                ``[R_query, D]`` with ``R_query`` rows and ``D`` columns.
            output: The name of the predicted column to explain.
            budget: The budget to use for the approximation.
            kwargs: Additional keyword arguments passed to the model.

        Returns:
            The :class:`~shapiq.interaction_values.InteractionValues` of each
            query row.
        """
        from shapiq import AgnosticExplainer

        generator = kwargs.pop("generator", None)
        names = [
            name for columns in x_query.columns.values() for name in columns
        ]

        @cache
        def predict(coalition: tuple[bool, ...]) -> np.ndarray:  # [R_query]
            absent = [name for name, keep in zip(names, coalition) if not keep]
            pred = model(
                x_context=x_context.drop_columns(absent),
                y_context=y_context,
                x_query=x_query.drop_columns(absent),
                generator=None
                if generator is None
                else generator.clone_state(),
                **kwargs,
            )[output]
            return pred.numerical.squeeze(-1).cpu().double().numpy()

        def game(coalitions: np.ndarray, row: int) -> np.ndarray:  # [N]
            return np.array(
                [predict(tuple(c))[row] for c in coalitions.tolist()]
            )

        random_state: int | None = None
        if generator is not None:
            random_state = int(
                torch.randint(
                    2**31,
                    size=(),
                    generator=generator.clone_state(),
                    device=x_query.device,
                )
            )

        values: list[InteractionValues] = []
        for row in range(len(x_query)):
            explainer = AgnosticExplainer(
                game=partial(game, row=row),
                n_players=x_query.size(-1),
                random_state=random_state,
                **self.kwargs,
            )
            values.append(explainer.explain(budget=budget))
        for value in values:
            value.feature_names = tuple(names)  # type: ignore
        return values

    def __repr__(self) -> str:
        args = ", ".join(
            f"{key}={value!r}" if isinstance(value, str) else f"{key}={value}"
            for key, value in self.kwargs.items()
        )
        return f"{self.__class__.__name__}({args})"


class _Features(NamedTuple):
    inputs: np.ndarray  # [R, D]
    background: np.ndarray | None  # [R_background, D]
    categorical: list[int]
    names: tuple[str, ...]
    predict: Callable[[np.ndarray], np.ndarray]  # [N, D] -> [N]


def _preprocessed(
    model: ICLModel,
    x: TableTensor,
    background: TableTensor,
    output: str,
) -> _Features:
    if model._recipe_execution.num_members != 1:
        raise RuntimeError(
            f"space='preprocessed' requires exactly one estimator in "
            f"{model.__class__.__name__!r}; use space='raw' to explain all "
            f"estimators"
        )

    x = model.recipe.features.transform(x)
    background = model.recipe.features.transform(background)

    assert model._cache is not None
    mask = cast(Tensor, cast(Cache, model._cache[0])["categorical_mask"])

    def predict(values: np.ndarray) -> np.ndarray:
        table = TableTensor(
            columns={Stype.numerical: x.columns[Stype.numerical]},
            numerical=torch.from_numpy(values.astype(np.float64)).to(
                device=x.device,
                dtype=x.numerical.dtype,
            ),
        )
        processor = model.recipe.features
        try:
            model.recipe.features = None
            out = model.predict(table)
        finally:
            model.recipe.features = processor
        return out[output].numerical.squeeze(-1).cpu().numpy()

    return _Features(
        inputs=x.numerical.detach().cpu().numpy(),
        background=background.numerical.detach().cpu().numpy(),
        categorical=mask.nonzero().view(-1).tolist(),
        names=x.numerical_columns,
        predict=predict,
    )


def _raw(
    model: ICLModel,
    x: TableTensor,
    background: TableTensor | None,
    output: str,
) -> _Features:
    unsupported = [
        name
        for stype, names in x.columns.items()
        if stype not in (Stype.numerical, Stype.categorical)
        for name in names
    ]
    if unsupported:
        raise ValueError(
            f"space='raw' supports numerical and categorical columns only "
            f"(got {unsupported}); use space='preprocessed' instead"
        )
    if background is not None and not _same_categories(x, background):
        raise ValueError(
            "Expected 'x' and 'background' to share their categories, *e.g.*, "
            "by slicing both from the same table"
        )

    num_numerical = len(x.columns[Stype.numerical])

    def predict(values: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(values.astype(np.float64)).to(x.device)
        numerical, code = tensor.tensor_split([num_numerical], dim=-1)
        table = TableTensor(
            columns={
                Stype.numerical: x.columns[Stype.numerical],
                Stype.categorical: x.columns[Stype.categorical],
            },
            numerical=numerical.to(x.numerical.dtype),
            categorical=CategoricalTensor(
                code=code.nan_to_num(-1).to(x.categorical.dtype),
                categories=x.categorical.categories,
            ),
        )
        out = model.predict(table)[output].numerical  # [..., N, 1]
        if out.dim() != 2:
            raise RuntimeError(
                "space='raw' requires one prediction per row, but the recipe "
                "returns one per estimator"
            )
        return out.squeeze(-1).cpu().numpy()

    return _Features(
        inputs=_to_numpy(x),
        background=None if background is None else _to_numpy(background),
        categorical=list(range(num_numerical, x.size(-1))),
        names=x.columns[Stype.numerical] + x.columns[Stype.categorical],
        predict=predict,
    )


def _to_numpy(x: TableTensor) -> np.ndarray:  # [R, D]
    r"""Numerical values followed by category codes, with missing as NaN."""
    code = x.categorical.code.double()  # [R, D_cat]
    code[code < 0] = torch.nan
    numerical = x.numerical.detach().double()
    return torch.cat([numerical, code], dim=-1).cpu().numpy()


def _same_categories(x: TableTensor, other: TableTensor) -> bool:
    return all(
        a is b or a.tolist() == b.tolist()
        for a, b in zip(
            x.categorical.categories,
            other.categorical.categories,
            strict=True,
        )
    )
