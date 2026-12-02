# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import Any, ClassVar, Literal, cast

import torch
from torch import Tensor
from torch.nn import Identity, Linear, ModuleDict

from sdm import (
    Recipe,
    RelatedTables,
    Stype,
    TableTensor,
    Task,
    TaskLike,
)
from sdm.cache import Cache, _mark_dynamic
from sdm.models import ECOC, Callback, ICLModel
from sdm.models._huggingface import download_checkpoint
from sdm.models.base.compile import compile_component, compile_features
from sdm.models.base.icl import _transform_output
from sdm.models.kumo.tabular.icl import ICLBlock
from sdm.models.kumo.tabular.recipe import default_recipe
from sdm.models.kumo.tabular.row_embedding import RowEmbedding
from sdm.processing.execution import RecipeExecution

MODEL_KWARGS: dict[str, dict[str, Any]] = {
    "small": {
        "cell_channels": 128,
        "num_embedding_layers": 4,
        "num_embedding_heads": 4,
        "num_inducing_points": 128,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 512,
        "num_icl_layers": 12,
        "num_icl_heads": 8,
        "num_icl_key_value_heads_for_query": None,
    },
    "medium": {
        "cell_channels": 256,
        "num_embedding_layers": 6,
        "num_embedding_heads": 4,
        "num_inducing_points": 256,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 512,
        "num_icl_layers": 24,
        "num_icl_heads": 8,
        "num_icl_key_value_heads_for_query": 2,
    },
    "large": {
        "cell_channels": 256,
        "num_embedding_layers": 6,
        "num_embedding_heads": 4,
        "num_inducing_points": 256,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 1024,
        "num_icl_layers": 24,
        "num_icl_heads": 16,
        "num_icl_key_value_heads_for_query": 2,
    },
}


_QUANTILE_COLUMNS = tuple(f"q{i:03d}" for i in range(1, 1000))


class KumoTabular(ICLModel):
    r"""The tabular foundation model from the `"NVIDIA Kumo Tabular: Pushing
    the Accuracy-Efficiency Frontier for Tabular Prediction"
    <https://arxiv.org/abs/2611.23001>`__ paper.

    .. figure:: /images/kumo_tabular.svg
        :width: 100%

    :class:`KumoTabular` processes a table in two stages. First, an interleaved
    row/column encoder transforms raw table cells into fixed-size row
    representations. Numerical and categorical cells use separate learned
    Fourier frequencies and projections, together with a learned missingness
    projection. Each encoder stage consists of:

    * **Column-wise:** Each feature group is processed across rows using
      induced set attention. Both context and query cells attend only to
      context-row keys and values.
    * **Row-wise:** Each row's feature groups and learnable readout tokens
      attend to one another, combining feature interactions into a fixed-size
      row representation.

    Second, a dataset-wise in-context learning transformer processes the row
    representations and predicts each query target from the labeled context
    rows. The ``"large"`` model widens this transformer to 1024 channels and
    16 attention heads. Its four 256-channel readout tokens concatenate
    directly to that width without a projection layer.

    Args:
        task: The tasks to initialize. If ``None``, all tasks supported by this
            model are initialized.
        size: The model size, one of ``"small"``, ``"medium"``, or
            ``"large"``. Defaults to ``"large"``.
        pretrained: Whether to load pretrained checkpoints.
        device: The device for model parameters. If ``None``, uses PyTorch's
            default device.
    """

    supported_feature_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical}
    )
    supported_target_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical, Stype.categorical}
    )
    supports_multi_target: ClassVar[bool] = False
    supports_context_only_columns: ClassVar[bool] = False
    supports_related_tables: ClassVar[bool] = False

    paper: ClassVar[str] = "https://arxiv.org/abs/2611.23001"
    source: ClassVar[str] = (
        "https://github.com/NVIDIA/structured-data-models/tree/main/sdm/models/kumo/tabular"
    )
    release_date: ClassVar[str] = "2026-09-28"
    parameter_count: ClassVar[str] = "27.46M-215.68M"
    code_license: ClassVar[tuple[str, str]] = (
        "Apache-2.0",
        "https://github.com/NVIDIA/structured-data-models/blob/main/LICENSE",
    )
    weights_license: ClassVar[tuple[str, str]] = (
        "OpenMDW-1.1",
        "https://huggingface.co/nvidia/Kumo-Tabular/blob/main/LICENSE",
    )
    metadata: ClassVar[Mapping[str, str]] = {
        "Classification Output": (
            "Class probabilities; ECOC for more than 10 classes"
        ),
        "Regression Output": (
            '999 quantiles named ``"q001"`` through ``"q999"``'
        ),
        "Missing Values": "Handled natively",
        "Pretraining Scope": "Up to 60,000 rows and 100 columns",
    }

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = None,
        size: Literal["small", "medium", "large"] = "large",
        pretrained: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(task=task)
        self.size = size

        if Task.classification in self.tasks:
            self.ecoc = ECOC(max_classes=10)

        self.models: ModuleDict[TaskLike, torch.nn.Module] = ModuleDict()
        for task in self.tasks:
            self.models[task] = _KumoTabular(
                num_classes=10 if task == Task.classification else 0,
                num_quantiles=999 if task == Task.regression else 0,
                device="meta" if pretrained else device,
                **MODEL_KWARGS[size],
            )

        if pretrained:
            self._load_from_pretrained(size, device=device)

        self.eval()

    def default_recipe(self) -> Recipe:
        r"""
        .. warning::
            Each estimator uses at most 500 columns. For wide tables, some
            columns may remain unused across the ensemble.
            Use at least ``ceil(num_columns / 500)`` estimators to make full
            coverage possible.
        """  # noqa: D212
        return default_recipe()

    def _compile_predict(
        self,
        dynamic_dims: tuple[int, ...] = (-2, -1),
        **kwargs: Any,
    ) -> Callable[..., TableTensor]:
        r"""Compile components of :meth:`predict` using :func:`torch.compile`.

        :meth:`predict` itself runs as plain Python and calls three compiled
        components, see :mod:`sdm.models.base.compile`:

        * the tensor ops of the feature processors, with all sizes dynamic,
          see :func:`~sdm.models.base.compile.compile_features`.
        * the model of a task, once per estimator batch, with the sizes
          along ``dynamic_dims`` and the number of estimators of a batch
          dynamic, and all others static.
        * the output step of regression, with all sizes dynamic.

        The names and order of the columns and of the classes stay outside of
        the compiled code, so later fits on other tables reuse it. Another
        number of estimators compiles the feature processors and the output
        step again. Compiled code assumes sizes of zero and one, so a query
        without rows runs uncompiled, and a query of one row, without related
        tables and callbacks, runs as two copies of the row.

        Args:
            dynamic_dims: The dimensions of the query, ``[R, D]``, whose size
                may change without compiling the model again: ``-2`` for the
                rows, of the query and of the context, and ``-1`` for the
                columns. Every other size of a dimension that is left out
                compiles the model again. With any dynamic dimension, the
                number of estimators of a batch is dynamic as well, except
                that a batch of one estimator compiles the model once more.
                ``()`` makes all sizes of the model static.
            kwargs: Keyword arguments passed to :func:`torch.compile`, see
                :func:`~sdm.models.base.compile.compile_component`.

        Returns:
            The compiled function, which is called like :meth:`predict`.
        """
        if not set(dynamic_dims) <= {-2, -1}:
            raise ValueError(
                f"'dynamic_dims' must hold -2 (rows) and -1 (columns) only "
                f"(got {dynamic_dims})"
            )
        # The model takes tensors of shape `[E, R, D]` of estimators, rows and
        # columns. The number of estimators (-3) follows the estimator batch
        # size, not the query, and is dynamic along with any other dimension.
        dims = (-3, *dynamic_dims) if dynamic_dims else ()

        # The compiled components.
        features = compile_features(**kwargs)
        compiled_models = {
            task: compile_component(model, **kwargs)
            for task, model in self.models.items()
        }
        transform_quantiles = compile_component(
            _transform_quantiles, **({"dynamic": True} | kwargs)
        )

        # The steps of predict that call them.
        models = {
            task: partial(_call_with_dynamic_dims, model, dims)
            for task, model in compiled_models.items()
        }
        output = partial(_transform_output_by_task, transform_quantiles)
        predict_with_steps = partial(
            self._predict, features=features, models=models, output=output
        )

        def predict(
            x: Tensor | TableTensor,  # [..., R, D]
            related_tables: RelatedTables | None = None,
            *,
            callbacks: Sequence[Callback] | None = None,
        ) -> TableTensor:
            # Compiled code assumes sizes of zero and one, and would compile
            # again for them.
            rows = x.size(-2)
            if rows == 0:
                return self.predict(x, related_tables, callbacks=callbacks)
            if rows == 1 and related_tables is None and not callbacks:
                # Two copies of the row, of which the first result is kept.
                # Related tables and callbacks would see the copy.
                x = torch.cat([x, x], dim=-2)
                return predict_with_steps(x, callbacks=callbacks)[..., :1, :]
            return predict_with_steps(x, related_tables, callbacks=callbacks)

        return predict

    def _load_from_pretrained(
        self,
        size: Literal["small", "medium", "large"],
        device: torch.device | str | None,
    ) -> KumoTabular:
        device = torch.get_default_device() if device is None else device

        for task, model in self.models.items():
            if task == Task.classification:
                filename = f"{size}/classifier.pt"
            else:
                assert task == Task.regression
                filename = f"{size}/regressor.pt"

            path = download_checkpoint(
                repo_id="nvidia/Kumo-Tabular",
                filename=filename,
                revision="v1.0.1",
                config_filename="config.json",
            )
            ckpt = torch.load(path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt, assign=True)

        return self

    def _forward(
        self,
        x_context: TableTensor | None,  # [..., R_context, D]
        y_context: TableTensor | None,  # [..., R_context, 1]
        x_query: TableTensor | None,  # [..., R_query, D]
        x_context_only: TableTensor | None,  # [..., R_context, D_only]
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        *,
        categorical_mask: Tensor,
        models: Mapping[TaskLike, Callable[..., Tensor]] | None = None,
        **kwargs: Any,
    ) -> TableTensor:  # [..., R_query, num_classes or 999]

        if x_query is None and x_context is not None:
            x = x_context.numerical
        elif x_context is None and x_query is not None:
            x = x_query.numerical
        else:
            assert x_context is not None
            assert x_query is not None
            x = torch.cat([x_context.numerical, x_query.numerical], dim=-2)

        classes: Tensor | None = None
        if y_context is not None and y_context.categorical.size(-1) > 0:
            y = y_context.categorical.code.squeeze(-1)
            classes = y_context.categorical.categories[0]
        elif y_context is not None and y_context.numerical.size(-1) > 0:
            y = y_context.numerical.squeeze(-1)
        else:
            assert cache is not None
            classes = cast("Tensor | None", cache["classes"])
            y = x.new_empty(
                (*x.size()[:-2], 0),
                dtype=torch.int64 if classes is not None else x.dtype,
            )

        categorical_mask = categorical_mask.expand(*x.size()[:-2], -1)
        models = self.models if models is None else models

        if classes is None:
            out = models[Task.regression](
                x=x,
                y=y,
                categorical_mask=categorical_mask,
                cache=cache,
            )
            return TableTensor(
                columns={Stype.numerical: _QUANTILE_COLUMNS},
                numerical=out,
            )

        out = self.ecoc(
            model=models[Task.classification],
            x=x,
            y=y,
            num_classes=len(classes),
            num_members=x.size(0) if x.dim() > 2 else 1,
            cache=cache,
            generator=generator,
            categorical_mask=categorical_mask,
        )
        if cache is not None and cache.is_replaying:
            columns = cast(tuple[str, ...], cache["class_columns"])
        else:
            columns = tuple(str(i) for i in classes.tolist())

        if cache is not None and cache.is_recording:
            cache["class_columns"] = columns

        return TableTensor(
            columns={"numerical": columns},
            numerical=out,
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self.size!r})"


class _KumoTabular(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_quantiles: int,
        cell_channels: int = 128,
        num_embedding_layers: int = 4,
        num_embedding_heads: int = 4,
        num_inducing_points: int = 128,
        group_size: int = 3,
        num_frequencies: int = 32,
        num_readout_tokens: int = 4,
        icl_channels: int = 512,
        num_icl_layers: int = 12,
        num_icl_heads: int = 8,
        num_icl_key_value_heads_for_query: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.row_embedding = RowEmbedding(
            num_classes=num_classes,
            channels=cell_channels,
            num_layers=num_embedding_layers,
            num_heads=num_embedding_heads,
            group_size=group_size,
            num_frequencies=num_frequencies,
            num_inducing_points=num_inducing_points,
            num_readout_tokens=num_readout_tokens,
            **factory_kwargs,
        )
        if cell_channels * num_readout_tokens != icl_channels:
            self.row_project = Linear(
                cell_channels * num_readout_tokens,
                icl_channels,
                **factory_kwargs,
            )
        else:
            self.row_project = Identity()
        self.icl_block = ICLBlock(
            num_classes=num_classes,
            out_channels=num_classes or num_quantiles,
            channels=icl_channels,
            num_layers=num_icl_layers,
            num_heads=num_icl_heads,
            num_key_value_heads_for_query=num_icl_key_value_heads_for_query,
            **factory_kwargs,
        )

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        *,
        cache: Cache | None = None,
    ) -> Tensor:  # [..., R_test, num_classes or num_quantiles]
        x = self.row_embedding(x, y, categorical_mask, cache=cache)
        x = self.row_project(x)
        return self.icl_block(x=x, y=y, cache=cache)

    def forward_train(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        *,
        num_columns: Tensor | None = None,  # [...]
        train_size: Tensor | None = None,  # [...], int32 lengths in padded y
    ) -> Tensor:  # [..., R or R_test, num_classes or num_quantiles]
        x = self.row_embedding(
            x=x,
            y=y,
            categorical_mask=categorical_mask,
            num_columns=num_columns,
            train_size=train_size,
        )
        x = self.row_project(x)
        return self.icl_block(x=x, y=y, train_size=train_size)


def _transform_output_by_task(
    transform_quantiles: Callable[..., TableTensor],
    recipe_execution: RecipeExecution,
    outs: Sequence[TableTensor],
    *,
    invert: bool,
) -> TableTensor:
    # The output step of compiled predict. Only the quantiles of regression
    # run compiled, by `transform_quantiles`. In classification, the compiled
    # code would depend on the classes, whose order each fit picks per
    # estimator. Callbacks may change the outputs of regression, which then
    # run uncompiled as well.
    if not invert or any(
        out.active_stypes != {Stype.numerical}
        or out.numerical_columns != _QUANTILE_COLUMNS
        for out in outs
    ):
        return _transform_output(recipe_execution, outs, invert=invert)
    # Plain tensors, not tables. The outputs of the estimators of one batch
    # are views of one tensor, and the compiled code would depend on that and
    # on where each view starts, so all but the first are copies.
    return transform_quantiles(
        recipe_execution,
        [
            out.numerical.clone()
            if out.numerical.storage_offset()
            else out.numerical
            for out in outs
        ],
    )


def _transform_quantiles(
    recipe_execution: RecipeExecution,
    outs: Sequence[Tensor],  # [..., R, 999]
) -> TableTensor:
    tables = [
        # The string, not `Stype.numerical`, which compiled code that builds
        # a table cannot refer to.
        TableTensor(columns={"numerical": _QUANTILE_COLUMNS}, numerical=out)
        for out in outs
    ]
    return _transform_output(recipe_execution, tables, invert=True)


def _call_with_dynamic_dims(
    model: Callable[..., Tensor],
    dynamic_dims: tuple[int, ...],
    x: Tensor,  # [..., R, C]
    y: Tensor,  # [..., R_context]
    categorical_mask: Tensor,  # [..., C]
    cache: Cache | None = None,
) -> Tensor:  # [..., R, *]
    batch = x.size()[:-2]
    categorical_mask = categorical_mask.expand(*batch, -1)
    if len(batch) > 1:
        # ECOC, for many classes, adds a batch dimension of its subtasks.
        # Merge it with the estimators into one, so that the model compiled
        # for `[E, R, D]` serves it as well.
        def flatten(tensor: Tensor) -> Tensor:
            if tensor.size()[: len(batch)] != batch:
                return tensor
            return tensor.reshape(batch.numel(), *tensor.size()[len(batch) :])

        x, categorical_mask = flatten(x), flatten(categorical_mask)
        # Detached, so that they are not views: compiled code depends on the
        # tensor that a view was made from.
        y = flatten(y).detach()
        if cache is not None:
            cache = cache._apply_tensor(lambda t: flatten(t).detach())
    # A copy, as compiled code depends on whether the mask is a view.
    categorical_mask = categorical_mask.clone()
    # Mark the dimensions whose size may change without compiling again:
    # those of the inputs, and those of the fitted cache that follow the
    # table, see `Cache._record`. Each call gets a new copy of the cache,
    # without marks, so every call marks it.
    _mark_dynamic(x, {-3: -3, -2: -2, -1: -1}, dynamic_dims)
    _mark_dynamic(y, {-3: -2}, dynamic_dims)
    _mark_dynamic(categorical_mask, {-3: -2, -1: -1}, dynamic_dims)
    if cache is not None:
        cache._mark_dynamic(dynamic_dims)
    out = model(x=x, y=y, categorical_mask=categorical_mask, cache=cache)
    return out.reshape(*batch, *out.size()[-2:])
