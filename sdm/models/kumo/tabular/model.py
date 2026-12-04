# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from functools import partial
from typing import Any, ClassVar, Literal, cast

import torch
from torch import Tensor
from torch.nn import Identity, Linear, ModuleDict

from sdm import Recipe, RelatedTables, Stype, TableTensor, Task, TaskLike
from sdm.cache import Cache, _mark_dynamic
from sdm.models import ECOC, ICLModel
from sdm.models._huggingface import download_checkpoint
from sdm.models.base.compile import compile_model
from sdm.models.kumo.tabular.icl import ICLBlock
from sdm.models.kumo.tabular.recipe import default_recipe
from sdm.models.kumo.tabular.row_embedding import RowEmbedding
from sdm.nn.attention_backend import AttentionBackend, _per_group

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
        attention_backend: The name of the attention backend of all
            attention layers. To list available attention backends, call
            ``AttentionBackend.list_registry()``. A mapping sets it per layer
            group, ``"icl"`` (in-context learning) or ``"row_embedding"``;
            groups left out use ``"torch"``, and unknown groups raise a
            :class:`ValueError`. A call that the backend can't run raises a
            :class:`RuntimeError`.
        device: The device for model parameters. If ``None``, uses PyTorch's
            default device.
        compile_predict: Whether
            :meth:`~sdm.models.ICLModel.predict` runs the model of each task
            compiled with :func:`torch.compile`, or the settings to compile it
            with. Only the model is compiled: it sees tensors only, not the
            names of the columns or of the classes, so later fits on other
            tables reuse it. The feature processors, the output step,
            :meth:`~sdm.models.ICLModel.fit`,
            :meth:`~sdm.models.ICLModel.forward` and predictions with
            gradients run uncompiled, and so do copies and loaded models, as
            compiling is a runtime choice. The setting
            ``"dynamic_dims"`` holds the dimensions of the query, ``[R, D]``,
            whose size may change without compiling again, by default
            ``(-2, -1)``: the rows, of the query and of the context, and the
            columns. With any dynamic dimension, the number of estimators of a
            batch is dynamic as well, except that a batch of one estimator
            compiles once more; ``()`` makes all sizes static. The other
            settings are passed to :func:`torch.compile`.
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
    attention_groups: ClassVar[tuple[str, ...]] = ("icl", "row_embedding")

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
        attention_backend: str | Mapping[str, str] = "torch",
        device: torch.device | str | None = None,
        compile_predict: bool | Mapping[str, Any] = False,
    ) -> None:
        super().__init__(task=task)
        self.size = size
        # Settings of `torch.compile` for the models in `predict`; `None`
        # compiles nothing.
        self._compile_kwargs: dict[str, Any] | None = None
        if compile_predict is True:
            self._compile_kwargs = {}
        elif compile_predict is not False:
            self._compile_kwargs = dict(compile_predict)
        # The compiled model of each task, built on the first prediction, see
        # `_forward`.
        self._compiled_models: dict[TaskLike, Callable[..., Tensor]] | None = (
            None
        )

        if Task.classification in self.tasks:
            self.ecoc = ECOC(max_classes=10)

        self.models: ModuleDict[TaskLike, torch.nn.Module] = ModuleDict()
        for task in self.tasks:
            self.models[task] = _KumoTabular(
                num_classes=10 if task == Task.classification else 0,
                num_quantiles=999 if task == Task.regression else 0,
                attention_backend=attention_backend,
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

    def _compile_models(
        self,
        dynamic_dims: tuple[Literal[-2, -1], ...] = (-2, -1),
        **kwargs: Any,
    ) -> dict[TaskLike, Callable[..., Tensor]]:
        # `dynamic_dims` are dimensions of the query, `[R, D]`. The model also
        # sees the estimators of a batch in front, `[E, R, D]`, whose number
        # is the estimator batch size, so it is dynamic whenever anything is.
        dims = (-3, *dynamic_dims) if dynamic_dims else ()
        return {
            task: partial(
                _call_compiled_model,
                model,
                compile_model(model, **kwargs),
                dims,
            )
            for task, model in self.models.items()
        }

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
            ckpt = {
                key.replace(".sdpa.query_scaling.", ".query_scaling."): value
                for key, value in ckpt.items()
            }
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
        # Predictions from a fitted cache without gradients run the compiled
        # models; fits, training and predictions with gradients run the models
        # as they are.
        models: Mapping[TaskLike, Callable[..., Tensor]] = self.models
        if (
            self._compile_kwargs is not None
            and cache is not None
            and cache.is_replaying
            and not torch.is_grad_enabled()
        ):
            if self._compiled_models is None:
                self._compiled_models = self._compile_models(
                    **self._compile_kwargs
                )
            models = self._compiled_models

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

    def __getstate__(self) -> dict[str, object]:
        # Like `torch.nn.Module.compile`, compiling is a runtime choice:
        # copies and loaded models predict uncompiled.
        state = super().__getstate__()
        state.pop("_compile_kwargs", None)
        state.pop("_compiled_models", None)
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        super().__setstate__(state)
        self._compile_kwargs = None
        self._compiled_models = None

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
        attention_backend: str
        | AttentionBackend
        | Mapping[str, str | AttentionBackend] = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        backend: dict[str, str | AttentionBackend] = _per_group(
            value=attention_backend,
            groups=KumoTabular.attention_groups,
            default="torch",
        )

        self.row_embedding = RowEmbedding(
            num_classes=num_classes,
            channels=cell_channels,
            num_layers=num_embedding_layers,
            num_heads=num_embedding_heads,
            group_size=group_size,
            num_frequencies=num_frequencies,
            num_inducing_points=num_inducing_points,
            num_readout_tokens=num_readout_tokens,
            attention_backend=backend["row_embedding"],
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
            attention_backend=backend["icl"],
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


def _call_compiled_model(
    model: Callable[..., Tensor],
    compiled_model: Callable[..., Tensor],
    dynamic_dims: tuple[int, ...],
    x: Tensor,  # [..., R, C]
    y: Tensor,  # [..., R_context]
    categorical_mask: Tensor,  # [..., C]
    cache: Cache | None = None,
) -> Tensor:  # [..., R, *]
    # Compiled code assumes sizes of zero and one: a query without rows runs
    # uncompiled, and a single row runs as two copies of it, as each row
    # attends to the context only.
    rows = x.size(-2)
    if rows == 0:
        return model(x=x, y=y, categorical_mask=categorical_mask, cache=cache)
    if rows == 1 and -2 in dynamic_dims:
        x = torch.cat([x, x], dim=-2)

    batch = x.size()[:-2]
    categorical_mask = categorical_mask.expand(*batch, -1)
    if len(batch) > 1:
        # ECOC adds a dimension of subtasks before the estimators. Merge them,
        # so that the model compiled for `[E, R, D]` serves it as well.
        def flatten(tensor: Tensor) -> Tensor:
            if tensor.size()[: len(batch)] == batch:
                tensor = tensor.flatten(0, len(batch) - 1)
            # Not a view, as compiled code depends on the tensor that a view
            # was made from.
            return tensor.detach()

        x, y, categorical_mask = map(flatten, (x, y, categorical_mask))
        if cache is not None:
            cache = cache._apply_tensor(flatten)
    # Compiled code guards strides and dispatch keys: ECOC expands the query
    # of a single estimator with zero strides, and the fitted mask is not an
    # inference tensor.
    x = x.contiguous()
    categorical_mask = categorical_mask.clone()
    _mark_dynamic(x, {-3: -3, -2: -2, -1: -1}, dynamic_dims)
    _mark_dynamic(y, {-3: -2}, dynamic_dims)
    _mark_dynamic(categorical_mask, {-3: -2, -1: -1}, dynamic_dims)
    if cache is not None:
        cache._mark_dynamic(dynamic_dims)
    out = compiled_model(
        x=x, y=y, categorical_mask=categorical_mask, cache=cache
    )
    return out.reshape(*batch, *out.size()[-2:])[..., :rows, :]
