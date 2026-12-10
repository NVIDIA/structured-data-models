# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from typing import Any, ClassVar, Literal, NamedTuple, cast

import torch
from torch import Tensor
from torch.nn import Identity, Linear, ModuleDict
from torch.nn.modules import module as torch_module

from sdm import Recipe, RelatedTables, Stype, TableTensor, Task, TaskLike
from sdm.cache import Cache, Float8PerHeadPacked, KVCacheEntry
from sdm.models import ECOC, Callback, CompilationConfig, ICLModel
from sdm.models._huggingface import download_checkpoint
from sdm.models.kumo.tabular._layer_staging import (
    can_stage_layers,
    stage_layers,
)
from sdm.models.kumo.tabular.icl import ICLBlock
from sdm.models.kumo.tabular.recipe import default_recipe
from sdm.models.kumo.tabular.row_embedding import RowEmbedding
from sdm.nn.attention import SDPA
from sdm.nn.attention_backend import (
    AttentionBackend,
    FlashAttention3Backend,
    FP8AttentionBackend,
    FP8DynamicAttentionBackend,
    SageAttentionBackend,
    TorchAttentionBackend,
    _per_group,
)
from sdm.processing.execution import RecipeExecution
from sdm.tensor.table import TableSchema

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
_LAYER_STAGING_MIN_CONTEXT = 65_536
_BUILTIN_ATTENTION_BACKENDS = {
    FlashAttention3Backend,
    FP8AttentionBackend,
    FP8DynamicAttentionBackend,
    SageAttentionBackend,
    TorchAttentionBackend,
}


class _LayerStagedBatch(NamedTuple):
    model: _KumoTabular
    schema: TableSchema
    num_classes: int
    columns: tuple[str, ...]
    embedding_cache: Cache
    cache_format: Float8PerHeadPacked
    entries: list[KVCacheEntry]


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
        attention_backend: The backend or its name for all attention layers.
            The backend also selects the storage format for fitted keys and
            values. To list available backend names, call
            ``AttentionBackend.list_registry()``. A mapping sets it per layer
            group, ``"icl"`` (in-context learning) or ``"row_embedding"``;
            groups left out use ``"torch"``, and unknown groups raise a
            :class:`ValueError`. A call that the backend can't run raises a
            :class:`RuntimeError`.
        device: The device for model parameters. If ``None``, uses PyTorch's
            default device.
        compilation_config: The settings to compile the model of each task
            with. If ``None``, nothing is compiled. Experimental, see
            :class:`~sdm.models.CompilationConfig`.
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
        attention_backend: str
        | AttentionBackend
        | Mapping[str, str | AttentionBackend] = "torch",
        device: torch.device | str | None = None,
        compilation_config: CompilationConfig | None = None,
    ) -> None:
        super().__init__(task=task, compilation_config=compilation_config)
        self.size = size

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

    def predict(
        self,
        x: Tensor | TableTensor,
        related_tables: RelatedTables | None = None,
        *,
        callbacks: Sequence[Callback] | None = None,
        query_batch_size: int | None = None,
    ) -> TableTensor:
        r"""Predict query rows, optionally splitting them into smaller batches.

        With the default recipe and CPU-offloaded estimator caches, adjacent
        query batches can share the same cache transfer on CUDA.
        Accessing the fitted recipe keeps each query batch independent, so
        callers can customize the processing steps.

        Args:
            x: Query features with shape ``[..., R, D]``.
            related_tables: Related context passed to the underlying model.
            callbacks: Callbacks applied to each model call.
            query_batch_size: Maximum query rows in a batch, or ``None`` to
                predict all rows together.

        Returns:
            Predictions for all query rows in their original order.
        """
        predict = super().predict
        if query_batch_size is None:
            return predict(x, related_tables, callbacks=callbacks)
        if query_batch_size <= 0:
            raise ValueError("'query_batch_size' must be positive")
        if x.size(-2) <= query_batch_size:
            return predict(x, related_tables, callbacks=callbacks)

        chunks = x.split(query_batch_size, dim=-2)
        requires_grad = (
            x.numerical if isinstance(x, TableTensor) else x
        ).requires_grad
        # Bound the query rows prepared together during each cache transfer.
        window = min(8, 1024 // query_batch_size)
        if (
            window <= 1
            or self.training
            or not self._can_reuse_query_cache()
            or x.device.type != "cuda"
            or related_tables is not None
            or callbacks
            or requires_grad
            or type(self) is not KumoTabular
            or "_forward" in vars(self)
            or type(x) not in (Tensor, TableTensor)
            or torch.compiler.is_compiling()
            or torch._C._len_torch_dispatch_stack()
            or torch._C._dispatch_tls_is_dispatch_key_included(
                torch._C.DispatchKey.PreDispatch
            )
            or torch._C._is_torch_function_mode_enabled()
            or torch_module._global_forward_pre_hooks
            or torch_module._global_forward_hooks
            or any(
                module.training
                or "forward" in vars(module)
                or module._forward_pre_hooks
                or module._forward_hooks
                or (
                    isinstance(module, SDPA)
                    and (
                        type(module.backend) not in _BUILTIN_ATTENTION_BACKENDS
                        or "forward" in vars(module.backend)
                        or "supports" in vars(module.backend)
                    )
                )
                for module in self.modules()
            )
        ):
            results = [
                predict(chunk, related_tables, callbacks=callbacks)
                for chunk in chunks
            ]
        else:
            staging = self._layer_staging_plan(x.device)
            predict_window = (
                self._predict_window
                if staging is None
                else partial(self._predict_layerwise_window, staging=staging)
            )
            results = [
                result
                for start in range(0, len(chunks), window)
                for result in predict_window(chunks[start : start + window])
            ]
        return cast(
            TableTensor, torch.cat(cast(list[Tensor], results), dim=-2)
        )

    def _layer_staging_plan(
        self, device: torch.device
    ) -> tuple[RecipeExecution, list[_LayerStagedBatch]] | None:
        cache = self._cache
        if (
            cache is None
            or self._compilation_config is not None
            or torch.cuda.get_device_capability(device)
            not in {(10, 3), (10, 7)}
        ):
            return None
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return None

        plan: list[_LayerStagedBatch] = []
        for i in range(cast(int, cache["num_batches"])):
            batch = cast(Cache, cache[i])
            schemas = cast(tuple[TableSchema, ...], batch["x_schemas"])
            classes = cast(Tensor | None, batch["classes"])
            task = Task.regression if classes is None else Task.classification
            num_classes = 0 if classes is None else classes.numel()
            model = self.models[task]
            cache_format = batch.kv_cache_format.get("icl")
            if (
                len(schemas) != 1
                or batch["related_tables_schema"] is not None
                or (
                    classes is not None
                    and (
                        not _has_default_forward(self.ecoc, ECOC)
                        or not 0 < num_classes <= self.ecoc.max_classes
                    )
                )
                or not _has_default_forward(model, _KumoTabular)
                or not _has_default_forward(model.icl_block, ICLBlock)
                or type(cache_format) is not Float8PerHeadPacked
            ):
                return None

            keys = tuple(
                f"icl_block.layer{i}"
                for i in range(len(model.icl_block.layers))
            )
            entries = [cast(KVCacheEntry, batch[key]) for key in keys]
            if (
                not can_stage_layers(entries)
                or entries[0].key.size(-3) < _LAYER_STAGING_MIN_CONTEXT
            ):
                return None
            embedding_cache = Cache(
                {
                    key: value
                    for key, value in batch.items()
                    if key not in keys
                },
                kv_cache_format=batch.kv_cache_format,
            ).freeze()
            columns = (
                _QUANTILE_COLUMNS
                if classes is None
                else cast(tuple[str, ...], batch["class_columns"])
            )
            plan.append(
                _LayerStagedBatch(
                    model,
                    schemas[0],
                    num_classes,
                    columns,
                    embedding_cache,
                    cache_format,
                    entries,
                )
            )
        return cast(RecipeExecution, cache["recipe_execution"]), plan

    @torch.inference_mode()
    def _predict_layerwise_window(
        self,
        chunks: Sequence[Tensor | TableTensor],
        staging: tuple[RecipeExecution, list[_LayerStagedBatch]],
    ) -> list[TableTensor]:
        device = chunks[0].device
        recipe, plan = staging
        with torch.amp.autocast(device.type, enabled=False):
            queries = [recipe.transform(chunk, None) for chunk in chunks]

        outs: list[list[TableTensor]] = [[] for _ in chunks]
        for i, batch in enumerate(plan):
            with self._prefetch(
                items=[batch.embedding_cache], device=device
            ) as caches:
                staged_cache = next(iter(caches))
                parts = [
                    self._prepare_query(query[i], batch.schema, None, ()).x
                    for query in queries
                ]
                encoded = []
                for part in parts:
                    x = part.numerical
                    y = x.new_empty(
                        (*x.shape[:-2], 0),
                        dtype=torch.int64 if batch.num_classes else x.dtype,
                    )
                    mask = cast(
                        Tensor, staged_cache["categorical_mask"]
                    ).expand(*x.shape[:-2], -1)
                    encoded.append(
                        batch.model._embed_rows(x, y, mask, staged_cache)
                    )

            with stage_layers(
                batch.entries, device, self._transfer_stream(device)
            ) as layers:
                values = batch.model.icl_block._replay_queries(
                    encoded, layers, batch.cache_format
                )
            for part, value, out in zip(parts, values, outs, strict=True):
                if batch.num_classes:
                    value = value[..., : batch.num_classes]
                out.append(
                    TableTensor(
                        columns={Stype.numerical: batch.columns},
                        numerical=value.to(part.dtype),
                    )
                )

        with torch.amp.autocast(device.type, enabled=False):
            if not plan[0].num_classes:
                outs = [
                    list(recipe.inverse_transform_target(out)) for out in outs
                ]
            return [recipe.transform_output(out) for out in outs]

    def default_recipe(self) -> Recipe:
        r"""
        .. warning::
            Each estimator uses at most 500 columns. For wide tables, some
            columns may remain unused across the ensemble.
            Use at least ``ceil(num_columns / 500)`` estimators to make full
            coverage possible.
        """  # noqa: D212
        return default_recipe()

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
        models = self._models_to_run(cache)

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


def _has_default_forward(
    module: torch.nn.Module, expected: type[torch.nn.Module]
) -> bool:
    # Layer staging bypasses these forward calls to replay each layer once.
    return (
        type(module) is expected
        and getattr(module.forward, "__func__", None) is expected.forward
        and module._compiled_call_impl is None
    )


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
        x = self._embed_rows(x, y, categorical_mask, cache)
        return self.icl_block(x=x, y=y, cache=cache)

    def _embed_rows(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        cache: Cache | None,
    ) -> Tensor:
        return self.row_project(
            self.row_embedding(x, y, categorical_mask, cache=cache)
        )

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
