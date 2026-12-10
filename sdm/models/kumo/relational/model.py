# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import Any, ClassVar, cast

import torch
from torch import Tensor
from torch.nn import ModuleDict
from torch.nn.modules import module as torch_module
from typing_extensions import override

from sdm import (
    NaT,
    RelatedTables,
    Relationship,
    Stype,
    TableTensor,
    Task,
    TaskLike,
)
from sdm._memory import split_size
from sdm.cache import Cache
from sdm.models import Callback, CompilationConfig, ICLModel
from sdm.models._huggingface import download_checkpoint
from sdm.models.base.compile import _call_compiled_model, compile_model
from sdm.models.kumo.relational.invariant_gnn import InvariantGNN
from sdm.models.kumo.relational.recipe import default_recipe
from sdm.models.kumo.relational.task import (
    TaskGraph,
    _call_graphs,
    _GraphReuse,
)
from sdm.models.tabiclv2.block import TabICLv2TransformerBlock
from sdm.models.tabiclv2.icl import ICLBlock
from sdm.models.tabiclv2.row_embedding import RowEmbedding
from sdm.processing import Recipe, Standardize


class KumoRelational(ICLModel):
    r"""An adapted version of the relational foundation model
    from the `"KumoRFM-2: Scaling Foundation Models for Relational Learning"
    <https://arxiv.org/abs/2604.12596>`_ paper.

    .. figure:: /images/kumo_relational_light.svg
        :figclass: light-only
        :width: 100%

    .. figure:: /images/kumo_relational_dark.svg
        :figclass: dark-only
        :width: 100%

    :class:`KumoRelational` extends the in-context learning structure of
    tabular foundation models from single tables to relational, multi-table
    inputs.
    It processes task rows together with one or more related tables, avoiding
    manual flattening of relational data into a single table.

    This implementation follows the high-level KumoRFM-2 architecture.
    It consists of three stages:

    * **Intra-table row embeddings:** Each related table is embedded
      independently with a :class:`TabICLv2`-style row embedding stack.
      Target information is injected by distributing context targets over the
      relational graph.
    * **Inter-table message passing:** A schema-agnostic GNN exchanges the row
      embeddings along pre-defined relationships for ``num_hops`` rounds,
      before it reads out the rows linked to the task table.
    * **In-context learning over samples:** The readout embeddings for context
      and query task rows are processed by a :class:`TabICLv2`-style
      dataset-level ICL block.
      Context rows carry target information, while query rows attend to the
      labeled context to produce class logits or regression quantiles.

    .. testcode::

        from sdm import RelatedTables, TableTensor
        from sdm.models import KumoRelational

        task_table = TableTensor.from_columns(
            {"user_id": [0, 1, 2, 3], "churn": [True, False, True, False]},
            stypes={"user_id": "id", "churn": "categorical"},
            device="cuda",
        )

        related_tables = RelatedTables(
            tables={
                "users": TableTensor.from_columns(
                    {"user_id": [0, 1, 2, 3], "age": [42, 23, 31, 26]},
                    stypes={"user_id": "id", "age": "numerical"},
                    device="cuda",
                ),
                "orders": TableTensor.from_columns(
                    {
                        "user_id": [0, 0, 1, 3, 3, 3],
                        "amount": [9.99, 4.99, 12.99, 7.99, 3.99, 5.99],
                    },
                    stypes={"user_id": "id", "amount": "numerical"},
                    device="cuda",
                ),
            },
            relationships=[{
                "left_table": "orders",
                "left_columns": "user_id",
                "right_table": "users",
                "right_columns": "user_id",
            }],
            task_links=[{
                "task_columns": "user_id",
                "table": "users",
                "table_columns": "user_id",
            }],
        )

        x_context = task_table[:2].drop_columns("churn")
        y_context = task_table[:2, "churn"]
        x_query = task_table[2:].drop_columns("churn")

        related_context_tables = related_tables.replace_tables({
            "users": related_tables.tables["users"][:2],
            "orders": related_tables.tables["orders"][:3],
        })
        related_query_tables = related_tables.replace_tables({
            "users": related_tables.tables["users"][2:],
            "orders": related_tables.tables["orders"][3:],
        })

        model = KumoRelational(device="cuda")

        # Default in-context learning forward pass:
        out = model(
            x_context=x_context,
            y_context=y_context,
            x_query=x_query,
            related_context_tables=related_context_tables,
            related_query_tables=related_query_tables,
            num_hops=1,
        )

        # Fit+Predict forward pass via key/value caching:
        model.fit(x_context, y_context, related_context_tables, num_hops=1)
        out = model.predict(x_query, related_query_tables)

    Args:
        task: The tasks to initialize. If ``None``, all tasks supported by this
            model are initialized.
        pretrained: Whether to load the pretrained checkpoint.
        device: The device.
        compilation_config: The settings to compile the tensor steps of the
            model of each task with. If ``None``, nothing is compiled.
            Experimental, see :class:`~sdm.models.CompilationConfig`. The row
            embedding, a hop of the graph neural network and the in-context
            learning block are compiled; they see neither the tables nor the
            number of hops, so later fits on other schemas reuse them.
            ``dynamic_dims`` refers to the rows and columns of each table.
            Hierarchical classification runs uncompiled.

    Additional Forward Parameters:
        num_hops (int | None): The number of relational
            message-passing hops. If ``None``, will be automatically inferred
            from the context. (default: ``None``)
    """

    supported_feature_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical, Stype.datetime}
    )
    supported_target_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical, Stype.categorical}
    )
    supports_multi_target: ClassVar[bool] = False
    supports_context_only_columns: ClassVar[bool] = False
    supports_related_tables: ClassVar[bool] = True
    attention_groups: ClassVar[tuple[str, ...]] = ("icl", "row_embedding")

    paper: ClassVar[str] = "https://arxiv.org/abs/2604.12596"
    source: ClassVar[str] = (
        "https://github.com/NVIDIA/structured-data-models/tree/main/sdm/models/kumo/relational"
    )
    release_date: ClassVar[str] = "2026-04-14"
    parameter_count: ClassVar[str] = "29.93M-30.94M"
    code_license: ClassVar[tuple[str, str]] = (
        "Apache-2.0",
        "https://github.com/NVIDIA/structured-data-models/blob/main/LICENSE",
    )
    weights_license: ClassVar[tuple[str, str]] = (
        "OpenMDW-1.1, with BSD-3-Clause notice",
        "https://huggingface.co/nvidia/Kumo-Relational/blob/main/LICENSE",
    )
    metadata: ClassVar[Mapping[str, str]] = {
        "Classification Output": (
            "Class probabilities; hierarchical classification "
            "for more than 10 classes"
        ),
        "Regression Output": (
            '999 quantiles named ``"q001"`` through ``"q999"``'
        ),
        "Missing Values": "Mean imputation in the default recipe",
        "Pretraining Scope": "Up to 10,000 examples",
    }

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = None,
        pretrained: bool = True,
        device: torch.device | str | None = None,
        compilation_config: CompilationConfig | None = None,
    ) -> None:
        super().__init__(task=task, compilation_config=compilation_config)

        self.models: ModuleDict[TaskLike, torch.nn.Module] = ModuleDict()
        for task in self.tasks:
            self.models[task] = _KumoRelational(
                num_classes=10 if task == Task.classification else 0,
                num_quantiles=999 if task == Task.regression else 0,
                norm_bias=task == Task.classification,
                device="meta" if pretrained else device,
            )

        if pretrained:
            self._load_from_pretrained(device=device)

        self.eval()

    @override
    def fit(
        self,
        x: Tensor | TableTensor,
        y: Tensor | TableTensor,
        related_tables: RelatedTables | None = None,
        *,
        recipe: Recipe | None = None,
        num_estimators: int | None = None,
        context_only_columns: Sequence[str] | None = None,
        estimator_batch_size: int | None = 1,
        callbacks: Sequence[Callback] | None = None,
        generator: torch.Generator | None = None,
        kv_cache_format: str | Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        r""":meta private:"""  # noqa: D415
        shared = num_estimators != 1 and (
            num_estimators is not None or x.ndim > 2
        )
        token = _call_graphs.set(
            _GraphReuse()
            if shared and not callbacks and self._can_reuse_graphs()
            else None
        )
        try:
            super().fit(
                x=x,
                y=y,
                related_tables=related_tables,
                recipe=recipe,
                num_estimators=num_estimators,
                context_only_columns=context_only_columns,
                estimator_batch_size=estimator_batch_size,
                callbacks=callbacks,
                generator=generator,
                kv_cache_format=kv_cache_format,
                **kwargs,
            )
        finally:
            _call_graphs.reset(token)

    @override
    def predict(
        self,
        x: Tensor | TableTensor,
        related_tables: RelatedTables | None = None,
        *,
        callbacks: Sequence[Callback] | None = None,
    ) -> TableTensor:
        r""":meta private:"""  # noqa: D415
        # Recipes can change features without changing the graph keys.
        # Reuse graph topology only within this prediction and only when
        # callbacks, custom forwards, hooks and dispatch modes cannot mutate
        # keys between members.
        shared = self._cache is not None and self._cache["num_batches"] != 1
        token = _call_graphs.set(
            _GraphReuse()
            if shared and not callbacks and self._can_reuse_graphs()
            else None
        )
        try:
            return super().predict(x, related_tables, callbacks=callbacks)
        finally:
            _call_graphs.reset(token)

    def _can_reuse_graphs(self) -> bool:
        return not (
            type(self) is not KumoRelational
            or "_forward" in vars(self)
            or any(
                type(model) is not _KumoRelational
                or type(model.gnn) is not InvariantGNN
                or "hop" in vars(model.gnn)
                for model in self.models.values()
            )
            or torch._C._len_torch_dispatch_stack()
            or torch._C._dispatch_tls_is_dispatch_key_included(
                torch._C.DispatchKey.PreDispatch
            )
            or torch._C._is_torch_function_mode_enabled()
            or torch_module._global_forward_pre_hooks
            or torch_module._global_forward_hooks
            or any(
                "forward" in vars(module)
                or module._forward_pre_hooks
                or module._forward_hooks
                for module in self.modules()
            )
        )

    def _load_from_pretrained(
        self,
        device: torch.device | str | None,
    ) -> KumoRelational:
        device = torch.get_default_device() if device is None else device

        for task, model in self.models.items():
            if task == Task.classification:
                filename = "classifier.pt"
            else:
                assert task == Task.regression
                filename = "regressor.pt"

            path = download_checkpoint(
                repo_id="nvidia/Kumo-Relational",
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
        **kwargs: Any,
    ) -> TableTensor:  # [..., R_query, *]

        classes: Tensor | None = None
        if y_context is not None and y_context.categorical.size(-1) > 0:
            classes = y_context.categorical.categories[0]
        elif cache is not None:
            classes = cast(Tensor | None, cache["classes"])

        task = Task.classification if classes is not None else Task.regression
        models = self._models_to_run(cache)
        out = models[task](
            x_context=x_context,
            y_context=y_context,
            x_query=x_query,
            related_context_tables=related_context_tables,
            related_query_tables=related_query_tables,
            cache=cache,
            generator=generator,
            num_hops=kwargs.get("num_hops"),
        )

        if classes is None:
            return TableTensor(
                columns={
                    Stype.numerical: [f"q{i:03d}" for i in range(1, 1000)]
                },
                numerical=out,
            )

        return TableTensor(
            columns={Stype.numerical: [str(i) for i in classes.tolist()]},
            numerical=out[..., : len(classes)],
        )

    def default_recipe(self) -> Recipe:
        r""":meta private:"""  # noqa: D415
        return default_recipe()

    def _compile_models(
        self,
        dynamic_dims: tuple[int, ...] = (-2, -1),
        **kwargs: Any,
    ) -> dict[TaskLike, Callable[..., Tensor]]:
        return {
            task: partial(
                model,
                compiled=_compile_steps(
                    cast(_KumoRelational, model), dynamic_dims, **kwargs
                ),
            )
            for task, model in self.models.items()
        }


class _KumoRelational(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_quantiles: int,
        channels: int = 128,
        num_embedding_layers: int = 3,
        num_embedding_heads: int = 8,
        num_inducing_points: int = 128,
        group_size: int = 3,
        num_readout_tokens: int = 4,
        num_icl_layers: int = 12,
        num_icl_heads: int = 8,
        norm_bias: bool = True,
        max_train_size: int = 20_000,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.max_train_size = max_train_size

        self.row_embedding = RowEmbedding(
            num_classes=num_classes,
            channels=channels,
            num_layers=num_embedding_layers,
            num_heads=num_embedding_heads,
            group_size=group_size,
            num_inducing_points=num_inducing_points,
            num_readout_tokens=num_readout_tokens,
            norm_bias=norm_bias,
            **factory_kwargs,
        )
        self.gnn = InvariantGNN(
            channels=num_readout_tokens * channels,
            **factory_kwargs,
        )
        self.icl_block = ICLBlock(
            num_classes=num_classes,
            out_channels=num_classes or num_quantiles,
            channels=num_readout_tokens * channels,
            num_layers=num_icl_layers,
            num_heads=num_icl_heads,
            norm_bias=norm_bias,
            temperature=0.9,
            **factory_kwargs,
        )

    def forward(
        self,
        x_context: TableTensor | None,  # [..., R_context, D]
        y_context: TableTensor | None,  # [..., R_context, 1]
        x_query: TableTensor | None,  # [..., R_query, D]
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        *,
        cache: Cache | None = None,
        generator: torch.Generator | None = None,
        num_hops: int | None = None,
        compiled: Mapping[str, Callable[..., Tensor]] | None = None,
    ) -> Tensor:  # [..., R_query, *]

        num_classes: int | None = None  # Extract `y` as tensor:
        if y_context is not None and y_context.categorical.code.size(-1) > 0:
            y = y_context.categorical.code.squeeze(-1)
            num_classes = len(y_context.categorical.categories[0])
        elif y_context is not None and y_context.numerical.size(-1) > 0:
            y = y_context.numerical.squeeze(-1)
        else:
            assert cache is not None
            if isinstance(cache["classes"], Tensor):
                num_classes = len(cache["classes"])
            y = torch.empty(
                (0,),  # NOTE Guaranteed to be 1D for now.
                dtype=torch.float32 if num_classes is None else torch.int64,
                device=next(self.parameters()).device,
            )
        if (
            num_classes is not None
            and num_classes > self.icl_block.num_classes
        ):
            compiled = None  # Hierarchical classification runs uncompiled.

        context: TaskGraph | None = None
        if x_context is not None:
            if related_context_tables is None:
                raise ValueError(
                    f"{self.__class__.__name__!r} requires related tables"
                )
            context = TaskGraph._for_input(
                x=x_context,
                related_tables=related_context_tables,
                num_hops=num_hops,
            )
            if cache is not None and cache.is_recording:
                cache["relationships"] = context.related_tables.relationships
                cache["num_hops"] = context.num_hops

        query: TaskGraph | None = None
        if x_query is not None:
            if related_query_tables is None:
                raise ValueError(
                    f"{self.__class__.__name__!r} requires related tables"
                )
            if context is not None:
                relationships = context.related_tables.relationships
                num_hops = context.num_hops
            else:
                assert cache is not None
                assert cache.is_replaying
                relationships = cast(
                    Sequence[Relationship], cache["relationships"]
                )
                num_hops = cast(int, cache["num_hops"])
            query = TaskGraph._for_input(
                x=x_query,
                related_tables=RelatedTables(
                    tables=related_query_tables.tables,
                    relationships=relationships,
                    task_links=related_query_tables.task_links,
                ),
                num_hops=num_hops,
            )

        # TODO Inject random heterogeneous GNN.

        # Reason within each Table ############################################
        if context is not None:
            table_names = list(context.related_tables.tables)
            readout_table = context.readout_table
        else:
            assert query is not None
            table_names = list(query.related_tables.tables)
            readout_table = query.readout_table

        xs_context: dict[str, Tensor] = {}
        xs_query: dict[str, Tensor] = {}
        for name in table_names:
            standardizer = Standardize()  # Relative time standardization.
            x_context_i = context_task_row_i = None
            if context is not None:
                assert x_context is not None
                x_context_i = context.related_tables.tables[name].numerical
                context_task_row_i = context.task_row_by_table[name]
                if name == readout_table:  # Inject task features:
                    x_context_i = self._inject_task(
                        x=x_context_i,
                        task=x_context.numerical,
                        readout_index=context.readout_index,
                    )
                if cache is not None and cache.is_recording:
                    cache[f"table_{name}.standardizer"] = standardizer
                rel_time_i = self._get_rel_time(  # Inject relative time:
                    datetime=context.related_tables.tables[name].datetime,
                    seed_datetime=x_context.datetime,
                    task_row=context_task_row_i,
                    standardizer=standardizer,
                )
                if rel_time_i is not None:
                    rel_time_i = rel_time_i.to(x_context_i.dtype)
                    x_context_i = torch.cat([x_context_i, rel_time_i], dim=-1)

            x_query_i = None
            if query is not None and name in query.related_tables.tables:
                assert x_query is not None
                x_query_i = query.related_tables.tables[name].numerical
                query_task_row_i = query.task_row_by_table[name]
                if name == readout_table:  # Inject task features:
                    x_query_i = self._inject_task(
                        x=x_query_i,
                        task=x_query.numerical,
                        readout_index=query.readout_index,
                    )
                rel_time_i = self._get_rel_time(  # Inject relative time:
                    datetime=query.related_tables.tables[name].datetime,
                    seed_datetime=x_query.datetime,
                    task_row=query_task_row_i,
                    standardizer=cast(
                        Standardize, cache[f"table_{name}.standardizer"]
                    )
                    if cache is not None and cache.is_replaying
                    else standardizer,
                )
                if rel_time_i is not None:
                    rel_time_i = rel_time_i.to(x_query_i.dtype)
                    x_query_i = torch.cat([x_query_i, rel_time_i], dim=-1)

            xs_context[name], xs_query[name] = self._embed_table(
                x_context=x_context_i,
                x_query=x_query_i,
                y=y,
                task_row=context_task_row_i,
                num_classes=num_classes,
                cache_key=f"table_{name}",
                cache=cache,
                generator=generator,
                compiled=compiled,
            )

        if context is None:  # Release empty views:
            xs_context.clear()
        if query is None:
            xs_query.clear()

        # Inter-Message Passing ###############################################
        gnn_cache = cache or Cache()
        if context is not None:
            x_context: Tensor = torch.cat(
                [xs_context[name] for name in context.related_tables.tables],
                dim=-2,
            )
            del xs_context
            x_context = self.gnn(
                x=x_context,
                graph=context.graph,
                readout_table=context.readout_table,
                readout_index=context.readout_index,
                num_hops=context.num_hops,
                cache=gnn_cache,
                generator=generator,
            )

        if query is not None:
            x_query: Tensor = torch.cat(
                [xs_query[name] for name in query.related_tables.tables],
                dim=-2,
            )
            del xs_query
            x_query = self.gnn(
                x=x_query,
                graph=query.graph,
                readout_table=query.readout_table,
                readout_index=query.readout_index,
                num_hops=query.num_hops,
                cache=gnn_cache.freeze() if cache is None else cache,
                hop=None if compiled is None else compiled["hop"],
            )

        # Reason across Tables ################################################
        if x_query is None and x_context is not None:
            x = x_context
        elif x_context is None and x_query is not None:
            x = x_query
        else:
            assert x_context is not None
            assert x_query is not None
            x = torch.cat([x_context, x_query], dim=-2)
            del x_context, x_query
        if compiled is not None:
            return compiled["icl_block"](x=x, y=y, cache=cache)
        return self.icl_block(
            x=x,
            y=y,
            num_classes=num_classes,
            cache=cache,
        )

    def _embed_table(
        self,
        x_context: Tensor | None,
        x_query: Tensor | None,
        y: Tensor,
        task_row: Tensor | None,
        num_classes: int | None,
        cache_key: str,
        cache: Cache | None,
        generator: torch.Generator | None,
        compiled: Mapping[str, Callable[..., Tensor]] | None,
    ) -> tuple[Tensor, Tensor]:
        # Embed context and query rows jointly per table. Targets are injected
        # by distributing them to related tables via task-row assignment:
        _cache: Cache | None = None
        if cache is not None and cache.is_recording:
            _cache = Cache()
        elif cache is not None:
            _cache = cast(Cache, cache[cache_key])

        train_mask: Tensor | None = None
        if x_context is not None:
            assert task_row is not None
            x = x_context
            train_mask = task_row >= 0
            valid_task_row = task_row[train_mask]  # Unavoidable device sync.
            y = y[valid_task_row]
            if valid_task_row.numel() == task_row.numel():
                train_mask = None
            if x_query is not None:
                x = torch.cat([x, x_query], dim=-2)
                if train_mask is not None:
                    test_mask = train_mask.new_zeros(x_query.size(-2))
                    train_mask = torch.cat([train_mask, test_mask])
        else:
            assert x_query is not None
            x = x_query

        if compiled is not None:
            x = compiled["row_embedding"](x=x, y=y, cache=_cache)
        else:
            x = self.row_embedding(
                x=x,
                y=y,
                train_mask=train_mask,
                max_keys=self.max_train_size,
                num_classes=num_classes,
                cache=_cache,
                generator=generator,
            )

        if cache is not None and cache.is_recording:
            cache[cache_key] = cast(Cache, _cache)

        sections = [
            x_context.size(-2) if x_context is not None else 0,
            x_query.size(-2) if x_query is not None else 0,
        ]
        return x.split(sections, dim=-2)

    def _inject_task(
        self,
        x: Tensor,
        task: Tensor,
        readout_index: Tensor,
    ) -> Tensor:

        if task.size(-1) == 0:
            return x

        x = torch.cat(
            [x, x.new_zeros(*x.size()[:-1], task.size(-1))],
            dim=-1,
        )
        x[..., readout_index, -task.size(-1) :] = task
        return x

    def _get_rel_time(
        self,
        datetime: Tensor,
        seed_datetime: Tensor,
        task_row: Tensor,
        standardizer: Standardize,
    ) -> Tensor | None:

        if datetime.size(-1) == 0 or seed_datetime.size(-1) == 0:
            return None

        seed_datetime = seed_datetime[task_row]

        na_mask = (task_row < 0).unsqueeze(-1) | (seed_datetime == NaT)
        na_mask = na_mask.unsqueeze(-2) | (datetime == NaT).unsqueeze(-1)
        na_mask = na_mask.flatten(-2)

        rel_time = seed_datetime.unsqueeze(-2) - datetime.unsqueeze(-1)
        rel_time = rel_time.flatten(-2) / (24 * 60 * 60 * 1_000_000)
        rel_time = rel_time.sign() * rel_time.abs().log1p()

        if not standardizer.is_fitted:
            rel_time[na_mask] = float("NaN")
            rel_time = torch.where(
                na_mask,
                rel_time.nanmean(dim=-2, keepdim=True).nan_to_num(0.0),
                rel_time,
            )
            rel_time = standardizer.fit_transform(
                TableTensor.from_tensor(rel_time)
            ).numerical
        else:
            rel_time = standardizer.transform(
                TableTensor.from_tensor(rel_time)
            ).numerical
            rel_time[na_mask] = 0.0

        return rel_time


def _compile_steps(
    model: _KumoRelational,
    dynamic_dims: tuple[int, ...],
    **kwargs: Any,
) -> dict[str, Callable[..., Tensor]]:
    # Predictions from a fitted cache need neither a train mask, a limit of
    # keys, a generator nor the number of classes.
    row_embedding = compile_model(model.row_embedding, **kwargs)
    hop = compile_model(model.gnn.hop, **kwargs)

    def call_row_embedding(
        x: Tensor,  # [R, C]
        y: Tensor,  # [0]
        cache: Cache,
    ) -> Tensor:  # [R, K * D]
        # Rows of the query are independent of each other: chunks of rows,
        # whose size compiled code cannot choose, bound the memory.
        layer = cast(
            TabICLv2TransformerBlock, model.row_embedding.row_layers[0]
        )
        item_bytes = layer.peak_bytes_per_example(
            element_size=torch.get_autocast_dtype(x.device.type).itemsize
            if torch.is_autocast_enabled(x.device.type)
            else x.element_size(),
            query_length=model.row_embedding.readout_token.size(-2)
            + x.size(-1),
        )
        outs = [
            _call_compiled_model(
                model.row_embedding,
                row_embedding,
                dynamic_dims,
                chunk,
                y,
                cache,
            )
            for chunk in x.split(split_size(x.size(-2), item_bytes, x.device))
        ]
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-2)

    def call_hop(*args: Tensor) -> Tensor:
        # The nodes, edges and edge types, first in each input, follow the
        # rows of the tables.
        if -2 in dynamic_dims:
            for tensor in args:
                torch._dynamo.maybe_mark_dynamic(tensor, 0)
        return hop(*args)

    return {
        "row_embedding": call_row_embedding,
        "hop": call_hop,
        # The columns of the tables do not reach the embeddings, `[R, D]`.
        "icl_block": partial(
            _call_compiled_model,
            model.icl_block,
            compile_model(model.icl_block, **kwargs),
            tuple(dim for dim in dynamic_dims if dim != -1),
        ),
    }
