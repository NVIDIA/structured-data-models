# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc
import copy
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any, ClassVar, Literal, cast

import torch
from torch import Tensor

from sdm import (
    EnsembleTable,
    Recipe,
    RelatedTables,
    Stype,
    StypeLike,
    TableTensor,
    Task,
    TaskLike,
)
from sdm._inference import inference_mode
from sdm._memory import set_pinned_max_round_threshold
from sdm.cache import Cache
from sdm.models.base import Callback, Model
from sdm.models.base.compile import _call_compiled_model, _compile_kwargs
from sdm.processing.execution import (
    MemberContext,
    MemberQuery,
    RecipeExecution,
)
from sdm.relational.task import RelatedTablesSchema
from sdm.tensor.table import TableSchema


class ICLModel(Model):
    r"""Base model for in-context foundation models on structured data.

    :class:`ICLModel` defines the public interface shared among in-context
    foundation models on structured data.

    Args:
        task: The tasks to initialize. If ``None``, all tasks supported by this
            model are initialized.
    """

    #: Semantic types supported for target columns in this model.
    supported_target_stypes: ClassVar[frozenset[Stype]]

    #: Prediction tasks supported in this model.
    supported_tasks: ClassVar[frozenset[Task]]

    #: Whether this model supports multi-target predictions.
    supports_multi_target: ClassVar[bool]

    #: Whether this model supports columns available only in the context.
    supports_context_only_columns: ClassVar[bool]

    #: Whether this model supports additional related context.
    supports_related_tables: ClassVar[bool]

    _supports_offload: ClassVar[bool] = False

    attention_groups: ClassVar[tuple[str, ...]] = ()

    # The model of each task.
    models: "torch.nn.ModuleDict[TaskLike, torch.nn.Module]"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        if hasattr(cls, "supported_target_stypes"):
            cls.supported_tasks = frozenset(
                Task.from_stype(stype) for stype in cls.supported_target_stypes
            )

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = None,
    ) -> None:
        super().__init__()
        self._compiled = False

        if task is None:
            self.tasks = self.supported_tasks
        elif isinstance(task, str):
            self.tasks = frozenset({Task(task)})
        else:
            self.tasks = frozenset({Task(t) for t in task})

        if not self.tasks.issubset(self.supported_tasks):
            invalid = ", ".join(
                f"{str(task)!r}" for task in self.tasks - self.supported_tasks
            )
            raise ValueError(
                f"{self.__class__.__name__!r} received unsupported tasks "
                f"{invalid}"
            )

    def forward(
        self,
        x_context: Tensor | TableTensor,  # [..., R_context, D]
        y_context: Tensor | TableTensor,  # [..., R_context, Y]
        x_query: Tensor | TableTensor,  # [..., R_query, D]
        related_context_tables: RelatedTables | None = None,
        related_query_tables: RelatedTables | None = None,
        *,
        recipe: Recipe | None = None,
        num_estimators: int | None = None,
        estimator_batch_size: int | None = 1,
        callbacks: Sequence[Callback] | None = None,
        generator: torch.Generator | None = None,
        offload: Literal["cpu"] | None = None,
        **kwargs: Any,
    ) -> TableTensor:  # Recipe-defined output shape.
        r"""The in-context learning forward pass.

        Args:
            x_context: The feature tensor of in-context examples with shape
                ``[..., R_context, D]`` with ``R_context`` rows and ``D``
                columns.
            y_context: The targets of in-context examples with shape
                ``[..., R_context, Y]``, where ``Y`` is the number of target
                columns. Models without multi-target support require ``Y=1``.
            x_query: The feature tensor of query examples with shape
                ``[..., R_query, D]`` with ``R_query`` rows and ``D`` columns.
            related_context_tables: Related context for in-context examples.
            related_query_tables: Related context for query examples.
            recipe: The custom recipe for pre- and post-processing.
            num_estimators: The number of estimators ``E`` for ensembling.
                If ``None``, the leading dimension of higher-rank inputs is
                used as the estimator dimension, allowing input data to be
                customized per estimator (*e.g.*, different in-context examples
                per estimator).
            estimator_batch_size: Maximum number of consecutive estimators run
                through the model in one call. ``1`` (default) runs estimators
                one by one; ``None`` batches as many as possible. Estimators
                whose preprocessed tables differ in shape or target class
                set, or that come with related tables, run in separate
                calls. Device memory grows with the batch size.
            callbacks: Callbacks applied in sequence to this model call.
            generator: Pseudorandom number generator used for sampling during
                pre-processing and model execution.
            offload: Where to store the largest intermediate activations,
                such as the per-cell embeddings of row embedding layers.
                ``None`` stores them on the device of the inputs. ``"cpu"``
                stores them in pinned host memory and streams them through
                the device in chunks. This lowers peak device memory at the
                cost of host-device transfers, which overlap with compute.
                Offloading requires CUDA inputs, disabled gradients,
                ``estimator_batch_size=1``, and no more target classes than
                the model predicts natively.
                Offloading also requires ``cuda-bindings``, which PyTorch's
                CUDA wheels install on Linux with Python 3.14 or older.
                See :ref:`cpu-offloading` for supported models and pinned
                memory settings.
            kwargs: Additional keyword arguments passed to the model.

        Returns:
            The processed prediction after applying ``recipe.output`` to the
            stacked estimator outputs with shape ``[E, ..., R_query, *]``.
        """
        self._validate_offload(offload, x_query.device)
        callbacks = () if callbacks is None else callbacks
        inputs = [x_context, y_context, x_query]
        for tables in (related_context_tables, related_query_tables):
            if tables is not None:
                inputs.extend(tables.tables.values())
        input_requires_grad = any(
            any(
                group.numerical.requires_grad for group in value._iter_groups()
            )
            if isinstance(value, EnsembleTable)
            else value.numerical.requires_grad
            if isinstance(value, TableTensor)
            else value.requires_grad
            for value in inputs
        )
        requires_grad = self.training or input_requires_grad
        requires_grad |= any(callback.requires_grad for callback in callbacks)

        context_only_columns = None
        if (
            self.supports_context_only_columns
            and isinstance(x_context, TableTensor)
            and isinstance(x_query, TableTensor)
        ):
            query_columns = x_query.column_names
            context_only_columns = tuple(
                column
                for columns in x_context.columns.values()
                for column in columns
                if column not in query_columns
            )

        if (related_context_tables is None) != (related_query_tables is None):
            raise ValueError(
                "Expected 'related_context_tables' and 'related_query_tables' "
                "to be provided together"
            )

        if related_query_tables is not None:
            assert related_context_tables is not None
            related_query_tables = related_query_tables.select_tables(
                tables=related_context_tables.tables
            )

        recipe_execution = RecipeExecution(
            self.default_recipe() if recipe is None else copy.deepcopy(recipe)
        )
        with (
            torch.amp.autocast(x_query.device.type, enabled=False),
            inference_mode(
                "grad"
                if input_requires_grad
                else "no_grad"
                if requires_grad
                else "inference"
            ),
        ):
            contexts = recipe_execution.fit_transform(
                x=x_context,
                y=y_context,
                related_tables=related_context_tables,
                num_members=num_estimators,
                context_only_columns=context_only_columns,
                generator=generator,
            )
        with (
            torch.amp.autocast(x_query.device.type, enabled=False),
            inference_mode(
                "grad"
                if input_requires_grad
                else "no_grad"
                if requires_grad
                else "inference"
            ),
        ):
            queries = recipe_execution.transform(
                x=x_query,
                related_tables=related_query_tables,
            )

        try:
            outs = self._forward_members(
                contexts=contexts,
                queries=queries,
                estimator_batch_size=estimator_batch_size,
                callbacks=callbacks,
                requires_grad=requires_grad,
                generator=generator,
                offload=offload,
                **kwargs,
            )
        finally:
            if offload == "cpu":
                torch._C._host_emptyCache()

        # Regression: invert target before stacking estimator outputs.
        if contexts[0].y.numerical.size(-1) > 0:
            with (
                torch.amp.autocast(x_query.device.type, enabled=False),
                inference_mode("grad" if requires_grad else "inference"),
            ):
                outs = list(recipe_execution.inverse_transform_target(outs))

        with (
            torch.amp.autocast(x_query.device.type, enabled=False),
            inference_mode("grad" if requires_grad else "inference"),
        ):
            return recipe_execution.transform_output(outs)

    def fit(
        self,
        x: Tensor | TableTensor,  # [..., R, D]
        y: Tensor | TableTensor,  # [..., R, Y]
        related_tables: RelatedTables | None = None,
        *,
        recipe: Recipe | None = None,
        num_estimators: int | None = None,
        context_only_columns: Sequence[str] | None = None,
        estimator_batch_size: int | None = 1,
        callbacks: Sequence[Callback] | None = None,
        generator: torch.Generator | None = None,
        offload: Literal["cpu"] | None = None,
        **kwargs: Any,
    ) -> None:
        r"""Fit and cache in-context examples.

        Repeated calls to :meth:`predict` can then reuse the same in-context
        examples while only providing new query examples.

        Args:
            x: The feature tensor of in-context examples with shape
                ``[..., R, D]`` with ``R`` rows and ``D`` columns.
            y: The targets of in-context examples with shape
                ``[..., R, Y]``, where ``Y`` is the number of target columns.
                Models without multi-target support require ``Y=1``.
            related_tables: Related context for in-context examples.
            recipe: The custom recipe for pre- and post-processing.
            num_estimators: The number of estimators ``E`` for ensembling.
                If ``None``, the leading dimension of higher-rank inputs is
                used as the estimator dimension, allowing input data to be
                customized per estimator (*e.g.*, different in-context examples
                per estimator).
            context_only_columns: Feature column names available only in
                context and omitted from prediction inputs.
            estimator_batch_size: Maximum number of consecutive estimators run
                through the model in one call. ``1`` (default) runs estimators
                one by one; ``None`` batches as many as possible. Estimators
                whose preprocessed tables differ in shape or target class
                set, or that come with related tables, run in separate
                calls. Device memory grows with the batch size. Estimators
                fitted together are predicted together.
            callbacks: Callbacks applied in sequence to this model call.
            generator: Pseudorandom number generator used for sampling during
                pre-processing and model execution.
            offload: Where to store the largest intermediate activations
                while fitting, such as the per-cell embeddings of row
                embedding layers. ``None`` stores them on the device of the
                inputs. ``"cpu"`` stores them in pinned host memory and
                streams them through the device in chunks. This lowers peak
                device memory at the cost of host-device transfers, which
                overlap with compute. :meth:`predict` does not offload.
                Offloading requires CUDA inputs, ``estimator_batch_size=1``,
                and no more target classes than the model predicts natively.
                Offloading also requires ``cuda-bindings``, which PyTorch's
                CUDA wheels install on Linux with Python 3.14 or older.
                See :ref:`cpu-offloading` for supported models and pinned
                memory settings.
            kwargs: Additional keyword arguments passed to the model.
        """
        self._validate_offload(offload, x.device)
        if context_only_columns and not self.supports_context_only_columns:
            raise ValueError(
                f"{self.__class__.__name__!r} does not support context-only "
                "columns"
            )
        callbacks = () if callbacks is None else callbacks
        self.clear()

        recipe_execution = RecipeExecution(
            self.default_recipe() if recipe is None else copy.deepcopy(recipe)
        )
        with (
            torch.amp.autocast(x.device.type, enabled=False),
            inference_mode("no_grad"),
        ):
            contexts = recipe_execution.fit_transform(
                x=x,
                y=y,
                related_tables=related_tables,
                num_members=num_estimators,
                context_only_columns=context_only_columns,
                generator=generator,
            )

        contexts = [
            self._prepare_context(context, callbacks) for context in contexts
        ]
        # Integrated GPUs share system memory with the CPU.
        offload_cache = (
            x.is_cuda
            and len(contexts) > 1
            and not torch.cuda.get_device_properties(x.device).is_integrated
        )
        if offload_cache:
            set_pinned_max_round_threshold(mb=1)
            # Creating a stream needs device memory, which the fit may use up.
            self._transfer_stream(x.device)

        class_values = _class_values(contexts, estimator_batch_size)
        batches = _batch_slices(
            contexts=contexts,
            queries=None,
            class_values=class_values,
            estimator_batch_size=estimator_batch_size,
        )
        cache = Cache(
            recipe_execution=recipe_execution,
            kwargs=kwargs,
            num_batches=len(batches),
            reuse_query_cache=offload_cache and recipe is None,
        )
        try:
            for i, batch in enumerate(batches):
                with inference_mode("no_grad"):
                    context = _stack_context(contexts[batch])
                    categorical_mask = _categorical_mask(contexts[batch])
                    batch_cache = Cache(
                        x_schemas=tuple(
                            context.x.schema for context in contexts[batch]
                        ),
                        y_schema=context.y.schema,
                        related_tables_schema=context.related_tables.schema
                        if context.related_tables is not None
                        else None,
                        classes=(
                            context.y.categorical.categories[0]
                            if context.y.categorical.size(-1) > 0
                            else None
                        ),
                        class_values=class_values[batch],
                        categorical_mask=categorical_mask,
                    )
                    self._forward(
                        x_context=context.x,
                        y_context=context.y,
                        x_query=None,
                        x_context_only=context.x_context_only,
                        related_context_tables=context.related_tables,
                        related_query_tables=None,
                        cache=batch_cache,
                        generator=generator,
                        categorical_mask=categorical_mask,
                        offload=offload,
                        **kwargs,
                    )

                if offload_cache:
                    # Keep class labels on GPU for compiled prediction.
                    classes = batch_cache.pop("classes")
                    try:  # Copy to pinned CPU memory:
                        batch_cache = batch_cache._apply_tensor(
                            lambda tensor: torch.ops.aten._to_copy.default(
                                tensor,
                                device="cpu",
                                pin_memory=True,
                                # Required for `pin_memory`:
                                non_blocking=True,
                            )
                        )
                    finally:
                        batch_cache["classes"] = classes
                        torch.cuda.current_stream(x.device).synchronize()

                cache[i] = batch_cache
        finally:
            if offload == "cpu":
                torch._C._host_emptyCache()

        self._cache = cache.freeze()

    def predict(
        self,
        x: Tensor | TableTensor,  # [..., R, D]
        related_tables: RelatedTables | None = None,
        *,
        callbacks: Sequence[Callback] | None = None,
    ) -> TableTensor:  # Recipe-defined output shape.
        r"""Predict unseen query examples.

        .. note::
            This method requires a prior call to :meth:`fit`.

        Args:
            x: The feature tensor of query examples with shape
                ``[..., R, D]`` with ``R`` rows and ``D`` columns.
            related_tables: Related context for query examples.
            callbacks: Callbacks applied in sequence to this model call.

        Returns:
            The processed prediction after applying ``recipe.output`` to the
            stacked estimator outputs with shape ``[E, ..., R, *]``.
        """
        if self.training:
            raise RuntimeError(
                f"{self.__class__.__name__!r}.predict() does not support "
                "gradient-based training through a fitted context cache. "
                "To fix, call `model.eval()`."
            )

        callbacks = () if callbacks is None else callbacks
        inputs = [x]
        if related_tables is not None:
            inputs.extend(related_tables.tables.values())
        input_requires_grad = any(
            any(
                group.numerical.requires_grad for group in value._iter_groups()
            )
            if isinstance(value, EnsembleTable)
            else value.numerical.requires_grad
            if isinstance(value, TableTensor)
            else value.requires_grad
            for value in inputs
        )
        requires_grad = input_requires_grad or any(
            callback.requires_grad for callback in callbacks
        )

        if self._cache is None:
            raise RuntimeError(
                f"{self.__class__.__name__!r} not yet fitted. Make sure to "
                f"call '{self.__class__.__name__}.fit()' before."
            )

        if related_tables is not None:
            if cast(Cache, self._cache[0])["related_tables_schema"] is None:
                raise ValueError(
                    "Expected related tables to be provided together"
                )
            related_tables = related_tables.select_tables(
                tables=cast(
                    RelatedTablesSchema,
                    cast(Cache, self._cache[0])["related_tables_schema"],
                ).tables,
            )

        with self._prefetch(
            items=[
                cast(Cache, self._cache[i])
                for i in range(cast(int, self._cache["num_batches"]))
            ],
            device=x.device,
        ) as caches:
            with (
                torch.amp.autocast(x.device.type, enabled=False),
                inference_mode(
                    "grad"
                    if input_requires_grad
                    else "no_grad"
                    if requires_grad
                    else "inference"
                ),
            ):
                queries = self._recipe_execution.transform(x, related_tables)

            outs: list[TableTensor] = []
            start = 0
            for cache in caches:
                values, start = self._predict_cache_batch(
                    queries,
                    start,
                    cache,
                    callbacks,
                    requires_grad,
                    cast(dict[str, Any], self._cache["kwargs"]),
                )
                outs.extend(values)

        # Regression: invert target before stacking estimator outputs.
        if cast(Cache, self._cache[0])["classes"] is None:
            with (
                torch.amp.autocast(x.device.type, enabled=False),
                inference_mode("grad" if requires_grad else "inference"),
            ):
                outs = list(
                    self._recipe_execution.inverse_transform_target(outs)
                )

        with (
            torch.amp.autocast(x.device.type, enabled=False),
            inference_mode("grad" if requires_grad else "inference"),
        ):
            return self._recipe_execution.transform_output(outs)

    @property
    def _recipe_execution(self) -> RecipeExecution:
        if self._cache is None:
            raise RuntimeError(
                f"{self.__class__.__name__!r} not yet fitted. Make sure to "
                f"call '{self.__class__.__name__}.fit()' before."
            )
        return cast(RecipeExecution, self._cache["recipe_execution"])

    @property
    def recipe(self) -> Recipe:
        r"""The fitted recipe.

        .. note::
            This property requires a prior call to :meth:`fit`.
        """
        execution = self._recipe_execution
        # Callers can replace recipe steps with order-dependent processors.
        execution._recipe_exposed = True
        return execution.recipe

    def _can_reuse_query_cache(self) -> bool:
        cache = self._cache
        return (
            cache is not None
            and bool(cache.get("reuse_query_cache", False))
            and not cast(
                RecipeExecution, cache["recipe_execution"]
            )._recipe_exposed
        )

    def _predict_cache_batch(
        self,
        queries: Sequence[MemberQuery],
        start: int,
        cache: Cache,
        callbacks: Sequence[Callback],
        requires_grad: bool,
        options: dict[str, Any],
    ) -> tuple[list[TableTensor], int]:
        x_schemas = cast(tuple[TableSchema, ...], cache["x_schemas"])
        stop = start + len(x_schemas)
        related_schema = cast(
            "RelatedTablesSchema | None", cache["related_tables_schema"]
        )
        batch_queries = [
            self._prepare_query(query, x_schema, related_schema, callbacks)
            for query, x_schema in zip(
                queries[start:stop], x_schemas, strict=True
            )
        ]
        values = self._forward_batch(
            contexts=None,
            queries=batch_queries,
            cache=cache,
            categorical_mask=cast(Tensor, cache["categorical_mask"]),
            class_values=cast(
                "Sequence[tuple[Any, ...] | None] | None",
                cache["class_values"],
            ),
            callbacks=callbacks,
            requires_grad=requires_grad,
            generator=None,
            **options,
        )
        return values, stop

    @torch.inference_mode()
    def _predict_window(
        self, chunks: Sequence[Tensor | TableTensor]
    ) -> list[TableTensor]:
        """Reuse each estimator cache across a group of query chunks."""
        if not chunks:
            return []
        if self.training or self._cache is None:
            raise RuntimeError(
                "Windowed prediction requires a fitted eval model"
            )
        device = chunks[0].device
        cache = self._cache
        recipe = cast(RecipeExecution, cache["recipe_execution"])
        options = cast(dict[str, Any], cache["kwargs"])
        batches = [
            cast(Cache, cache[i])
            for i in range(cast(int, cache["num_batches"]))
        ]
        if batches[0]["related_tables_schema"] is not None:
            raise ValueError(
                "Windowed prediction does not support related tables"
            )

        outs: list[list[TableTensor]] = [[] for _ in chunks]
        with self._prefetch(items=batches, device=device) as caches:
            with torch.amp.autocast(device.type, enabled=False):
                queries = [recipe.transform(chunk, None) for chunk in chunks]
            start = 0
            for estimator_cache in caches:
                stop = start
                for query, out in zip(queries, outs, strict=True):
                    values, stop = self._predict_cache_batch(
                        query, start, estimator_cache, (), False, options
                    )
                    out.extend(values)
                start = stop

        with torch.amp.autocast(device.type, enabled=False):
            if batches[0]["classes"] is None:
                outs = [
                    list(recipe.inverse_transform_target(out)) for out in outs
                ]
            return [recipe.transform_output(out) for out in outs]

    # Compiled Inference ######################################################

    def compile(self, **torch_compile_kwargs: Any) -> None:
        """Compile the task networks for one-shot and cached inference.

        Processing and :meth:`fit` stay eager, as do forward calls that
        require gradients or CPU offloading.
        """
        for model in self.models.values():
            model.compile(**_compile_kwargs(**torch_compile_kwargs))
        self._compiled = True

    def _call_model(
        self,
        task: TaskLike,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_context]
        cache: Cache | None = None,
        **kwargs: Any,
    ) -> Tensor:  # [..., R, *]
        model = self.models[task]
        if (
            self._compiled
            and not torch.is_grad_enabled()
            and (cache is None or cache.is_replaying)
            and kwargs.get("offload") is None
        ):
            return _call_compiled_model(model, x, y, cache, **kwargs)
        # Compiled in place: `model(...)` would compile fits and grad calls.
        return model.forward(x=x, y=y, cache=cache, **kwargs)

    # Abstract Methods ########################################################

    @abc.abstractmethod
    def _forward(
        self,
        x_context: TableTensor | None,  # [..., R_context, D]
        y_context: TableTensor | None,  # [..., R_context, Y]
        x_query: TableTensor | None,  # [..., R_query, D]
        x_context_only: TableTensor | None,  # [..., R_context, D_only]
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        *,
        categorical_mask: Tensor,
        offload: Literal["cpu"] | None = None,
        **kwargs: Any,
    ) -> TableTensor:  # [..., R_query, *]
        r"""Run the model on preprocessed tables of one estimator batch.

        :meth:`forward` calls this without a cache, :meth:`fit` records the
        context into a cache, and :meth:`predict` replays that cache with
        new queries.

        Tables carry shape ``[E, ..., R, D]`` when ``E > 1`` estimators run
        together and ``[..., R, D]`` otherwise. Column names and category
        vocabularies are those of the first estimator; per-estimator column
        and class order is not observable from the tables.

        Args:
            x_context: The feature tensor of in-context examples, or ``None``
                when replaying a cache.
            y_context: The targets of in-context examples, or ``None`` when
                replaying a cache.
            x_query: The feature tensor of query examples, or ``None`` when
                recording a cache.
            x_context_only: Features available only in context, or ``None``
                when absent or replaying a cache.
            related_context_tables: Related context for in-context examples.
            related_query_tables: Related context for query examples.
            cache: The cache to record into or replay from, or ``None``.
                Recorded tensors are replayed with queries of the same
                estimator batch.
            generator: Pseudorandom number generator for model execution.
            categorical_mask: Boolean ``[C]`` or ``[E, 1, ..., C]`` tensor
                broadcastable to ``x.numerical.size()[:-2] + (C,)`` marking
                numerical feature columns that were categorical before
                preprocessing. Passed on recording, replaying and uncached
                calls alike.
            offload: Where to store the largest intermediate activations, as
                in :meth:`forward` and :meth:`fit`. Always ``None`` for
                models that do not support offloading and when replaying
                a cache in :meth:`predict`.
            kwargs: Additional keyword arguments passed by the caller.

        Returns:
            Predictions of shape ``[..., R_query, *]``. Classification outputs
            hold exactly one column per class in the order of
            ``y_context.categorical.categories[0]`` (``cache["classes"]`` on
            replay), each named by its class value; :class:`ICLModel` relabels
            them per estimator when stacked.
        """

    # Helpers #################################################################

    def _validate_offload(
        self,
        offload: Literal["cpu"] | None,
        device: torch.device,
    ) -> None:
        if offload is None:
            return
        if not self._supports_offload:
            raise ValueError(
                f"{self.__class__.__name__!r} does not support 'offload'"
            )
        if device.type != "cuda":
            raise ValueError(
                f"'offload' requires inputs on a CUDA device (got {device})"
            )

    def _forward_members(
        self,
        contexts: Sequence[MemberContext],
        queries: Sequence[MemberQuery],
        *,
        estimator_batch_size: int | None = 1,
        callbacks: Sequence[Callback] | None = None,
        requires_grad: bool = False,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> list[TableTensor]:
        r"""Run recipe-transformed members that live on the model device.

        Returns one output per member before target inversion and
        ``recipe.output``.
        """
        callbacks = () if callbacks is None else callbacks
        requires_grad |= self.training
        requires_grad |= any(callback.requires_grad for callback in callbacks)

        if estimator_batch_size == 1 and len(contexts) > 1:
            outs: list[TableTensor] = []
            for context, query in zip(contexts, queries, strict=True):
                outs.extend(
                    self._forward_members(
                        contexts=(context,),
                        queries=(query,),
                        estimator_batch_size=1,
                        callbacks=callbacks,
                        requires_grad=requires_grad,
                        generator=generator,
                        **kwargs,
                    )
                )
            return outs

        contexts = [
            self._prepare_context(context, callbacks) for context in contexts
        ]
        queries = [
            self._prepare_query(
                query=query,
                x_schema=context.x.schema,
                related_tables_schema=context.related_tables.schema
                if context.related_tables is not None
                else None,
                callbacks=callbacks,
            )
            for context, query in zip(contexts, queries, strict=True)
        ]
        class_values = _class_values(contexts, estimator_batch_size)
        outs: list[TableTensor] = []
        for batch in _batch_slices(
            contexts=contexts,
            queries=queries,
            class_values=class_values,
            estimator_batch_size=estimator_batch_size,
        ):
            outs += self._forward_batch(
                contexts=contexts[batch],
                queries=queries[batch],
                cache=None,
                categorical_mask=None,
                class_values=class_values[batch],
                callbacks=callbacks,
                requires_grad=requires_grad,
                generator=generator,
                **kwargs,
            )
        return outs

    def _prepare_context(
        self,
        context: MemberContext,
        callbacks: Sequence[Callback],
    ) -> MemberContext:
        for callback in callbacks:
            context = MemberContext(
                *callback.on_context_preprocessing_end(
                    model=self,
                    x=context.x,
                    y=context.y,
                    x_context_only=context.x_context_only,
                    related_tables=context.related_tables,
                ),
                input_stypes=context.input_stypes,
            )
        self._validate_context(
            x=context.x,
            y=context.y,
            x_context_only=context.x_context_only,
            related_tables=context.related_tables,
        )
        return context

    def _prepare_query(
        self,
        query: MemberQuery,
        x_schema: TableSchema,
        related_tables_schema: RelatedTablesSchema | None,
        callbacks: Sequence[Callback],
    ) -> MemberQuery:
        for callback in callbacks:
            query = MemberQuery(
                *callback.on_query_preprocessing_end(self, *query)
            )
        self._validate_query(
            x_context=x_schema,
            x_query=query.x,
            related_context_tables=related_tables_schema,
            related_query_tables=query.related_tables,
        )
        return query

    def _forward_batch(
        self,
        contexts: Sequence[MemberContext] | None,
        queries: Sequence[MemberQuery],
        *,
        cache: Cache | None,
        categorical_mask: Tensor | None,
        class_values: Sequence[tuple[Any, ...] | None] | None,
        callbacks: Sequence[Callback],
        requires_grad: bool,
        generator: torch.Generator | None,
        **kwargs: Any,
    ) -> list[TableTensor]:
        # Stacking inside the autograd region keeps callback-captured leaves
        # attached to the graph.
        with inference_mode("grad" if requires_grad else "inference"):
            context = None if contexts is None else _stack_context(contexts)
            if categorical_mask is None:
                assert contexts is not None
                categorical_mask = _categorical_mask(contexts)
            query = _stack_query(queries)
            out = self._forward(
                x_context=None if context is None else context.x,
                y_context=None if context is None else context.y,
                x_query=query.x,
                x_context_only=None
                if context is None
                else context.x_context_only,
                related_context_tables=(
                    None if context is None else context.related_tables
                ),
                related_query_tables=query.related_tables,
                cache=cache,
                generator=generator,
                categorical_mask=categorical_mask,
                **kwargs,
            )
            outs = _unstack(out, class_values, len(queries))
            for i in range(len(outs)):
                for callback in callbacks:
                    outs[i] = callback.on_model_forward_end(self, outs[i])
        return [cast(TableTensor, out.to(query.x.dtype)) for out in outs]

    def _validate_context(
        self,
        x: TableTensor,
        y: TableTensor,
        x_context_only: TableTensor | None,
        related_tables: RelatedTables[TableTensor] | None,
    ) -> None:

        if not self.supports_multi_target and y.size(-1) != 1:
            raise ValueError(
                f"Expected target to have exactly one column "
                f"(got {y.size(-1)})"
            )
        if x.size()[:-1] != y.size()[:-1]:
            raise ValueError(
                f"Expected features and targets to have matching row "
                f"dimensions (got {tuple(x.size()[:-1])} and "
                f"{tuple(y.size()[:-1])})"
            )
        self._validate_feature_stype(x)

        if x_context_only is not None:
            if x_context_only.size()[:-1] != y.size()[:-1]:
                raise ValueError(
                    f"Expected context-only features and targets to have "
                    f"matching row dimensions "
                    f"(got {tuple(x_context_only.size()[:-1])} and "
                    f"{tuple(y.size()[:-1])})"
                )
            self._validate_feature_stype(x_context_only)

        invalid = y.active_stypes - self.supported_target_stypes
        if len(invalid) > 0:
            stypes = ", ".join(f"{str(stype)!r}" for stype in invalid)
            raise ValueError(
                f"{self.__class__.__name__!r} received unsupported target "
                f"stypes {stypes}"
            )
        invalid = y.active_stypes - {task.stype for task in self.tasks}
        if len(invalid) > 0:
            tasks = ", ".join(
                f"{str(Task.from_stype(stype))!r}" for stype in invalid
            )
            raise ValueError(
                f"{self.__class__.__name__!r} is not initialized for tasks "
                f"{tasks}"
            )

        if related_tables is not None:
            if not self.supports_related_tables:
                raise ValueError(
                    f"{self.__class__.__name__!r} does not support related "
                    f"tables"
                )
            for table in related_tables.tables.values():
                self._validate_feature_stype(table)

    def _validate_query(
        self,
        x_context: TableSchema,
        x_query: TableTensor,
        related_context_tables: RelatedTablesSchema | None,
        related_query_tables: RelatedTables[TableTensor] | None,
    ) -> None:

        if x_context.columns != x_query.columns:
            raise ValueError(
                "Expected context and query features to share the same schema"
            )

        if (related_context_tables is None) != (related_query_tables is None):
            raise ValueError("Expected related tables to be provided together")

        if related_context_tables is not None:
            assert related_query_tables is not None
            if not related_query_tables.schema.is_subset_of(
                related_context_tables
            ):
                raise ValueError(
                    "Expected related context and query tables to share the "
                    "same schema"
                )


def _stack(tables: Sequence[TableTensor]) -> TableTensor:
    ref = tables[0]
    if len(tables) == 1:
        return ref
    # torch.stack aligns columns by name, which would undo per-estimator column
    # shuffles; renaming to the first member's names stacks blocks by position.
    columns = cast(Mapping[StypeLike, Sequence[str]], ref.columns)
    renamed: list[Tensor] = [
        ref,
        *(
            table.__class__(columns=columns, **dict(TableTensor.items(table)))
            for table in tables[1:]
        ),
    ]
    return cast(TableTensor, torch.stack(renamed))


def _stack_context(members: Sequence[MemberContext]) -> MemberContext:
    if len(members) == 1:
        return members[0]
    return MemberContext(
        x=_stack([member.x for member in members]),
        y=_stack([member.y for member in members]),
        x_context_only=None
        if members[0].x_context_only is None
        else _stack(
            [cast(TableTensor, member.x_context_only) for member in members]
        ),
        related_tables=None,
        input_stypes=members[0].input_stypes,
    )


def _stack_query(members: Sequence[MemberQuery]) -> MemberQuery:
    if len(members) == 1:
        return members[0]
    return MemberQuery(
        x=_stack([member.x for member in members]), related_tables=None
    )


def _batch_slices(
    contexts: Sequence[MemberContext],
    queries: Sequence[MemberQuery] | None,
    class_values: Sequence[tuple[Any, ...] | None],
    estimator_batch_size: int | None,
) -> list[slice]:
    if estimator_batch_size == 1 or len(contexts) <= 1:
        return [slice(i, i + 1) for i in range(len(contexts))]

    # Consecutive estimators that can go through one `_forward` together,
    # split when shapes/dtypes or the target class set change, or the
    # batch is full.
    related = any(context.related_tables is not None for context in contexts)
    if queries is not None:
        related = related or any(
            query.related_tables is not None for query in queries
        )
    if related:
        return [slice(i, i + 1) for i in range(len(contexts))]

    batches: list[slice] = []
    start = 0
    key: Hashable = None
    # Stack when table shapes/dtypes match and the target class set matches.
    for i, context in enumerate(contexts):
        query = None if queries is None else queries[i]
        tables = (
            [context.x, context.y]
            if query is None
            else [context.x, context.y, query.x]
        )
        if context.x_context_only is not None:
            tables.append(context.x_context_only)
        classes = class_values[i]
        member_key = (
            tuple(
                (
                    tuple(
                        (stype, block.size(), block.dtype)
                        for stype, block in TableTensor.items(table)
                    ),
                    tuple(c.numel() for c in table.categorical.categories),
                )
                for table in tables
            ),
            None if classes is None else frozenset(classes),
        )
        if i > start and (
            member_key != key
            or (
                estimator_batch_size is not None
                and i - start == estimator_batch_size
            )
        ):
            batches.append(slice(start, i))
            start = i
        key = member_key
    batches.append(slice(start, len(contexts)))
    return batches


def _categorical_mask(members: Sequence[MemberContext]) -> Tensor:
    x = members[0].x
    mask = torch.tensor(
        [
            [
                member.input_stypes.get(column) == Stype.categorical
                for column in member.x.numerical_columns
            ]
            for member in members
        ],
        dtype=torch.bool,
        device=x.device,
    )  # [E, C]
    if len(members) == 1:
        return mask[0]
    # Insert the member's batch dimensions so the mask broadcasts over them:
    return mask.view(len(members), *(1,) * (x.dim() - 2), -1)  # [E, 1, ..., C]


def _class_values(
    contexts: Sequence[MemberContext],
    estimator_batch_size: int | None,
) -> list[tuple[Any, ...] | None]:
    # Class labels per estimator, used to group and relabel stacked batches.
    # Unused when each estimator already has its own ``_forward``.
    if (
        estimator_batch_size == 1
        or contexts[0].related_tables is not None
        or contexts[0].y.categorical.size(-1) == 0
    ):
        return [None] * len(contexts)
    return [
        tuple(context.y.categorical.categories[0].tolist())
        for context in contexts
    ]


def _unstack(
    out: TableTensor,
    class_values: Sequence[tuple[Any, ...] | None] | None,
    num_members: int,
) -> list[TableTensor]:
    outs = (
        [out]
        if num_members == 1
        else list(cast(tuple[TableTensor, ...], out.unbind(0)))
    )
    if class_values is None or len(class_values) == 1:
        return outs
    first = class_values[0]
    if first is None:
        return outs
    # The model labels columns in the first member's class order; member `e`'s
    # column `j` holds class `class_values[e][j]`.
    labels = out.numerical_columns
    index = {value: i for i, value in enumerate(first)}
    stacked = cast(Sequence[tuple[Any, ...]], class_values)
    return [
        TableTensor(
            columns={Stype.numerical: [labels[index[v]] for v in classes]},
            numerical=member_out.numerical,
        )
        for member_out, classes in zip(outs, stacked, strict=True)
    ]
