# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable, Iterator, Sequence
from functools import partial
from itertools import chain
from typing import Any, ClassVar, Literal, cast

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup

from sdm import Recipe, RelatedTables, TableTensor, TaskLike
from sdm.cache import Cache
from sdm.distributed.layout import RowPartition
from sdm.models.base import Callback
from sdm.models.kumo.tabular.input import ColumnShard
from sdm.models.kumo.tabular.model import KumoTabular, _KumoTabular
from sdm.models.kumo.tabular.parallel import _ContextParallelKumoTabular
from sdm.models.kumo.tabular.prepared import PreparedInputs
from sdm.models.kumo.tabular.sharded_offload import ShardedColumnOffload


class ContextParallelKumoTabular(KumoTabular):
    """KumoTabular inference with sharded activations and context K/V.

    Initialize ``torch.distributed`` first. Every rank uses the same recipe
    and fit options. Raw columns are preprocessed on their owners' model
    devices, then exchanged as typed tensors on the model communicator.
    Supply host inputs on the source rank only, or a ColumnShard on every
    rank. Only the default recipe is supported; callbacks, related tables
    and context-only columns are unsupported.
    Call ``fit`` and ``predict`` collectively, in the same order. Weights are
    replicated and frozen, while context K/V is partitioned across ranks.
    Keep task modules fixed across ranks. Load weights with
    ``load_state_dict`` on every rank before fitting.
    Only ``offload=None`` is supported. CPU activation offload is a separate
    single-GPU :class:`KumoTabular` path.

    FP32 ICL fitting without autocast uses MATH scaled dot-product attention
    over all local queries and temporarily gathered global K/V. Attention
    score storage grows quadratically with context length and decreases
    with the number of row partitions. The query and key chunk sizes do
    not limit this fit workspace. Persistent context K/V remains sharded.

    Args:
        task: Tasks to initialize, as in :class:`KumoTabular`.
        size: Pretrained model size.
        pretrained: Load the original pretrained checkpoint.
        device: Local device for this rank's model parameters.
        process_group: Caller-owned communicator. Defaults to the world group.
        query_chunk_size: Queries per attention score tile.
        key_chunk_size: Keys per attention score and K/V broadcast tile.
        batch_chunk_size: Flattened batch entries per attention tile.
        projection_batch_size: Batch entries per projection/output/MLP chunk.
            ``"auto"`` uses the original block's memory budget and agrees on
            the minimum limit across the participating ranks.
        sharded_column_offload: Experimental, default-off storage of
            one column K/V shard per rank on CPU for GPU reconstruction.
            CUDA fits use pinned host memory for the local column and ICL
            cache tensors. Caches belong to the current session.
    """

    _supports_offload: ClassVar[bool] = False

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = None,
        size: Literal["small", "medium", "large"] = "large",
        pretrained: bool = True,
        device: torch.device | str | None = None,
        *,
        process_group: ProcessGroup | None = None,
        query_chunk_size: int = 128,
        key_chunk_size: int = 256,
        batch_chunk_size: int = 16,
        projection_batch_size: int | Literal["auto"] = "auto",
        sharded_column_offload: bool = False,
    ) -> None:
        partition = RowPartition(process_group)
        super().__init__(
            task=task, size=size, pretrained=pretrained, device=device
        )
        self.partition = partition
        self._prepared_inputs: PreparedInputs | None = None
        self._column_offload = (
            ShardedColumnOffload(partition) if sharded_column_offload else None
        )
        self.requires_grad_(False)
        # Also synchronize random initialization and noncontiguous buffers;
        # inference must use the same parameters on every rank.
        for _, tensor in sorted(
            chain(self.named_parameters(), self.named_buffers())
        ):
            contiguous = tensor.contiguous()
            dist.broadcast(
                contiguous, src=partition.source, group=partition.group
            )
            if not tensor.is_contiguous():
                tensor.copy_(contiguous)
        attention_options = {
            "query_chunk_size": query_chunk_size,
            "key_chunk_size": key_chunk_size,
            "batch_chunk_size": batch_chunk_size,
            "projection_batch_size": projection_batch_size,
        }
        self._execution = {
            name: _ContextParallelKumoTabular(
                cast(_KumoTabular, model),
                partition,
                attention_options=attention_options,
            ).eval()
            for name, model in self.models.items()
        }
        self.eval()

    def _get_model(self, task: TaskLike) -> torch.nn.Module:
        execution = self._execution[task]
        if execution.model is not self.models[task]:
            raise RuntimeError(
                "Task module was replaced. Rebuild the context-parallel model."
            )
        return execution

    def compile(self, **torch_compile_kwargs: Any) -> None:
        """Distributed execution is not supported by native compilation."""
        raise RuntimeError("Context-parallel compilation is unsupported")

    @property
    def recipe(self) -> Recipe:
        """Fitted feature transforms are distributed across column owners."""
        if self._cache is None:
            raise RuntimeError("Call fit() before accessing a fitted recipe")
        raise RuntimeError(
            "The fitted recipe is distributed across column owners. "
            "Inspecting it as a single recipe is unsupported."
        )

    @property
    def distributed_layout(self) -> dict[str, Any]:
        """Describe activation and context ownership in the parent group."""
        return {
            "embedding_row_parts": self.partition.world_size,
            "icl_context_parts": self.partition.world_size,
            "replicated_weights": True,
            "source_input_rank": self.partition.source,
        }

    def forward(self, *args: Any, **kwargs: Any) -> TableTensor:
        """Use collective fit followed by predict for context parallelism."""
        raise RuntimeError(
            "Context-parallel inference uses fit() followed by predict()"
        )

    @torch.inference_mode()
    def fit(
        self,
        x: Tensor | TableTensor | ColumnShard | None,
        y: Tensor | TableTensor | None,
        related_tables: RelatedTables | None = None,
        *,
        recipe: Recipe | None = None,
        num_estimators: int | None = None,
        estimator_batch_size: int | None = 1,
        context_only_columns: Sequence[str] | None = None,
        callbacks: Sequence[Callback] | None = None,
        generator: torch.Generator | None = None,
        offload: Literal["cpu"] | None = None,
        **kwargs: Any,
    ) -> None:
        """Fit default preprocessing and cache this rank's context shards.

        Supply source-host tables on the first group rank (None on peers), or
        a ColumnShard on every rank. Estimators run individually; the inherited
        estimator_batch_size argument does not combine them into batches.
        Custom recipes, callbacks, related tables and context-only columns
        are unsupported. All ranks must call fit and predict in the same order.
        ``offload`` must be ``None``; other values raise before fitting starts.
        """
        self._validate_offload(offload, next(self.parameters()).device)
        if context_only_columns:
            raise ValueError(
                "ContextParallelKumoTabular does not support "
                "context-only columns"
            )
        if related_tables is not None or callbacks:
            raise ValueError(
                "Distributed preprocessing does not support related tables "
                "or callbacks"
            )
        self.clear()
        device = next(self.parameters()).device
        generator = self._synchronize_generator(
            device if generator is None else generator.device, generator
        )
        prepared = PreparedInputs(self.partition, device)
        members = prepared.fit(
            x,
            y,
            self.default_recipe() if recipe is None else recipe,
            num_estimators,
            generator,
        )
        # Preprocessing draws happen once on the source. Continue from that
        # exact state for model-side stochastic operations such as ECOC.
        generator = self._synchronize_generator(generator.device, generator)
        if generator.device != device:
            seed = torch.empty((), dtype=torch.int64, device=generator.device)
            seed.random_(generator=generator)
            generator = torch.Generator(device=device).manual_seed(
                int(seed.item())
            )
        cache = Cache(kwargs=kwargs, num_batches=len(members))
        for index, member in enumerate(members):
            context = member.context
            self._validate_context(
                x=context.x,
                y=context.y,
                x_context_only=None,
                related_tables=None,
            )
            context = context._replace(
                x=cast(TableTensor, context.x.to(device)),
                y=cast(TableTensor, context.y.to(device)),
            )
            batch_cache = self._record_context(
                contexts=(context,),
                generator=generator,
                model_call=partial(self._call_model, prepared=member),
                **kwargs,
            )
            cache[index] = (
                self._column_offload.offload(batch_cache, index)
                if self._column_offload is not None
                else (
                    batch_cache.to("cpu")
                    if device.type == "cuda" and len(members) > 1
                    else batch_cache
                )
            )
            # Release the GPU cache before recording the next estimator.
            del batch_cache
        self._cache = cache.freeze()
        self._prepared_inputs = prepared

    @torch.inference_mode()
    def predict(
        self,
        x: Tensor | TableTensor | ColumnShard | None,
        related_tables: RelatedTables | None = None,
        *,
        callbacks: Sequence[Callback] | None = None,
    ) -> TableTensor:
        """Reuse fitted context and transform source-only queries."""
        if self.training:
            raise RuntimeError("predict() requires model.eval()")
        if self._cache is None or self._prepared_inputs is None:
            raise RuntimeError("Call fit() before predict()")
        if related_tables is not None or callbacks:
            raise ValueError(
                "Distributed preprocessing does not support related tables "
                "or callbacks"
            )
        device = next(self.parameters()).device
        queries = self._prepared_inputs.transform(x)
        outputs = self._predict_queries(
            queries,
            caches=self._prediction_caches(device),
        )
        return self._prepared_inputs.output(
            outputs, cast(Cache, self._cache[0])["classes"] is None
        )

    def _prediction_caches(self, device: torch.device) -> Iterator[Cache]:
        assert self._cache is not None
        for index in range(cast(int, self._cache["num_batches"])):
            stored = cast(Cache, self._cache[index])
            yield (
                self._column_offload.restore(stored, index, device)
                if self._column_offload is not None
                else stored.to(device)
            )

    def clear(self) -> None:
        """Release fitted context and preprocessing state."""
        super().clear()
        self._prepared_inputs = None
        column_offload = getattr(self, "_column_offload", None)
        if column_offload is not None:
            column_offload.clear()

    def _synchronize_generator(
        self, device: torch.device, generator: torch.Generator | None
    ) -> torch.Generator:
        if generator is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(
                int(torch.empty((), dtype=torch.int64).random_().item())
            )
        state = generator.get_state()
        communication_device = (
            next(self.parameters()).device
            if dist.get_backend(self.partition.group) == "nccl"
            else "cpu"
        )
        state = state.to(communication_device)
        dist.broadcast(
            state, src=self.partition.source, group=self.partition.group
        )
        generator.set_state(state.cpu())
        return generator
