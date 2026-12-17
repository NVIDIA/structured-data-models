# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from contextlib import nullcontext
from functools import partial
from typing import Any, Literal, cast

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from sdm.cache import Cache, KVCacheEntry
from sdm.distributed._summary_merge import (
    CudaSummaryTicket,
    OneTicketQueue,
    merge_summary,
)
from sdm.distributed.attention import distributed_transformer_block
from sdm.distributed.layout import RowPartition
from sdm.models._token_buffer import TokenBuffer
from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.models.kumo.tabular.partition import PreparedContext
from sdm.nn import InducedTransformerBlock, TransformerBlock


class _ContextParallelKumoTabular(torch.nn.Module):
    def __init__(
        self,
        model: _KumoTabular,
        partition: RowPartition,
        *,
        attention_options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.partition = partition
        self._fused_async_queue: OneTicketQueue | None = None
        self.attention_options = (
            {} if attention_options is None else attention_options
        )

    @torch.inference_mode()
    def forward(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        *,
        cache: Cache | None = None,
        prepared: PreparedContext | None = None,
        offload: Literal["cpu"] | None = None,
    ) -> Tensor:
        if offload is not None:
            raise ValueError("CPU offload requires single-GPU KumoTabular")
        if cache is None:
            raise RuntimeError("Use fit() followed by predict()")
        if cache.is_recording:
            if prepared is not None:
                context_rows = prepared.context_rows
                cache["distributed.context_rows"] = context_rows
                cache["cell_impute_mean"] = prepared.mean.to(x.device)
                y_local = y
            else:
                context_rows = x.size(-2)
                cache["distributed.context_rows"] = context_rows
                # Imputation uses the complete context before row partitioning.
                # Query values must not affect the fitted statistics.
                mean = x.nanmean(dim=-2, keepdim=True)
                cache["cell_impute_mean"] = mean.masked_fill(mean.isnan(), 0)
                row_start, row_end = self.partition.rows(context_rows)
                x = x[..., row_start:row_end, :]
                y_local = y[..., row_start:row_end]
        else:
            context_rows = cast(int, cache["distributed.context_rows"])
            y_local = y
        return self.model.forward(
            x=x,
            y=y_local,
            categorical_mask=categorical_mask,
            cache=cache,
            offload=offload,
            _row_embedding_call=partial(
                self._embed_rows, context_rows=context_rows
            ),
            _icl_call=partial(self._icl, context_rows=context_rows),
        )

    def _embed_cells(
        self,
        x: Tensor,
        categorical_mask: Tensor,
        cache: Cache,
        *,
        out: Tensor | None = None,
    ) -> Tensor:
        """Embed all selected columns for the local context rows."""
        cell = self.model.row_embedding.cell_embedding
        index = cell._group_indices(x.size(-1), slice(None), None, x.device)
        return cell._forward_indexed(
            x=x,
            categorical_mask=categorical_mask,
            index=index,
            out=out,
            impute_mean=cast(Tensor, cache["cell_impute_mean"]),
            batch_size_limit="auto",
            extra_bytes_per_cell=4 * cell.group_size * cell.num_frequencies,
        )

    def _embed_rows(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        context_rows: int,
        cache: Cache,
        *,
        offload: Literal["cpu"] | None = None,
    ) -> Tensor:
        if self._fused_async_queue is not None:
            # Any outstanding or failed queue must never be bypassed by
            # fallback.
            raise RuntimeError("Previous async summary did not close")
        if cache.is_replaying:
            return self.model.row_embedding(
                x, y, categorical_mask, cache=cache
            )
        if (
            x.dtype == torch.float32
            and not torch.is_autocast_enabled(x.device.type)
            and not torch.is_grad_enabled()
            and self._supports_column_pipeline(x)
        ):
            return self._embed_rows_fused_column_pipeline(
                x, y, categorical_mask, context_rows, cache
            )
        return self._embed_rows_general(
            x, y, categorical_mask, context_rows, cache
        )

    def _embed_rows_general(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        context_rows: int,
        cache: Cache,
    ) -> Tensor:
        """Use ordinary attention when the column pipeline is unavailable."""
        embedding = self.model.row_embedding
        count = embedding.readout_token.size(-2)
        cells = self._embed_cells(x, categorical_mask, cache)
        target = embedding._embed_target(y)
        if target is not None:
            cells += target.unsqueeze(-2).to(cells.dtype)
        readout = embedding.readout_token.to(cells.dtype).expand(
            *cells.shape[:-2], count, embedding.channels
        )
        for index, module in enumerate(embedding.col_blocks):
            column = cast(InducedTransformerBlock, module)
            column_input = cells.transpose(-3, -2)
            induced = distributed_transformer_block(
                column.inducing_block,
                query=column.inducing_points,
                key_value=column_input,
                group=self.partition.group,
                global_key_length=context_rows,
                replicated_query=True,
                return_key_value=False,
                **self.attention_options,
            )
            cells, entry = column.output_block(
                query=column_input,
                key_value=induced,
                return_key_value=True,
                batch_size_limit="auto",
            )
            cache[f"row_embedding.col_block{index}"] = entry._apply_tensor(
                lambda tensor: tensor.contiguous()
            )
            tokens = torch.cat([readout, cells.transpose(-3, -2)], dim=-2)
            tokens = embedding._row_block(index, tokens)
            if index < len(embedding.row_blocks) - 1:
                readout = tokens[..., :count, :].clone()
                cells = tokens[..., count:, :]
        return embedding.norm(tokens).flatten(-2)

    def _supports_column_pipeline(self, x: Tensor) -> bool:
        """Admit only native backends that support normalized summaries."""
        if x.is_cuda and dist.get_backend(self.partition.group) != "nccl":
            return False
        batch = math.prod(x.shape[:-2]) * min(x.size(-1), 64)
        supported = all(
            parameter.dtype == torch.float32
            for parameter in self.model.row_embedding.parameters()
        )
        for module in self.model.row_embedding.col_blocks:
            column = cast(InducedTransformerBlock, module)
            attn = column.inducing_block.attn
            probe = x.new_empty(attn.head_dim)
            query = probe.expand(
                batch,
                column.inducing_points.size(-2),
                attn.num_query_heads,
                attn.head_dim,
            )
            key = probe.expand(
                batch,
                max(x.size(-2), 1),
                attn.num_key_value_heads,
                attn.head_dim,
            )
            if not attn.sdpa.backend.supports(
                query=query,
                key=key,
                value=key,
                attn_mask=None,
                seqused_key_value=None,
                is_causal=False,
                dropout_p=0.0,
                scale=attn.sdpa.scale,
                return_lse=True,
            ):
                supported = False
                break
        group = self.partition.group

        if dist.is_initialized() and dist.get_world_size(group) > 1:
            admission = torch.tensor(int(supported), device=x.device)
            dist.all_reduce(admission, op=dist.ReduceOp.MIN, group=group)
            supported = bool(admission.item())
        return supported

    def _embed_rows_fused_impl(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        context_rows: int,
        cache: Cache,
    ) -> Tensor:
        """Record FP32 context using the fixed column pipeline."""
        embedding = self.model.row_embedding
        feature_count = x.size(-1)
        if feature_count == 0 or context_rows == 0:
            raise ValueError("Column pipeline requires context and features")
        *batch, rows, _ = x.shape
        channels = embedding.channels
        count = embedding.readout_token.size(-2)
        buffer = TokenBuffer(
            (*batch, rows, count + feature_count, channels),
            dtype=x.dtype,
            device=x.device,
        )
        tokens = buffer.tensor.transpose(-2, -3)
        column_cells = tokens[..., count:, :].transpose(-2, -3)
        layers = len(embedding.row_blocks)
        key_value: KVCacheEntry | None = None
        tile_size = 64
        use_async = x.is_cuda
        if self._fused_async_queue is not None:
            raise RuntimeError("Previous async summary did not close")
        queue = OneTicketQueue() if use_async else None
        self._fused_async_queue = queue
        comm_stream = torch.cuda.Stream(device=x.device) if use_async else None
        for index in range(layers + 1):
            # Like native TokenBuffer.rows(offload=None), each pass sees all
            # local rows. Individual operators retain automatic batching.
            if rows:
                if index == 0:
                    tokens[..., :count, :] = embedding.readout_token.to(
                        tokens.dtype
                    )
                    cells = self._embed_cells(
                        x,
                        categorical_mask,
                        cache,
                        out=tokens[..., count:, :],
                    )
                    target = embedding._embed_target(y)
                    if target is not None:
                        cells += target.unsqueeze(-2).to(cells.dtype)
                        del target
                    del cells
                else:
                    final = index == layers
                    embedding._row_block(
                        index=index - 1,
                        tokens=tokens,
                        out=tokens[..., :count, :] if final else tokens,
                        batch_size_limit=self.attention_options.get(
                            "projection_batch_size", "auto"
                        ),
                    )
            if index < layers:
                key = f"row_embedding.col_block{index}"
                column = cast(
                    InducedTransformerBlock, embedding.col_blocks[index]
                )
                kv_tiles: list[KVCacheEntry] = []
                previous_feature: tuple[int, int] | None = None
                for feature_start in range(0, feature_count, tile_size):
                    feature_stop = min(
                        feature_start + tile_size, feature_count
                    )
                    if rows:
                        tile_summary = column.summarize(
                            column_cells[
                                ..., feature_start:feature_stop, :, :
                            ],
                            key_len=context_rows,
                            batch_size_limit="auto",
                        )
                    else:
                        # Empty owners still join every summary merge.
                        dummy = tokens.new_zeros(
                            (
                                *batch,
                                feature_stop - feature_start,
                                1,
                                channels,
                            )
                        )
                        out, lse = column.summarize(
                            dummy,
                            key_len=context_rows,
                            batch_size_limit="auto",
                        )
                        tile_summary = (
                            torch.zeros_like(out),
                            torch.full_like(lse, -torch.inf),
                        )
                    if queue is None:
                        out, lse = merge_summary(
                            *tile_summary, group=self.partition.group
                        )
                    elif queue.ticket is not None:
                        out, lse = queue.drain()
                    if queue is not None:
                        queue.submit(
                            CudaSummaryTicket,
                            *tile_summary,
                            self.partition.group,
                            comm_stream,
                        )
                        if previous_feature is not None:
                            kv_tiles.append(
                                self._apply_column_tile(
                                    column,
                                    tokens,
                                    count,
                                    *previous_feature,
                                    out,
                                    lse,
                                )
                            )
                        previous_feature = (feature_start, feature_stop)
                    else:
                        kv_tiles.append(
                            self._apply_column_tile(
                                column,
                                tokens,
                                count,
                                feature_start,
                                feature_stop,
                                out,
                                lse,
                            )
                        )
                if queue is not None:
                    out, lse = queue.drain()
                    queue.close()
                    assert previous_feature is not None
                    kv_tiles.append(
                        self._apply_column_tile(
                            column,
                            tokens,
                            count,
                            *previous_feature,
                            out,
                            lse,
                        )
                    )
                key_value = KVCacheEntry(
                    key=torch.cat(
                        [cast(Tensor, kv.key) for kv in kv_tiles], dim=-4
                    ),
                    value=torch.cat(
                        [cast(Tensor, kv.value) for kv in kv_tiles], dim=-4
                    ),
                )
                if cache.is_recording:
                    cache[key] = key_value._apply_tensor(
                        lambda tensor: tensor.contiguous()
                    )
        self._fused_async_queue = None
        return embedding.norm(tokens[..., :count, :]).flatten(-2)

    def _embed_rows_fused_column_pipeline(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        context_rows: int,
        cache: Cache,
    ) -> Tensor:
        # Retain and poison any live ticket on later projection/column failure.
        try:
            return self._embed_rows_fused_impl(
                x, y, categorical_mask, context_rows, cache
            )
        except BaseException:
            if self._fused_async_queue is not None:
                self._fused_async_queue.poisoned = True
            raise

    def _apply_column_tile(
        self,
        column: InducedTransformerBlock,
        tokens: Tensor,
        readout_count: int,
        feature_start: int,
        feature_stop: int,
        out: Tensor,
        lse: Tensor,
    ) -> KVCacheEntry:
        """Apply a completed feature tile to all resident local rows."""
        key_value = column.induced_key_value((out, lse))
        if tokens.size(-3):
            cells = tokens[
                ...,
                readout_count + feature_start : readout_count + feature_stop,
                :,
            ].transpose(-2, -3)
            column(
                query=cells,
                key_value=key_value,
                batch_size_limit="auto",
                out=cells,
            )
        return key_value

    def _icl(
        self,
        x: Tensor,
        y: Tensor,
        context_rows: int,
        cache: Cache,
    ) -> Tensor:
        icl = self.model.icl_block
        full_sdpa = x.dtype == torch.float32 and not torch.is_autocast_enabled(
            x.device.type
        )
        fit_options = self.attention_options
        if cache.is_recording and full_sdpa:
            # Gather temporary global K/V and attend all local context queries
            # in one SDPA call. Persistent K/V remains sharded. MATH scores use
            # O(local_rows * context_rows) memory per head.
            fit_options = fit_options.copy()
            fit_options.update(
                query_chunk_size=max(x.size(-2), 1),
                key_chunk_size=max(context_rows, 1),
                # Every rank owns the same number of rows when divisible.
                # The last layer has zero queries on every rank.
                uniform_shards=context_rows % self.partition.world_size == 0,
            )

        def call_layer(
            layer: TransformerBlock,
            *,
            query: Tensor,
            key_value: Tensor | KVCacheEntry,
            seqused_key_value: Tensor | None = None,
            return_key_value: bool,
            out: Tensor | None,
        ) -> Tensor | tuple[Tensor, KVCacheEntry]:
            # Native loop owns targets, final-layer queries and cache policy.
            # CxP retains its allocation schedule instead of writing `out`.
            with (
                sdpa_kernel(SDPBackend.MATH)
                if cache.is_recording and full_sdpa
                else nullcontext()
            ):
                return distributed_transformer_block(
                    layer,
                    query=query,
                    key_value=key_value,
                    group=self.partition.group,
                    global_key_length=context_rows,
                    seqused_key_value=seqused_key_value,
                    replicated_query=cache.is_replaying,
                    return_key_value=return_key_value,
                    **fit_options,
                )

        return icl(x, y, cache=cache, _layer_call=call_layer)
