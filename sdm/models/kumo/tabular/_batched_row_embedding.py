# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from sdm._memory import set_pinned_max_round_threshold
from sdm.cache import Cache, KVCacheEntry
from sdm.nn import InducedTransformerBlock

if TYPE_CHECKING:
    from sdm.models.kumo.tabular.row_embedding import RowEmbedding


@dataclass(frozen=True, slots=True)
class _Batching:
    rows: int
    gpu_cache_bytes: int | None
    host_cache_bytes: int


@torch.compiler.disable
def _batched_row_embedding(
    encoder: RowEmbedding,
    x: Tensor,
    y_emb: Tensor,
    categorical_mask: Tensor,
    *,
    cache: Cache | None,
    num_columns: Tensor | None,
    row_key_lengths: Tensor | None,
    batching: _Batching,
) -> Tensor:
    *leading, rows, columns = x.shape
    if math.prod(leading) != 1:
        raise ValueError(
            "'offload' requires 'estimator_batch_size=1' and no more "
            "target classes than the model predicts natively"
        )
    train_rows = y_emb.size(-2)
    readout_count, channels = encoder.readout_token.shape
    token_count = columns + readout_count
    dtype = (
        torch.get_autocast_dtype(x.device.type)
        if torch.is_autocast_enabled(x.device.type)
        else x.dtype
    )
    impute_mean = encoder.cell_embedding.impute_mean(
        x, train_size=train_rows, cache=cache
    )
    readout_token = encoder.readout_token.to(dtype)
    batch_sizes = [
        min(batching.rows, rows - start)
        for start in range(0, rows, batching.rows)
    ]
    batch_elements = [size * token_count * channels for size in batch_sizes]
    element_bytes = dtype.itemsize
    train_batches = (train_rows + batching.rows - 1) // batching.rows
    retained: list[Tensor] = []

    def retain(budget_bytes: int, device: torch.device) -> None:
        first = len(retained)
        end = first
        elements = 0
        for size in batch_elements[first:train_batches]:
            if (elements + size) * element_bytes > budget_bytes:
                break
            elements += size
            end += 1
        if elements:
            pinned = device.type == "cpu"
            if pinned:
                set_pinned_max_round_threshold(mb=1)
            backing = torch.empty(
                (*leading, elements),
                dtype=dtype,
                device=device,
                pin_memory=pinned,
            )
            retained.extend(backing.split(batch_elements[first:end], dim=-1))

    gpu_budget = batching.gpu_cache_bytes or 0
    if batching.gpu_cache_bytes is not None and len(batch_sizes) == 1:
        # A single batch can stay resident in the space needed to run it.
        gpu_budget = max(gpu_budget, batch_elements[0] * element_bytes)
    retain(gpu_budget, x.device)
    gpu_batches = len(retained)
    retain(batching.host_cache_bytes, torch.device("cpu"))
    scratch = torch.empty(
        (*leading, max(batch_elements[gpu_batches:], default=0)),
        dtype=dtype,
        device=x.device,
    )
    column_blocks = cast(list[InducedTransformerBlock], encoder.col_blocks)
    context_keys: list[KVCacheEntry] = []

    def embed(tokens: Tensor, start: int, stop: int) -> None:
        tokens[..., :readout_count, :] = readout_token
        encoder.cell_embedding(
            x=x[..., start:stop, :],
            categorical_mask=categorical_mask,
            impute_mean=impute_mean,
            num_columns=num_columns,
            batch_size_limit="auto",
            out=tokens[..., readout_count:, :],
        )
        label_stop = min(stop, train_rows)
        if label_stop > start:
            tokens[..., : label_stop - start, readout_count:, :] += y_emb[
                ..., start:label_stop, None, :
            ].to(dtype)

    # A retained batch only needs the newest column summary. Other batches
    # replay the completed layers from their original input features.
    def run_batch(index: int, out: Tensor | None = None) -> Tensor:
        count = batch_sizes[index]
        start = index * batching.rows
        saved = retained[index] if index < len(retained) else None
        on_host = saved is not None and index >= gpu_batches
        flat = (
            saved
            if index < gpu_batches
            else scratch[..., : batch_elements[index]]
        )
        assert flat is not None
        tokens = flat.view(*leading, token_count, count, channels).transpose(
            -2, -3
        )
        previous = len(context_keys)
        if saved is None or previous == 0:
            embed(tokens, start, start + count)
            first_layer = 0
        else:
            if on_host:
                flat.copy_(saved, non_blocking=True)
            first_layer = previous - 1

        for i in range(first_layer, previous):
            cells = tokens[..., readout_count:, :].transpose(-2, -3)
            column_blocks[i](
                query=cells,
                key_value=context_keys[i],
                batch_size_limit="auto",
                out=cells,
            )
            final = out is not None and i == len(column_blocks) - 1
            encoder.row_blocks[i](
                query=tokens[..., :readout_count, :] if final else tokens,
                key_value=tokens,
                seqused_key_value=row_key_lengths,
                batch_size_limit="auto",
                out=out if final else tokens,
            )
        if on_host and out is None:
            assert saved is not None
            saved.copy_(flat, non_blocking=True)
        return tokens

    for i, block in enumerate(column_blocks):
        summary: tuple[Tensor, Tensor] | None = None
        for index in range(train_batches):
            tokens = run_batch(index)
            count = min(batch_sizes[index], train_rows - index * batching.rows)
            summary = block.summarize(
                tokens[..., :count, readout_count:, :].transpose(-2, -3),
                key_len=train_rows,
                summary=summary,
                batch_size_limit="auto",
            )
        assert summary is not None
        recording = cache is not None and cache.is_recording
        key_value = block.induced_key_value(
            summary, return_key_value=True if recording else "temporary"
        )
        context_keys.append(key_value)
        if cache is not None and recording:
            cache._record(
                f"row_embedding.col_block{i}", key_value, dims={-3: -5, -1: -4}
            )
        del summary

    readout = torch.empty(
        (*leading, rows, readout_count, channels), dtype=dtype, device=x.device
    )
    for index, count in enumerate(batch_sizes):
        start = index * batching.rows
        batch_readout = readout[..., start : start + count, :, :]
        run_batch(index, out=batch_readout)
        batch_readout.copy_(encoder.norm(batch_readout))
    return readout.flatten(-2)
