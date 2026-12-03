# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

import itertools
import math
from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import Embedding, Linear, ModuleList, Parameter

from sdm._memory import resident_rows, rows_per_chunk
from sdm._offload import OffloadedTensor, active_workspace
from sdm.cache import Cache, KVCacheDType, KVCacheEntry
from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.models.kumo.tabular.cell_embedding import CellEmbedding
from sdm.nn import (
    AttentionState,
    GatedLogScale,
    InducedTransformerBlock,
    LogScale,
    RMSNorm,
    RotaryEmbedding,
)
from sdm.nn.attention import _new_like
from sdm.nn.attention_backend import AttentionBackend


class RowEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        group_size: int,
        num_frequencies: int,
        num_inducing_points: int,
        num_readout_tokens: int,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.channels = channels

        self.cell_embedding = CellEmbedding(
            channels=channels,
            group_size=group_size,
            num_frequencies=num_frequencies,
            **factory_kwargs,
        )

        self.y_emb: torch.nn.Module | None = None
        self.y_lin: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_lin = Linear(1, channels, bias=False, **factory_kwargs)

        self.readout_token = Parameter(
            torch.empty(num_readout_tokens, channels, **factory_kwargs)
        )
        torch.nn.init.trunc_normal_(self.readout_token, std=0.02)

        rope = RotaryEmbedding(
            channels=channels // num_heads,
            layout="split_half",
            theta=100_000,
            requires_grad=False,
            **factory_kwargs,
        )

        self.col_blocks = ModuleList(
            InducedTransformerBlock(
                channels=channels,
                num_inducing_points=num_inducing_points,
                inducing_block=KumoTabularTransformerBlock(
                    channels=channels,
                    num_heads=num_heads,
                    query_scaling=LogScale(
                        num_heads=num_heads,
                        **factory_kwargs,
                    ),
                    attention_backend=attention_backend,
                    **factory_kwargs,
                ),
                output_block=KumoTabularTransformerBlock(
                    channels=channels,
                    num_heads=num_heads,
                    query_scaling=None,
                    attention_backend=attention_backend,
                    **factory_kwargs,
                ),
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.row_blocks = ModuleList(
            KumoTabularTransformerBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=GatedLogScale(
                    channels=channels // num_heads,
                    num_heads=num_heads,
                    hidden_channels=64,
                    **factory_kwargs,
                ),
                rope=rope,
                attention_backend=attention_backend,
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(channels, **factory_kwargs)

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        *,
        cache: Cache | None = None,
        num_columns: Tensor | None = None,
        train_size: Tensor | None = None,
        offload: bool = False,
    ) -> Tensor:  # [..., R, K * D]

        if offload:
            # Offloading supports neither padded columns nor padded rows:
            assert num_columns is None
            assert train_size is None
            out = self._forward_offload(x, y, categorical_mask, cache=cache)
            return self.norm(out).flatten(-2)

        *B, R, C = x.size()
        R_train = y.size(-1)
        K = self.readout_token.size(-2)
        D = self.channels
        row_key_lengths = (
            None
            if num_columns is None
            else (K + num_columns).unsqueeze(-1).to(torch.int32)
        )

        buffer: Tensor | None = None
        if torch.is_grad_enabled() or train_size is not None:
            x = self.cell_embedding(
                x=x,
                categorical_mask=categorical_mask,
                train_size=R_train if train_size is None else train_size,
                num_columns=num_columns,
                cache=cache,
            )  # [..., R, C, D]
        else:
            buffer = torch.empty(
                (*B, R, K + C, D),
                device=x.device,
                dtype=torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else x.dtype,
            )
            buffer[..., :K, :] = self.readout_token.to(buffer.dtype)
            x = self.cell_embedding(
                x=x,
                categorical_mask=categorical_mask,
                train_size=R_train if train_size is None else train_size,
                num_columns=num_columns,
                cache=cache,
                batch_size_limit="auto",
                out=buffer[..., K:, :],
            )

        if y.numel() > 0:
            y_emb = self._embed_labels(y)  # [..., R_train, 1, D]
            if train_size is not None:
                context = torch.arange(R_train, device=y.device)
                context = context < train_size[..., None]
                y_emb = y_emb.masked_fill(~context[..., None, None], 0)
            x[..., :R_train, :, :] += y_emb.to(x.dtype)

        if buffer is not None:
            x = x.transpose(-2, -3)  # [..., C, R, D]

        for i, (col_block, row_block) in enumerate(
            zip(self.col_blocks, self.row_blocks)
        ):
            if buffer is None:
                if i > 0:
                    readout_token, x = x.split([K, x.size(-2) - K], dim=-2)
                    readout_token = readout_token.clone()
                else:
                    readout_token = self.readout_token
                    readout_token = readout_token.view(*(1,) * len(B), 1, K, D)
                    readout_token = readout_token.expand(*B, R, K, D)
                x = x.transpose(-2, -3)  # [..., C, R, D]

            key = f"row_embedding.col_block{i}"
            result = col_block(
                query=x,
                key_value=cast(KVCacheEntry, cache[key])
                if cache is not None and cache.is_replaying
                else x[..., :R_train, :],
                seqused_key_value=None
                if train_size is None
                else train_size.unsqueeze(-1),
                return_key_value=cache is not None and cache.is_recording,
                kv_cache_dtype=None
                if cache is None
                else cache.kv_cache_dtype.get("row_embedding"),
                batch_size_limit="auto",
                out=None if buffer is None else x,
            )

            if cache is not None and cache.is_recording:
                x, entry = result
                # The estimators (-3) and the columns (-1) of the table in
                # keys and values of shape `[E, C, I, H, D]`.
                cache._record(key, entry, dims={-3: -5, -1: -4})
            else:
                x = result
            del result

            if buffer is None:
                x = torch.cat(
                    [readout_token.to(x.dtype), x.transpose(-2, -3)],
                    dim=-2,
                )
                x = row_block(
                    query=x[..., :K, :]
                    if i == len(self.row_blocks) - 1
                    else x,
                    key_value=x,
                    seqused_key_value=row_key_lengths,
                    batch_size_limit="auto",
                )
            else:
                buffer = row_block(
                    query=buffer[..., :K, :]
                    if i == len(self.row_blocks) - 1
                    else buffer,
                    key_value=buffer,
                    seqused_key_value=row_key_lengths,
                    batch_size_limit="auto",
                    out=buffer[..., :K, :]
                    if i == len(self.row_blocks) - 1
                    else buffer,
                )

        return self.norm(buffer if buffer is not None else x).flatten(-2)

    def _embed_labels(
        self,
        y: Tensor,  # [..., R_train]
    ) -> Tensor:  # [..., R_train, 1, D]
        if self.y_emb is not None:
            return self.y_emb(y).unsqueeze(-2)
        assert self.y_lin is not None
        return self.y_lin(y.unsqueeze(-1)).unsqueeze(-2)

    def _forward_offload(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        cache: Cache | None,
    ) -> Tensor:  # [..., R, K, D]
        # Given the keys and values of the column blocks, every row depends
        # only on itself. Context rows build them in passes over offloaded
        # tokens, and query rows replay them.
        *B, R, C = x.size()
        R_train = y.size(-1)
        K = self.readout_token.size(-2)
        D = self.channels
        L = len(self.col_blocks)
        keys = [f"row_embedding.col_block{i}" for i in range(L)]
        readout = x.new_empty(
            (*B, R, K, D),
            dtype=torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype,
        )

        if cache is not None and cache.is_replaying:
            self._replay_rows(
                x=x,
                categorical_mask=categorical_mask,
                impute_mean=self.cell_embedding.impute_mean(
                    x=x,
                    train_size=None,
                    cache=cache,
                ),
                entries=[cast(KVCacheEntry, cache[key]) for key in keys],
                out=readout,
            )
            return readout

        impute_mean = self.cell_embedding.impute_mean(
            x=x,
            train_size=R_train,
            cache=cache,
        )  # [..., 1, C]
        categorical_mask = categorical_mask.expand(*B, C)
        recording = cache is not None and cache.is_recording
        kv_cache_dtype = None
        if cache is not None:
            kv_cache_dtype = cache.kv_cache_dtype.get("row_embedding")

        # Chunks and resident rows are sized once for all leading indices.
        # Next to the resident rows, the passes allocate the chunk buffers,
        # the keys and values of one leading index and of the recorded ones,
        # and the float32 summary with its merge:
        row_bytes = (K + C) * D * readout.dtype.itemsize
        step = rows_per_chunk(
            rows=R_train,
            row_bytes=row_bytes,
            device=x.device,
        )
        col_block = cast(InducedTransformerBlock, self.col_blocks[0])
        M = col_block.inducing_points.size(0)
        entry_bytes = L * 2 * C * M * D * readout.dtype.itemsize
        extra_bytes = OffloadedTensor.num_slots * step * row_bytes
        extra_bytes += entry_bytes * (math.prod(B) + 1 if recording else 1)
        extra_bytes += 3 * C * M * D * 4
        resident = resident_rows(
            rows=R_train,
            row_bytes=row_bytes,
            extra_bytes=extra_bytes,
            device=x.device,
        )

        # Leading indices, such as estimators and codes, run one at a time:
        recorded: list[KVCacheEntry] = []
        for index in itertools.product(*map(range, B)):
            entries = self._embed_context(
                x=x[index][:R_train],
                y=y[index],
                categorical_mask=categorical_mask[index],
                impute_mean=impute_mean[index],
                step=step,
                resident=resident,
                kv_cache_dtype=kv_cache_dtype,
                out=readout[index][:R_train],
            )
            self._replay_rows(
                x=x[index][R_train:],
                categorical_mask=categorical_mask[index],
                impute_mean=impute_mean[index],
                entries=entries,
                out=readout[index][R_train:],
            )

            if recording:
                if not recorded:
                    # Keep the memory layout of quantized keys and values:
                    recorded = [
                        entry._apply_tensor(
                            lambda t: _new_like(t[None], math.prod(B)).view(
                                *B, *t.size()
                            )
                        )
                        for entry in entries
                    ]
                for full, entry in zip(recorded, entries, strict=True):
                    for tensor, part in zip(
                        full._tensors(), entry._tensors(), strict=True
                    ):
                        tensor[index] = part
            del entries

        if cache is not None and recording:
            for key, entry in zip(keys, recorded, strict=True):
                # The estimators (-3) and the columns (-1) of the table in
                # keys and values of shape `[E, C, I, H, D]`.
                cache._record(key, entry, dims={-3: -5, -1: -4})
        return readout

    def _embed_context(
        self,
        x: Tensor,  # [R_train, C]
        y: Tensor,  # [R_train]
        categorical_mask: Tensor,  # [C]
        impute_mean: Tensor,  # [1, C]
        step: int,
        resident: int,
        kv_cache_dtype: KVCacheDType | None,
        out: Tensor,  # [R_train, K, D]
    ) -> list[KVCacheEntry]:  # [C, M, H, D // H] per layer
        # Column block `p` summarizes the context rows after row block `p - 1`
        # into keys and values. The rows take L + 1 passes over the offloaded
        # tokens: pass `p` embeds the rows (p <= 1) or loads them, runs layer
        # `p - 1` with its keys and values, and folds the rows into the
        # summary of column block `p`, which is complete after the pass.
        R, C = x.size()
        K = self.readout_token.size(-2)
        D = self.channels
        L = len(self.col_blocks)
        col_blocks = cast(Sequence[InducedTransformerBlock], self.col_blocks)

        entries: list[KVCacheEntry] = []
        with OffloadedTensor(
            rows=R,
            row_shape=(K + C, D),
            dtype=out.dtype,
            device=x.device,
            rows_per_chunk=step,
            resident_rows=resident,
            workspace=active_workspace(),
        ) as offloaded:
            for p in range(L + 1):
                last = p == L
                state: AttentionState | None = None
                for rows, tokens in offloaded.chunks(
                    load=p >= 2,
                    store=1 <= p < L,
                ):  # [N, K + C, D]
                    if p <= 1:
                        self._embed_rows(
                            x=x[rows],
                            categorical_mask=categorical_mask,
                            impute_mean=impute_mean,
                            tokens=tokens,
                        )
                        y_emb = self._embed_labels(y[rows])  # [N, 1, D]
                        tokens[:, K:, :] += y_emb.to(out.dtype)
                    if p >= 1:
                        self._apply_layer(
                            i=p - 1,
                            tokens=tokens,
                            entry=entries[p - 1],
                            out=out[rows] if last else None,
                        )
                    if not last:
                        state = col_blocks[p].partial_induce(
                            key_value=tokens[:, K:, :].transpose(0, 1),
                            state=state,
                            key_len=R,
                            batch_size_limit="auto",
                        )  # [C, M, H, D // H]

                if not last:
                    if state is None:  # Without context rows.
                        state = col_blocks[p].partial_induce(
                            key_value=out.new_empty((C, 0, D)),
                            key_len=0,
                            batch_size_limit="auto",
                        )
                    entries.append(
                        col_blocks[p].finish_induce(
                            state,
                            kv_cache_dtype=kv_cache_dtype,
                        )
                    )

        return entries

    def _replay_rows(
        self,
        x: Tensor,  # [..., R, C]
        categorical_mask: Tensor,  # [..., C]
        impute_mean: Tensor,  # [..., 1, C]
        entries: Sequence[KVCacheEntry],
        out: Tensor,  # [..., R, K, D]
    ) -> None:
        # Every row depends only on itself given the keys and values of the
        # column blocks, so chunks of rows run through all layers in turn,
        # and only the readout tokens of all rows are kept.
        *B, R, C = x.size()
        K = self.readout_token.size(-2)
        D = self.channels

        step = rows_per_chunk(
            rows=R,
            row_bytes=math.prod(B) * (K + C) * D * out.dtype.itemsize,
            device=x.device,
        )
        buffer = x.new_empty((*B, min(step, R), K + C, D), dtype=out.dtype)
        for start in range(0, R, step):
            end = min(start + step, R)
            tokens = buffer[..., : end - start, :, :]
            self._embed_rows(
                x=x[..., start:end, :],
                categorical_mask=categorical_mask,
                impute_mean=impute_mean,
                tokens=tokens,
            )
            for i, entry in enumerate(entries):
                last = i == len(entries) - 1
                self._apply_layer(
                    i=i,
                    tokens=tokens,
                    entry=entry,
                    out=out[..., start:end, :, :] if last else None,
                )

    def _embed_rows(
        self,
        x: Tensor,  # [..., N, C]
        categorical_mask: Tensor,  # [..., C]
        impute_mean: Tensor,  # [..., 1, C]
        tokens: Tensor,  # [..., N, K + C, D]
    ) -> None:
        # Writes the readout tokens and the cell embeddings of the rows.
        K = self.readout_token.size(-2)
        tokens[..., :K, :] = self.readout_token.to(tokens.dtype)
        self.cell_embedding(
            x=x,
            categorical_mask=categorical_mask,
            impute_mean=impute_mean,
            batch_size_limit="auto",
            out=tokens[..., K:, :],
        )

    def _apply_layer(
        self,
        i: int,
        tokens: Tensor,  # [..., N, K + C, D]
        entry: KVCacheEntry,  # [..., C, M, H, D // H]
        out: Tensor | None,  # [..., N, K, D]
    ) -> None:
        # Runs layer `i` on the tokens of the rows, with the keys and values
        # of its column block. Given `out`, the row block updates only the
        # readout tokens, into `out`; otherwise, all tokens in place.
        K = self.readout_token.size(-2)
        cells = tokens[..., K:, :].transpose(-2, -3)  # [..., C, N, D]
        self.col_blocks[i](
            query=cells,
            key_value=entry,
            batch_size_limit="auto",
            out=cells,
        )
        self.row_blocks[i](
            query=tokens if out is None else tokens[..., :K, :],
            key_value=tokens,
            batch_size_limit="auto",
            out=tokens if out is None else out,
        )
