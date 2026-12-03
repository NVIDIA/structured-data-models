# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

import math
from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import Embedding, Linear, ModuleList, Parameter

from sdm._memory import rows_per_chunk
from sdm.cache import Cache, KVCacheEntry
from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.models.kumo.tabular.cell_embedding import CellEmbedding
from sdm.nn import (
    GatedLogScale,
    InducedTransformerBlock,
    LogScale,
    RMSNorm,
    RotaryEmbedding,
)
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

        if offload and cache is not None and cache.is_replaying:
            # Offloading supports neither padded columns nor padded rows:
            assert num_columns is None
            assert train_size is None
            out = self._replay_rows(
                x=x,
                categorical_mask=categorical_mask,
                impute_mean=self.cell_embedding.impute_mean(
                    x=x,
                    train_size=None,
                    cache=cache,
                ),
                entries=[
                    cast(KVCacheEntry, cache[f"row_embedding.col_block{i}"])
                    for i in range(len(self.col_blocks))
                ],
            )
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
            if self.y_emb is not None:
                y_emb = self.y_emb(y).unsqueeze(-2)  # [..., R_train, 1, D]
            else:
                assert self.y_lin is not None
                y_emb = self.y_lin(y.unsqueeze(-1)).unsqueeze(-2)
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

    def _replay_rows(
        self,
        x: Tensor,  # [..., R, C]
        categorical_mask: Tensor,  # [..., C]
        impute_mean: Tensor,  # [..., 1, C]
        entries: Sequence[KVCacheEntry],
    ) -> Tensor:  # [..., R, K, D]
        # Every row depends only on itself given the keys and values of the
        # column blocks, so chunks of rows run through all layers in turn,
        # and only the readout tokens of all rows are kept.
        *B, R, C = x.size()
        K = self.readout_token.size(-2)
        D = self.channels
        dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )

        readout = x.new_empty((*B, R, K, D), dtype=dtype)
        step = rows_per_chunk(
            rows=R,
            row_bytes=math.prod(B) * (K + C) * D * dtype.itemsize,
            device=x.device,
        )
        buffer = x.new_empty((*B, min(step, R), K + C, D), dtype=dtype)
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
                    out=readout[..., start:end, :, :] if last else None,
                )

        return readout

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
