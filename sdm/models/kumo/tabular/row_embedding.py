# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

from typing import Any, Literal, cast

import torch
from torch import Tensor
from torch.nn import Embedding, Linear, ModuleList, Parameter

from sdm._attention.backends import AttentionBackend
from sdm._attention.kv_cache import KVCacheEntry
from sdm.cache import Cache
from sdm.models._token_buffer import TokenBuffer
from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.models.kumo.tabular.cell_embedding import CellEmbedding
from sdm.nn import (
    GatedLogScale,
    InducedTransformerBlock,
    LogScale,
    RMSNorm,
    RotaryEmbedding,
)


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

        self.rope = RotaryEmbedding(
            channels=channels // num_heads,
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
        offload: Literal["cpu"] | None = None,
    ) -> Tensor:  # [..., R, K * D]

        *B, R, C = x.size()
        R_train = y.size(-1)
        K = self.readout_token.size(-2)
        D = self.channels
        row_key_lengths = (
            None
            if num_columns is None
            else (K + num_columns).unsqueeze(-1).to(torch.int32)
        )

        y_emb: Tensor | None = None  # [..., R_train, D]
        if y.numel() > 0:
            if self.y_emb is not None:
                y_emb = self.y_emb(y)
            else:
                assert self.y_lin is not None
                y_emb = self.y_lin(y.unsqueeze(-1))
            if train_size is not None:
                context = torch.arange(R_train, device=y.device)
                context = context < train_size[..., None]
                y_emb = y_emb.masked_fill(~context[..., None], 0)

        if offload is not None:
            if torch.is_grad_enabled() or train_size is not None:
                raise RuntimeError(
                    "'offload' is only supported when gradients are disabled"
                )
            if y_emb is not None:
                return self._forward_offload(
                    x=x,
                    y_emb=y_emb,
                    categorical_mask=categorical_mask,
                    cache=cache,
                    num_columns=num_columns,
                    row_key_lengths=row_key_lengths,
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

        if y_emb is not None:
            x[..., :R_train, :, :] += y_emb.unsqueeze(-2).to(x.dtype)

        if buffer is not None:
            x = x.transpose(-2, -3)  # [..., C, R, D]

        # Rotations of the readout tokens and cells in each row:
        rotation = self.rope(K + C)  # [K + C, 1, D // H // 2]
        readout_rotation = (rotation[0][:K], rotation[1][:K])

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
                last = i == len(self.row_blocks) - 1
                x = row_block(
                    query=x[..., :K, :] if last else x,
                    key_value=x,
                    seqused_key_value=row_key_lengths,
                    query_rotation=readout_rotation if last else rotation,
                    key_rotation=rotation,
                    batch_size_limit="auto",
                )
            else:
                last = i == len(self.row_blocks) - 1
                buffer = row_block(
                    query=buffer[..., :K, :] if last else buffer,
                    key_value=buffer,
                    seqused_key_value=row_key_lengths,
                    query_rotation=readout_rotation if last else rotation,
                    key_rotation=rotation,
                    batch_size_limit="auto",
                    out=buffer[..., :K, :]
                    if i == len(self.row_blocks) - 1
                    else buffer,
                )

        return self.norm(buffer if buffer is not None else x).flatten(-2)

    def _forward_offload(
        self,
        x: Tensor,  # [..., R, C]
        y_emb: Tensor,  # [..., R_train, D]
        categorical_mask: Tensor,  # [..., C]
        *,
        cache: Cache | None,
        num_columns: Tensor | None,
        row_key_lengths: Tensor | None,
    ) -> Tensor:  # [..., R, K * D]
        *B, R, C = x.size()
        R_train = y_emb.size(-2)
        K = self.readout_token.size(-2)
        D = self.channels
        impute_mean = self.cell_embedding.impute_mean(
            x,
            train_size=R_train,
            cache=cache,
        )
        buffer = TokenBuffer(
            (*B, R, K + C, D),
            dtype=torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype,
            device=x.device,
            offload="cpu",
        )

        def embed(tokens: Tensor, rows: slice) -> None:  # [..., N, K + C, D]
            tokens[..., :K, :] = self.readout_token.to(tokens.dtype)
            self.cell_embedding(
                x=x[..., rows, :],
                categorical_mask=categorical_mask,
                impute_mean=impute_mean,
                num_columns=num_columns,
                batch_size_limit="auto",
                out=tokens[..., K:, :],
            )
            stop = min(rows.stop, R_train)
            if stop > rows.start:
                tokens[..., : stop - rows.start, K:, :] += y_emb[
                    ..., rows.start : stop, None, :
                ].to(tokens.dtype)

        # Column block `i` lets every cell attend to `H_i`, its column's
        # inducing points after attending to the column's context cells. Only
        # `H_i` needs whole columns, and since attention over the context rows
        # can be accumulated chunk by chunk (`summarize` merges chunks by
        # log-sum-exp), it can be built during a row pass. So instead of
        # alternating column and row passes (`2 * L` passes), pass `i`
        # streams the buffer once and, for each row chunk:
        #   1. completes column block `i - 1` with `H_{i-1}` (pass 0 embeds
        #      the cells instead),
        #   2. runs row block `i - 1` (none in pass 0), and
        #   3. accumulates the chunk's context rows into `H_i` (none in the
        #      last pass).
        # `H_i` is complete when pass `i` ends, ready for pass `i + 1`, which
        # gives `L + 1` passes in total.
        L = len(self.row_blocks)
        col_blocks = cast(list[InducedTransformerBlock], self.col_blocks)
        rotation = self.rope(K + C)  # [K + C, 1, D // H // 2]
        readout_rotation = (rotation[0][:K], rotation[1][:K])
        recording = cache is not None and cache.is_recording
        with buffer:
            readout = buffer.readout(K)  # [..., R, K, D]
            key_value: KVCacheEntry | None = None
            for i in range(L + 1):
                summary: tuple[Tensor, Tensor] | None = None

                def update(
                    tokens: Tensor,  # [..., N, K + C, D]
                    rows: slice,
                    i: int = i,
                    key_value: KVCacheEntry | None = key_value,
                ) -> None:
                    nonlocal summary
                    if i == 0:
                        embed(tokens, rows)
                    else:
                        cells = tokens[..., K:, :].transpose(-2, -3)
                        col_blocks[i - 1](
                            query=cells,  # [..., C, N, D]
                            key_value=key_value,
                            batch_size_limit="auto",
                            out=cells,
                        )
                        self.row_blocks[i - 1](
                            query=tokens[..., :K, :] if i == L else tokens,
                            key_value=tokens,
                            seqused_key_value=row_key_lengths,
                            query_rotation=readout_rotation
                            if i == L
                            else rotation,
                            key_rotation=rotation,
                            batch_size_limit="auto",
                            out=readout[..., rows, :, :] if i == L else tokens,
                        )
                    stop = min(rows.stop, R_train) - rows.start
                    if i < L and stop > 0:
                        summary = col_blocks[i].summarize(
                            tokens[..., :stop, K:, :].transpose(-2, -3),
                            key_len=R_train,
                            summary=summary,
                            batch_size_limit="auto",
                        )

                buffer.rows(update, load=i > 0, store=i < L)
                if i < L:
                    assert summary is not None
                    key_value = col_blocks[i].induced_key_value(
                        summary,
                        return_key_value=True if recording else "temporary",
                    )
                    if cache is not None and cache.is_recording:
                        cache._record(
                            f"row_embedding.col_block{i}",
                            key_value,
                            dims={-3: -5, -1: -4},
                        )

        return self.norm(readout).flatten(-2)
