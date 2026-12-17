# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

from typing import Any, Literal, cast

import torch
from torch import Tensor
from torch.nn import (
    GELU,
    Embedding,
    Linear,
    ModuleList,
    Parameter,
    Sequential,
)

from sdm._attention.backends import AttentionBackend
from sdm._attention.kv_cache import KVCacheEntry
from sdm.cache import Cache
from sdm.models._token_buffer import TokenBuffer, run_column_layers
from sdm.models.tabfm.block import TabFMTransformerBlock
from sdm.models.tabfm.cell_embedding import CellEmbedding
from sdm.nn import (
    InducedTransformerBlock,
    PlanarRotation,
    RMSNorm,
    RotaryEmbedding,
)


class RowEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        channels: int,
        num_layers: int,
        num_repeats: int,
        num_col_heads: int,
        num_row_heads: int,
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
        self.y_mlp: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_mlp = Sequential(
                Linear(1, 6, **factory_kwargs),
                GELU(approximate="tanh"),
                Linear(6, channels, **factory_kwargs),
            )

        self.rope = RotaryEmbedding(
            channels=channels // num_row_heads,
            theta=100_000,
            requires_grad=False,
            **factory_kwargs,
        )

        self.col_blocks: ModuleList[ModuleList] = ModuleList()
        self.row_blocks: ModuleList[ModuleList] = ModuleList()
        for _ in range(num_repeats):
            col_layers = ModuleList(
                InducedTransformerBlock(
                    channels=channels,
                    num_inducing_points=num_inducing_points,
                    inducing_block=TabFMTransformerBlock(
                        channels=channels,
                        num_heads=num_col_heads,
                        attention_backend=attention_backend,
                        **factory_kwargs,
                    ),
                    output_block=TabFMTransformerBlock(
                        channels=channels,
                        num_heads=num_col_heads,
                        attention_backend=attention_backend,
                        **factory_kwargs,
                    ),
                    **factory_kwargs,
                )
                for _ in range(num_layers)
            )
            self.col_blocks.append(col_layers)

            row_layers = ModuleList(
                TabFMTransformerBlock(
                    channels=channels,
                    num_heads=num_row_heads,
                    rotary=PlanarRotation("interleaved"),
                    attention_backend=attention_backend,
                    **factory_kwargs,
                )
                for _ in range(num_layers)
            )
            self.row_blocks.append(row_layers)

        self.col_projections = ModuleList(
            Sequential(
                Linear(channels, channels, **factory_kwargs),
                RMSNorm(channels, eps=1e-6, **factory_kwargs),
            )
            for _ in range(num_repeats)
        )

        self.row_norms = ModuleList(
            RMSNorm(channels, eps=1e-6, **factory_kwargs)
            for _ in range(num_repeats)
        )

        self.readout_token = Parameter(
            torch.empty((num_readout_tokens, channels), **factory_kwargs)
        )
        torch.nn.init.trunc_normal_(self.readout_token, std=0.02)

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        *,
        cache: Cache | None = None,
        offload: Literal["cpu"] | None = None,
    ) -> Tensor:  # [..., R, K * D]

        *B, R, C = x.size()
        R_train = y.size(-1)
        K = self.readout_token.size(-2)
        D = self.channels

        y_emb: Tensor | None = None  # [..., R_train, D]
        if y.numel() > 0:
            if self.y_emb is not None:
                y_emb = self.y_emb(y)
            else:
                assert self.y_mlp is not None
                y_emb = self.y_mlp(y.unsqueeze(-1))

        if torch.is_grad_enabled():
            if offload is not None:
                raise RuntimeError(
                    "'offload' is only supported when gradients are disabled"
                )
            return self._forward_autograd(
                x=x,
                y_emb=y_emb,
                categorical_mask=categorical_mask,
                train_size=R_train,
                cache=cache,
            )

        buffer = TokenBuffer(
            (*B, R, K + C, D),
            dtype=torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype,
            device=x.device,
            offload=offload,
        )

        def embed(cells: Tensor, columns: slice) -> None:  # [..., N, R, D]
            self.cell_embedding(
                x,
                categorical_mask,
                columns=slice(columns.start - K, columns.stop - K),
                batch_size_limit="auto",
                out=cells.transpose(-2, -3),
            )
            if y_emb is not None:
                cells[..., :R_train, :] += y_emb.unsqueeze(-3).to(cells.dtype)

        # Rotations of the readout tokens and cells in each row:
        rotation = self.rope(K + C)  # [K + C, 1, D // H // 2]
        readout_rotation = (rotation[0][:K], rotation[1][:K])

        with buffer:
            readout = buffer.readout(K)  # [..., R, K, D]
            for i, (col_layers, col_proj, row_layers, row_norm) in enumerate(
                zip(
                    self.col_blocks,
                    self.col_projections,
                    self.row_blocks,
                    self.row_norms,
                )
            ):
                # Later repeats also attend over readout tokens column-wise.
                run_column_layers(
                    buffer,
                    [
                        (f"row_embedding.col_layer{i}.{j}", col_layer)
                        for j, col_layer in enumerate(col_layers)
                    ],
                    tokens=slice(K if i == 0 else 0, K + C),
                    key_rows=[slice(R_train)] * len(col_layers),
                    cache=cache,
                    embed=embed if i == 0 else None,
                    epilogue=lambda cells, col_proj=col_proj: cells.copy_(
                        col_proj(cells)
                    ),
                )
                y_emb = None

                first = i == 0
                last = i == len(self.row_blocks) - 1

                def update(
                    tokens: Tensor,  # [..., N, K + C, D]
                    rows: slice,
                    row_layers: ModuleList = row_layers,
                    row_norm: torch.nn.Module = row_norm,
                    first: bool = first,
                    last: bool = last,
                ) -> None:
                    if first:
                        tokens[..., :K, :] = self.readout_token.to(
                            tokens.dtype
                        )
                    x = tokens
                    for j, row_layer in enumerate(row_layers):
                        if last and j == len(row_layers) - 1:
                            x = row_layer(
                                query=x[..., :K, :],
                                key_value=x,
                                query_rotation=readout_rotation,
                                key_rotation=rotation,
                                batch_size_limit="auto",
                                out=readout[..., rows, :, :],
                            )
                        else:
                            x = row_layer(
                                query=x,
                                key_value=x,
                                query_rotation=rotation,
                                key_rotation=rotation,
                                batch_size_limit="auto",
                                out=x,
                            )
                    # Normalize in column-major storage order, since
                    # strided inputs make RMSNorm copy.
                    x = x.transpose(-2, -3)
                    x.copy_(row_norm(x))

                buffer.rows(update, store=not last)

        return readout.flatten(-2)

    def _forward_autograd(
        self,
        x: Tensor,  # [..., R, C]
        y_emb: Tensor | None,  # [..., R_train, D]
        categorical_mask: Tensor,  # [..., C]
        *,
        train_size: int,
        cache: Cache | None,
    ) -> Tensor:  # [..., R, K * D]
        *B, R, _ = x.size()
        R_train = train_size
        K = self.readout_token.size(-2)
        D = self.channels

        x = self.cell_embedding(x, categorical_mask)  # [..., R, C, D]
        if y_emb is not None:
            x[..., :R_train, :, :] += y_emb.unsqueeze(-2).to(x.dtype)

        # Rotations of the readout tokens and cells in each row:
        rotation = self.rope(K + x.size(-2))  # [K + C, 1, D // H // 2]
        readout_rotation = (rotation[0][:K], rotation[1][:K])

        for i, (col_layers, col_proj, row_layers, row_norm) in enumerate(
            zip(
                self.col_blocks,
                self.col_projections,
                self.row_blocks,
                self.row_norms,
            )
        ):
            # Column-wise induced set attention (B * C as the batch axis).
            x = x.transpose(-2, -3)
            for j, col_layer in enumerate(col_layers):
                key = f"row_embedding.col_layer{i}.{j}"
                result = col_layer(
                    query=x,  # [..., C, R, D]
                    key_value=cast(KVCacheEntry, cache[key])
                    if cache is not None and cache.is_replaying
                    else x[..., :R_train, :],
                    return_key_value=cache is not None and cache.is_recording,
                    batch_size_limit="auto",
                )  # [..., C, R, D]

                if cache is not None and cache.is_recording:
                    x, entry = result
                    # The estimators (-3) and the columns (-1) of the table
                    # in keys and values of shape `[E, C, I, H, D]`.
                    cache._record(key, entry, dims={-3: -5, -1: -4})
                else:
                    x = result
                del result

            x = col_proj(x.transpose(-2, -3))  # [..., R, C, D]
            if i == 0:  # Prepend readout tokens before row-wise attention.
                x = torch.cat(
                    [
                        self.readout_token.to(x.dtype)
                        .view(*(1,) * len(B), 1, K, D)
                        .expand(*B, R, K, D),
                        x,  # [..., R, C, D]
                    ],
                    dim=-2,
                )  # [..., R, K + C, D]

            # Row-wise attention (B * R as the batch axis).
            for j, row_layer in enumerate(row_layers):
                query, query_rotation = x, rotation
                if i == len(self.row_blocks) - 1 and j == len(row_layers) - 1:
                    query, query_rotation = x[..., :K, :], readout_rotation

                x = row_layer(
                    query=query,  # [..., R, K + C, D] or [..., R, K, D]
                    key_value=x,  # [..., R, K + C, D]
                    query_rotation=query_rotation,
                    key_rotation=rotation,
                    batch_size_limit="auto",
                )  # [..., R, K + C, D] or [..., R, K, D]

            x = row_norm(x)

        return x.flatten(-2)
