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

from collections.abc import Sequence
from functools import partial
from typing import Any, cast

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

from sdm.cache import Cache, KVCacheEntry
from sdm.models._offload import (
    _ColumnStep,
    _HostWorkspace,
    _RowStep,
    run_passes,
)
from sdm.models.tabfm.block import TabFMTransformerBlock
from sdm.models.tabfm.cell_embedding import CellEmbedding
from sdm.nn import InducedTransformerBlock, RMSNorm, RotaryEmbedding
from sdm.nn.attention_backend import AttentionBackend, _output_dtype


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

        rope = RotaryEmbedding(
            channels=channels // num_row_heads,
            layout="interleaved",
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
                    rope=rope,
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
        workspace: _HostWorkspace | None = None,
    ) -> Tensor:  # [..., R, K * D]

        if workspace is not None and x.numel() and y.numel():
            return self._forward_offload(
                x=x,
                y=y,
                categorical_mask=categorical_mask,
                cache=cache,
                workspace=workspace,
            ).flatten(-2)

        *B, R, C = x.size()
        R_train = y.size(-1)
        K = self.readout_token.size(-2)
        D = self.channels

        buffer: Tensor | None = None
        if torch.is_grad_enabled():
            x = self.cell_embedding(x, categorical_mask)  # [..., R, C, D]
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
                x,
                categorical_mask,
                batch_size_limit="auto",
                out=buffer[..., K:, :],
            )

        if y.numel() > 0:
            y_emb = self._embed_labels(y)  # [..., R_train, 1, D]
            x[..., :R_train, :, :] += y_emb.to(x.dtype)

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
                    out=None if buffer is None else x,
                )  # [..., C, R, D]

                if cache is not None and cache.is_recording:
                    x, entry = result
                    # The estimators (-3) and the columns (-1) of the table
                    # in keys and values of shape `[E, C, I, H, D]`.
                    cache._record(key, entry, dims={-3: -5, -1: -4})
                else:
                    x = result
                del result

            if buffer is None:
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
            else:
                x.copy_(col_proj(x))  # NOTE Double peak memory.
                x = buffer  # [..., R, K + C, D]

            # Row-wise attention (B * R as the batch axis).
            for j, row_layer in enumerate(row_layers):
                query = x
                if i == len(self.row_blocks) - 1 and j == len(row_layers) - 1:
                    query = x[..., :K, :]

                x = row_layer(
                    query=query,  # [..., R, K + C, D] or [..., R, K, D]
                    key_value=x,  # [..., R, K + C, D]
                    batch_size_limit="auto",
                    out=None if buffer is None else query,
                )  # [..., R, K + C, D] or [..., R, K, D]

            if buffer is None:
                x = row_norm(x)
            else:
                x.copy_(row_norm(x))  # NOTE Double peak memory.

        return x.flatten(-2)

    def _embed_labels(
        self,
        y: Tensor,  # [..., R_train]
    ) -> Tensor:  # [..., R_train, 1, D]
        if self.y_emb is not None:
            return self.y_emb(y).unsqueeze(-2)
        assert self.y_mlp is not None
        return self.y_mlp(y.unsqueeze(-1)).unsqueeze(-2)

    def _forward_offload(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        cache: Cache | None,
        workspace: _HostWorkspace,
    ) -> Tensor:  # [..., R, K, D]
        *B, R, C = x.size()
        R_train = y.size(-1)
        K = self.readout_token.size(-2)
        D = self.channels
        last = len(self.row_blocks) - 1, len(self.row_blocks[-1]) - 1
        readout = x.new_empty((*B, R, K, D), dtype=_output_dtype(x))
        categorical_mask = categorical_mask.expand(*B, C)

        def embed(
            index: tuple[int, ...],
            rows: slice,
            tokens: Tensor,
            columns: slice = slice(None),
        ) -> None:
            # Row chunks include space for the readout tokens.
            if columns.start is None:
                tokens = tokens[:, K:, :]
            self.cell_embedding(
                x[index][rows],
                categorical_mask[index],
                columns=columns,
                batch_size_limit="auto",
                out=tokens,
            )
            if rows.start < R_train:
                y_emb = self._embed_labels(y[index][rows])  # [N, 1, D]
                tokens += y_emb.to(tokens.dtype)

        def project(
            i: int,
            index: tuple[int, ...],
            rows: slice,
            tokens: Tensor,  # [N, K + C, D]
        ) -> None:
            # Later repeats also attend over the readout tokens per column.
            if i == 0:
                tokens[:, :K, :] = self.readout_token.to(tokens.dtype)
                tokens = tokens[:, K:, :]
            tokens.copy_(self.col_projections[i](tokens))

        def row_step(
            i: int,
            j: int,
            index: tuple[int, ...],
            rows: slice,
            tokens: Tensor,  # [N, K + C, D]
        ) -> None:
            self.row_blocks[i][j](
                query=tokens[:, :K, :] if (i, j) == last else tokens,
                key_value=tokens,
                batch_size_limit="auto",
                out=readout[index][rows] if (i, j) == last else tokens,
            )

        def norm(
            i: int,
            index: tuple[int, ...],
            rows: slice,
            tokens: Tensor,  # [N, K + C, D]
        ) -> None:
            out = readout[index][rows] if i == last[0] else tokens
            out.copy_(self.row_norms[i](out))

        program: list[_RowStep | _ColumnStep] = [embed]
        for i, layers in enumerate(self.col_blocks):
            col_layers = cast(Sequence[InducedTransformerBlock], layers)
            columns = slice(K if i == 0 else 0, None)
            program += [(layer, columns) for layer in col_layers]
            program.append(partial(project, i))
            program += [
                partial(row_step, i, j) for j in range(len(self.row_blocks[i]))
            ]
            program.append(partial(norm, i))

        entries = run_passes(
            program=program,
            embed_columns=embed,
            batch_shape=tuple(B),
            rows=R,
            context_rows=R_train,
            row_shape=(K + C, D),
            dtype=readout.dtype,
            device=x.device,
            workspace=workspace,
            return_key_value=cache is not None and cache.is_recording,
        )
        if cache is not None and cache.is_recording:
            layers = [
                (i, j)
                for i, col_layers in enumerate(self.col_blocks)
                for j in range(len(col_layers))
            ]
            for (i, j), entry in zip(layers, entries, strict=True):
                # `[E, C, I, H, D]`
                cache._record(
                    f"row_embedding.col_layer{i}.{j}",
                    entry,
                    dims={-3: -5, -1: -4},
                )
        return readout
