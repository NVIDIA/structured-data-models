# Portions derived from Causilo:
# Copyright 2026 Nums AI Inc.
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
from torch.nn import Embedding, Linear, ModuleList, Parameter, Sequential

from sdm.cache import Cache, KVCacheEntry
from sdm.models.causilov1_5.block import (
    BoundedQASSMax,
    CausiloV1_5TransformerBlock,
)
from sdm.models.causilov1_5.cell_embedding import CellEmbedding
from sdm.nn import InducedTransformerBlock, RMSNorm, SwiGLU


class RowLayer(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        num_readout_tokens: int,
        final: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.num_readout_tokens = num_readout_tokens
        self.final = final

        def block() -> CausiloV1_5TransformerBlock:
            return CausiloV1_5TransformerBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=BoundedQASSMax(
                    channels=channels // num_heads,
                    num_heads=num_heads,
                    **factory_kwargs,
                ),
                mlp=False,
                **factory_kwargs,
            )

        self.gather = block()
        self.broadcast = block()
        # Only the readout tokens get a feed-forward.
        self.mlp = Sequential(
            RMSNorm(channels, eps=1e-5, **factory_kwargs),
            SwiGLU(channels, 2 * channels, **factory_kwargs),
        )

    def forward(
        self,
        x: Tensor,  # [..., K + C, D], readout tokens first
        *,
        batch_size_limit: int | Literal["auto"] | None = None,
        inplace: bool = False,
    ) -> Tensor:  # [..., K + C, D], or [..., K, D] in the final layer
        if inplace:
            return self._forward_inplace(x, batch_size_limit)

        K = self.num_readout_tokens
        readout_token = x[..., :K, :]
        if self.final:
            # Gather twice into the readout tokens; the cells stay as they are.
            for block in (self.broadcast, self.gather):
                context = torch.cat([readout_token, x[..., K:, :]], dim=-2)
                readout_token = block(
                    readout_token,
                    key_value=context,
                    batch_size_limit=batch_size_limit,
                )
            return readout_token + self.mlp(readout_token)

        # Gather into the readout tokens from the readout tokens and cells,
        # then broadcast the gathered readout tokens back to all of them.
        readout_token = self.gather(
            readout_token,
            key_value=x,
            batch_size_limit=batch_size_limit,
        )
        x = torch.cat([readout_token, x[..., K:, :]], dim=-2)
        x = self.broadcast(
            x,
            key_value=readout_token,
            batch_size_limit=batch_size_limit,
        )
        readout_token = x[..., :K, :]
        readout_token = readout_token + self.mlp(readout_token)
        return torch.cat([readout_token, x[..., K:, :]], dim=-2)

    def _forward_inplace(
        self,
        x: Tensor,  # [..., K + C, D]
        batch_size_limit: int | Literal["auto"] | None,
    ) -> Tensor:
        # The same steps, writing into `x`. Each block projects its keys and
        # values before it writes its output.
        readout_token = x[..., : self.num_readout_tokens, :]
        if self.final:
            for block in (self.broadcast, self.gather):
                block(
                    readout_token,
                    key_value=x,
                    batch_size_limit=batch_size_limit,
                    out=readout_token,
                )
        else:
            self.gather(
                readout_token,
                key_value=x,
                batch_size_limit=batch_size_limit,
                out=readout_token,
            )
            self.broadcast(
                x,
                key_value=readout_token,
                batch_size_limit=batch_size_limit,
                out=x,
            )
        readout_token += self.mlp(readout_token)
        return readout_token if self.final else x


# TODO: This is very close to Kumo Tabular's `RowEmbedding` (no RoPE, and
# different cell embedding and layer stacks); consider a shared abstraction.
class RowEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        channels: int,
        num_layers: int,
        num_col_heads: int,
        num_row_heads: int,
        num_frequencies: int,
        num_rank_frequencies: int,
        num_inducing_points: int,
        num_readout_tokens: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.channels = channels

        self.cell_embedding = CellEmbedding(
            channels=channels,
            num_frequencies=num_frequencies,
            num_rank_frequencies=num_rank_frequencies,
            **factory_kwargs,
        )

        self.y_emb: torch.nn.Module | None = None
        self.y_lin: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_lin = Linear(1, channels, **factory_kwargs)

        self.readout_token = Parameter(
            torch.empty(num_readout_tokens, channels, **factory_kwargs)
        )
        torch.nn.init.trunc_normal_(self.readout_token, std=0.02)

        self.col_blocks = ModuleList(
            InducedTransformerBlock(
                channels=channels,
                num_inducing_points=num_inducing_points,
                inducing_block=CausiloV1_5TransformerBlock(
                    channels=channels,
                    num_heads=num_col_heads,
                    query_scaling=BoundedQASSMax(
                        channels=channels // num_col_heads,
                        num_heads=num_col_heads,
                        **factory_kwargs,
                    ),
                    **factory_kwargs,
                ),
                output_block=CausiloV1_5TransformerBlock(
                    channels=channels,
                    num_heads=num_col_heads,
                    query_scaling=None,
                    **factory_kwargs,
                ),
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.row_blocks = ModuleList(
            RowLayer(
                channels=channels,
                num_heads=num_row_heads,
                num_readout_tokens=num_readout_tokens,
                final=i == num_layers - 1,
                **factory_kwargs,
            )
            for i in range(num_layers)
        )
        self.norm = RMSNorm(channels, eps=1e-5, **factory_kwargs)

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        *,
        cache: Cache | None = None,
    ) -> Tensor:  # [..., R, K * D]
        *B, R, C = x.size()
        R_train = y.size(-1)
        K = self.readout_token.size(-2)
        D = self.channels

        # Without gradients, write every stage into one preallocated buffer.
        inplace = not torch.is_grad_enabled()
        if inplace:
            # Unlike Kumo, keep the buffer in the input dtype under autocast:
            # upstream carries its residual stream in float32 between stages.
            buffer = x.new_empty((*B, R, K + C, D))
            buffer[..., :K, :] = self.readout_token.to(buffer.dtype)
            self.cell_embedding(
                x,
                train_size=R_train,
                cache=cache,
                batch_size_limit="auto",
                out=buffer[..., K:, :],
            )
            x = buffer  # [..., R, K + C, D]
        else:
            cells = self.cell_embedding(x, train_size=R_train, cache=cache)
            readout_token = self.readout_token.expand(*B, R, K, D)
            x = torch.cat([readout_token, cells], dim=-2)  # [..., R, K + C, D]

        if y.numel() > 0:
            if self.y_emb is not None:
                y_emb = self.y_emb(y)  # [..., R_train, D]
            else:
                assert self.y_lin is not None
                y_emb = self.y_lin(y.unsqueeze(-1))  # [..., R_train, D]
            x[..., :R_train, K:, :] += y_emb.unsqueeze(-2).to(x.dtype)

        for i, (col_block, row_block) in enumerate(
            zip(self.col_blocks, self.row_blocks)
        ):
            cells = x[..., K:, :].transpose(-2, -3)  # [..., C, R, D]
            key = f"row_embedding.col_block{i}"
            result = col_block(
                query=cells,
                key_value=cast(KVCacheEntry, cache[key])
                if cache is not None and cache.is_replaying
                else cells[..., :R_train, :],
                return_key_value=cache is not None and cache.is_recording,
                kv_cache_format=None
                if cache is None
                else cache.kv_cache_format.get("row_embedding"),
                batch_size_limit="auto",
                out=cells if inplace else None,
            )
            if cache is not None and cache.is_recording:
                cells, cache[key] = result
            else:
                cells = result
            del result

            if not inplace:
                x = torch.cat([x[..., :K, :], cells.transpose(-2, -3)], dim=-2)
            x = row_block(x, batch_size_limit="auto", inplace=inplace)

        # Keep float32 readout tokens in float32 for the prediction layers.
        with torch.autocast(x.device.type, enabled=False):
            return self.norm(x).flatten(-2)
