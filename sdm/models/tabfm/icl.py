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

from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import GELU, Embedding, Linear, ModuleList, RMSNorm, Sequential

from sdm.cache import Cache, KVCacheEntry, QuantizedTensor
from sdm.models.tabfm.block import TabFMTransformerBlock
from sdm.nn.attention_backend import AttentionBackend, AttentionBackendName


class ICLBlock(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        out_channels: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        backend: AttentionBackendName | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.y_emb: torch.nn.Module | None = None
        self.y_mlp: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_mlp = Sequential(
                Linear(1, 2 * channels, **factory_kwargs),
                GELU(approximate="tanh"),
                Linear(2 * channels, channels, **factory_kwargs),
            )

        self.layers = ModuleList(
            TabFMTransformerBlock(
                channels=channels,
                num_heads=num_heads,
                backend=backend,
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )

        self.norm = RMSNorm(channels, eps=1e-6, **factory_kwargs)
        self.head = Sequential(
            Linear(channels, 2 * channels, **factory_kwargs),
            GELU(approximate="tanh"),
            Linear(2 * channels, out_channels, **factory_kwargs),
        )

    def forward(
        self,
        x: Tensor,  # [..., R, D]
        y: Tensor,  # [..., R_train]
        *,
        cache: Cache | None = None,
    ) -> Tensor:  # [..., R_test, out_channels]
        R_train = y.size(-1)

        if y.numel() > 0:
            if self.y_emb is not None:
                y_emb = self.y_emb(y)  # [..., R_train, D]
            else:
                assert self.y_mlp is not None
                y_emb = self.y_mlp(y.unsqueeze(-1))  # [..., R_train, D]
            x[..., :R_train, :] += y_emb.to(x.dtype)

        for i, layer in enumerate(self.layers):
            key = f"icl_block.layer{i}"
            last_layer = i == len(self.layers) - 1
            if (
                cache is None
                and cast(TabFMTransformerBlock, layer).attn.kv_cache_dtype
                is not None
                and not torch.is_grad_enabled()
            ):
                # Quantized keys and values come from the context rows alone,
                # as in `fit`, and the test rows attend to them after.
                rows = 0 if last_layer else R_train
                _, entry = layer(
                    query=x[..., :rows, :],
                    key_value=x[..., :R_train, :],
                    return_key_value=True,
                    out=x[..., :rows, :],
                )
                if last_layer and isinstance(entry.key, QuantizedTensor):
                    entry = entry._replace(
                        query_scale=cast(
                            TabFMTransformerBlock, layer
                        )._query_scale(x[..., :R_train, :], key_len=R_train)
                    )
                x_test = layer(
                    query=x[..., R_train:, :],
                    key_value=entry,
                    out=x[..., R_train:, :],
                )
                if last_layer:
                    x = x_test
                continue

            result = layer(
                query=x[..., R_train:, :] if last_layer else x,
                key_value=(
                    cast(KVCacheEntry, cache[key])
                    if cache is not None and cache.is_replaying
                    else x[..., :R_train, :]
                ),
                return_key_value=cache is not None and cache.is_recording,
                kv_cache_dtype=None if cache is None else cache.kv_cache_dtype,
                out=None
                if torch.is_grad_enabled()
                else x[..., R_train:, :]
                if last_layer
                else x,
            )  # [..., R, D] or [..., R_test, D]

            if cache is not None and cache.is_recording:
                x_train = x[..., :R_train, :]
                x, entry = result
                if last_layer and isinstance(entry.key, QuantizedTensor):
                    # The last layer only queries test rows, so take the query
                    # scale of the context rows here.
                    entry = entry._replace(
                        query_scale=cast(
                            TabFMTransformerBlock, layer
                        )._query_scale(x_train, key_len=R_train)
                    )
                cache[key] = entry
            else:
                x = result
            del result

        return self.head(self.norm(x))  # [..., R_test, out_channels]
