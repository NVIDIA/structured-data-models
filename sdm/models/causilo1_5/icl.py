# Portions derived from Causilo and modified for SDM.
# Copyright 2026 Nums AI Inc.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import GELU, Embedding, Linear, ModuleList, Sequential

from sdm.cache import Cache, KVCacheEntry
from sdm.models.causilo1_5.block import Causilo1_5TransformerBlock
from sdm.nn import BoundedQASSMax, RMSNorm


class ICLBlock(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        out_channels: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.y_emb: torch.nn.Module | None = None
        self.y_lin: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_lin = Linear(1, channels, **factory_kwargs)

        self.layers = ModuleList(
            Causilo1_5TransformerBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=BoundedQASSMax(
                    channels=channels // num_heads,
                    num_heads=num_heads,
                    scale_limit=8.0,
                    gate_limit=2.0,
                    **factory_kwargs,
                ),
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )

        self.norm = RMSNorm(channels, eps=1e-5, **factory_kwargs)
        self.head = Sequential(
            Linear(channels, 2 * channels, **factory_kwargs),
            GELU(),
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
                assert self.y_lin is not None
                y_emb = self.y_lin(y.unsqueeze(-1))  # [..., R_train, D]
            x[..., :R_train, :] += y_emb.to(x.dtype)
            del y_emb

        for i, layer in enumerate(self.layers):
            key = f"icl_block.layer{i}"
            result = layer(
                query=x[..., R_train:, :] if i == len(self.layers) - 1 else x,
                key_value=(
                    cast(KVCacheEntry, cache[key])
                    if cache is not None and cache.is_replaying
                    else x[..., :R_train, :]
                ),
                return_key_value=cache is not None and cache.is_recording,
                out=None
                if torch.is_grad_enabled()
                else x[..., R_train:, :]
                if i == len(self.layers) - 1
                else x,
            )  # [..., R, D] or [..., R_test, D]

            if cache is not None and cache.is_recording:
                x, entry = result
                # The rows of the table (-2) are the dimension -3 of keys and
                # values of shape `[..., R, H, C]`.
                cache._record(key, entry, dims={-2: -3})
                del entry
            else:
                x = result
            del result

        # Use the head's parameter dtype for normalization and both linears.
        with torch.autocast(x.device.type, enabled=False):
            x = x.to(self.norm.weight.dtype)
            return self.head(self.norm(x))  # [..., R_test, out_channels]
