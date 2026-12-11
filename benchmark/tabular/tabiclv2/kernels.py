# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental kernel selection for frozen eager inference benchmarks."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import torch
from torch import Tensor

from benchmark.tabular.tabiclv2.dispatch import direct_forward
from sdm._kernels.triton.eager_transformer import (
    layer_norm,
    qass,
    rotary,
    rotary_tables,
)
from sdm._kernels.triton.eager_transformer import add_norm as add_norm
from sdm._kernels.triton.eager_transformer import linear_gelu as linear_gelu
from sdm.models.tabiclv2.block import TabICLv2TransformerBlock
from sdm.nn import QASSMax, RotaryEmbedding


def rope_forward(module: RotaryEmbedding) -> Callable[..., Tensor]:
    original = module.forward
    tables: dict[tuple[Any, ...], Tensor] = {}

    def forward(x: Tensor, pos: Tensor | None = None) -> Tensor:
        if (
            pos is not None
            or module.layout != "split_half"
            or x.size(-1) != module.rotary_channels
        ):
            return original(x, pos)
        seq = x.size(-3)
        tracked = not module.inv_freq.is_inference()
        key = (
            seq,
            x.dtype,
            x.device,
            module.inv_freq.data_ptr(),
            module.inv_freq._version if tracked else None,
        )
        if not tracked or key not in tables:
            tables[key] = rotary_tables(module.inv_freq, seq)
        return rotary(x, tables[key])

    return forward


def qass_forward(module: QASSMax) -> Callable[..., Tensor]:
    original = module.forward

    def forward(query: Tensor, *, key_len: Tensor | int) -> Tensor:
        if not isinstance(key_len, int) or query.dtype != torch.float16:
            return original(query, key_len=key_len)
        log_len = query.new_full(
            (1,) * (query.dim() - 2) + (1,), math.log(max(key_len, 1))
        )
        scale = module.scale(log_len)
        return qass(
            query,
            cast(Tensor, module.gate[0].weight),
            cast(Tensor, module.gate[0].bias),
            cast(Tensor, module.gate[2].weight),
            cast(Tensor, module.gate[2].bias),
            scale,
        )

    return forward


def norm_forward(
    module: torch.nn.LayerNorm, reduced: bool
) -> Callable[..., Tensor]:
    original = module.forward

    def forward(x: Tensor) -> Tensor:
        if torch.is_grad_enabled() or x.dim() > 4 or x.numel() == 0:
            return original(x)
        dtype = (
            torch.get_autocast_dtype(x.device.type)
            if reduced and torch.is_autocast_enabled(x.device.type)
            else None
        )
        return layer_norm(
            x, module.weight, module.bias, module.eps, dtype=dtype
        )

    return forward


def install(model: torch.nn.Module, operations: list[str]) -> None:
    for name, module in model.named_modules():
        if "dispatch" in operations and isinstance(
            module, TabICLv2TransformerBlock
        ):
            module.forward = direct_forward(
                module,
                packed="packed" in operations,
                residual_fusion="residual" in operations,
                ffn_fusion="ffn" in operations,
            )
        if "norm" in operations and isinstance(module, torch.nn.LayerNorm):
            reduced = name.endswith(("query_norm", "key_value_norm", "mlp.0"))
            module.forward = norm_forward(module, reduced=reduced)
        elif "rope" in operations and isinstance(module, RotaryEmbedding):
            module.forward = rope_forward(module)
        elif "qass" in operations and isinstance(module, QASSMax):
            module.forward = qass_forward(module)
