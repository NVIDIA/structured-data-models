# Copyright (c) 2025, Soda team @ Inria
# Licensed under the BSD 3-Clause License; see LICENSE.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

import math
from collections.abc import Sequence
from functools import partial
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import Embedding, LayerNorm, ModuleList, Parameter

from sdm.cache import Cache, KVCacheEntry
from sdm.models._offload import (
    _ColumnStep,
    _HostWorkspace,
    _RowStep,
    run_passes,
)
from sdm.models.tabiclv2.block import TabICLv2TransformerBlock
from sdm.nn import InducedTransformerBlock, RotaryEmbedding
from sdm.nn.attention_backend import AttentionBackend, _output_dtype
from sdm.nn.linear import Linear


class RowEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        group_size: int,
        num_inducing_points: int,
        num_readout_tokens: int,
        norm_bias: bool,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.lin = Linear(group_size, channels, **factory_kwargs)

        self.num_classes = num_classes
        self.y_emb: torch.nn.Module | None = None
        self.y_lin: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_lin = torch.nn.Linear(1, channels, **factory_kwargs)

        self.col_layers = ModuleList(
            InducedTransformerBlock(
                channels=channels,
                num_inducing_points=num_inducing_points,
                inducing_block=TabICLv2TransformerBlock(
                    channels=channels,
                    num_heads=num_heads,
                    norm_bias=norm_bias,
                    qassmax=True,
                    attention_backend=attention_backend,
                    **factory_kwargs,
                ),
                output_block=TabICLv2TransformerBlock(
                    channels=channels,
                    num_heads=num_heads,
                    norm_bias=norm_bias,
                    qassmax=False,
                    attention_backend=attention_backend,
                    **factory_kwargs,
                ),
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )

        self.readout_token = Parameter(
            torch.empty((num_readout_tokens, channels), **factory_kwargs)
        )
        torch.nn.init.trunc_normal_(self.readout_token, std=0.02)

        rope = RotaryEmbedding(
            channels=channels // num_heads,
            layout="split_half",
            theta=100_000,
            **factory_kwargs,
        )
        self.row_layers = ModuleList(
            TabICLv2TransformerBlock(
                channels=channels,
                num_heads=num_heads,
                norm_bias=norm_bias,
                qassmax=False,
                rope=rope,
                attention_backend=attention_backend,
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )

        self.norm = LayerNorm(channels, bias=norm_bias, **factory_kwargs)

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        *,
        train_mask: Tensor | None = None,  # [R],
        max_keys: int | None = None,
        num_classes: int | None = None,
        cache: Cache | None = None,
        generator: torch.Generator | None = None,
        workspace: _HostWorkspace | None = None,
    ) -> Tensor:  # [..., R, K * D]
        if workspace is not None and train_mask is not None:
            raise ValueError("'offload' does not support 'train_mask'")

        *B, R, C = x.size()
        R_train = y.size(-1)
        G, D = self.lin.in_features, self.lin.out_features
        K = self.readout_token.size(-2)
        train_mask: Any = slice(R_train) if train_mask is None else train_mask

        # Feature grouping: gather G columns into each token.
        shift = 2 ** torch.arange(G, device=x.device)
        index = torch.arange(C, device=x.device)
        index = (index.view(C, 1) + shift.view(1, G)) % C  # [C, G]

        num_digits = 1
        if (
            self.y_emb is not None
            and num_classes is not None
            and num_classes > self.num_classes
        ):
            bases = _mixed_radix_bases(num_classes, self.num_classes)
            num_digits = len(bases)
            if y.numel() > 0:
                y = _mixed_radix_digits(y, bases)  # [F, ..., R_train]

        if workspace is not None and x.numel() and y.numel():
            key_rows = None
            if max_keys is not None and R_train > max_keys:
                if num_digits > 1:
                    raise ValueError(
                        "'offload' with 'max_keys' requires no more target "
                        "classes than the model predicts natively"
                    )
                key_rows = [
                    torch.randperm(
                        R_train, device=x.device, generator=generator
                    )[:max_keys]
                    for _ in self.col_layers
                ]
            out = self._forward_offload(
                x=x,
                y=y,
                group=index,
                key_rows=key_rows,
                num_digits=num_digits,
                cache=cache,
                workspace=workspace,
            )
            return self.norm(out).view(*B, R, K * D)

        x = x[..., index]  # [..., R, C, G]

        buffer: Tensor | None = None
        if torch.is_grad_enabled():
            x = self.lin(x)  # [..., R, C, D]
            if num_digits > 1:
                if y.numel() > 0:
                    x = x.repeat(num_digits, *(1,) * x.dim())
                else:
                    x = x.expand(num_digits, *x.size())
        else:
            buffer = torch.empty(
                ((num_digits,) if num_digits > 1 else ())
                + (*x.size()[:-3], R, K + C, D),
                device=x.device,
                dtype=torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else x.dtype,
            )
            if num_digits > 1:
                self.lin(x, out=buffer[0, ..., K:, :])
                buffer[1:, ..., K:, :] = buffer[:1, ..., K:, :]
                x = buffer[..., K:, :]
            else:
                x = self.lin(x, out=buffer[..., K:, :])  # [..., R, C, D]

        if y.numel() > 0:
            y_emb = self._embed_labels(y)  # [..., R_train, 1, D]
            x[..., train_mask, :, :] += y_emb.to(x.dtype)

        # Column-wise induced set attention (B * C as the batch axis).
        x = x.transpose(-2, -3)  # [..., C, R, D]
        for i, col_layer in enumerate(self.col_layers):
            key = f"row_embedding.col_layer{i}"
            if cache is not None and cache.is_replaying:
                key_value = cast(KVCacheEntry, cache[key])
            else:
                key_value = x[..., train_mask, :]
                if max_keys is not None and key_value.size(-2) > max_keys:
                    index = torch.randperm(
                        key_value.size(-2),
                        device=key_value.device,
                        generator=generator,
                    )[:max_keys]
                    key_value = key_value[..., index, :]

            result = col_layer(
                query=x,  # [..., C, R, D]
                key_value=key_value,  # [..., C, R_train, D]
                return_key_value=cache is not None and cache.is_recording,
                batch_size_limit="auto",
                out=None if torch.is_grad_enabled() else x,
            )  # [..., C, R, D]
            del key_value

            if cache is not None and cache.is_recording:
                x, entry = result
                # The estimators (-3) and the columns (-1) of the table in
                # keys and values of shape `[E, C, I, H, D]`.
                cache._record(key, entry, dims={-3: -5, -1: -4})
            else:
                x = result
            del result

        x = x.transpose(-2, -3)  # [..., R, C, D]

        if num_digits > 1:  # Average over mixed-radix digits.
            if buffer is not None:
                buffer = buffer.mean(dim=0)  #  [..., R, K + C, D]
            else:
                x = x.mean(dim=0)  # [..., R, C, D]

        # Prepend readout tokens before row-wise attention.
        readout_token = self.readout_token.to(x.dtype)
        readout_token = readout_token.view(*(1,) * len(B), 1, K, D)
        readout_token = readout_token.expand(*B, R, K, D)

        if buffer is not None:
            buffer[..., :, :K, :] = readout_token
            x = buffer
        else:
            x = torch.cat([readout_token, x], dim=-2)  # [..., R, K + C, D]

        # Row-wise attention (B * R as the batch axis).
        for i, row_layer in enumerate(self.row_layers):
            x = row_layer(
                query=x[..., :K, :] if i == len(self.row_layers) - 1 else x,
                key_value=x,  # [..., R, K + C, D]
                batch_size_limit="auto",
                out=None
                if torch.is_grad_enabled()
                else x[..., :K, :]
                if i == len(self.row_layers) - 1
                else x,
            )  # [..., R, K + C, D] or [..., R, K, D]

        return self.norm(x).view(*B, R, K * D)  # [..., R, K * D]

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
        y: Tensor,  # [..., R_train] or [F, ..., R_train]
        group: Tensor,  # [C, G]
        key_rows: list[Tensor] | None,
        num_digits: int,
        cache: Cache | None,
        workspace: _HostWorkspace,
    ) -> Tensor:  # [..., R, K, D]
        *B, R, C = x.size()
        R_train = y.size(-1)
        F = num_digits
        K = self.readout_token.size(-2)
        D = self.lin.out_features
        L = len(self.row_layers)
        readout = x.new_empty((*B, R, K, D), dtype=_output_dtype(x))
        if F == 1:
            y = y.unsqueeze(0)  # [F, ..., R_train]

        def embed(
            index: tuple[int, ...],
            rows: slice,
            tokens: Tensor,
            columns: slice = slice(None),
        ) -> None:
            if columns.start is None:
                tokens = tokens.view(-1, F, K + C, D)[:, :, K:, :]
                self.lin(x[index][rows][..., group], out=tokens[:, 0])
                if F > 1:
                    tokens[:, 1:] = tokens[:, :1]
            else:
                # Project in the chunk's column-major order [N, R, D].
                cells = x[index][rows][..., group[columns]]
                self.lin(
                    cells.transpose(0, 1).contiguous(),
                    out=tokens.transpose(0, 1),
                )
                tokens = tokens.unsqueeze(1)
            if rows.start < R_train:
                y_emb = self._embed_labels(y[(slice(None), *index, rows)])
                tokens += y_emb.transpose(0, 1).to(tokens.dtype)

        def readout_step(
            index: tuple[int, ...],
            rows: slice,
            tokens: Tensor,
        ) -> None:
            tokens = tokens.view(-1, F, K + C, D)  # [N, F, K + C, D]
            if F > 1:
                tokens[:, 0, K:, :] = tokens[:, :, K:, :].mean(dim=1)
            tokens[:, 0, :K, :] = self.readout_token.to(tokens.dtype)

        def row_step(
            i: int,
            index: tuple[int, ...],
            rows: slice,
            tokens: Tensor,
        ) -> None:
            tokens = tokens.view(-1, F, K + C, D)[:, 0]  # [N, K + C, D]
            last = i == L - 1
            self.row_layers[i](
                query=tokens[:, :K, :] if last else tokens,
                key_value=tokens,
                batch_size_limit="auto",
                out=readout[index][rows] if last else tokens,
            )

        col_layers = cast(Sequence[InducedTransformerBlock], self.col_layers)
        program: list[_RowStep | _ColumnStep] = [embed]
        program += [(col_layer, slice(K, None)) for col_layer in col_layers]
        program += [readout_step, *(partial(row_step, i) for i in range(L))]

        entries = run_passes(
            program=program,
            embed_columns=embed if F == 1 else None,
            key_rows=key_rows,
            batch_shape=tuple(B),
            rows=R,
            context_rows=R_train,
            row_shape=(K + C, D) if F == 1 else (F, K + C, D),
            dtype=readout.dtype,
            device=x.device,
            workspace=workspace,
            return_key_value=cache is not None and cache.is_recording,
        )
        if cache is not None and cache.is_recording:
            for i, entry in enumerate(entries):
                if F > 1:  # `[..., F, C, I, H, D]` -> `[F, ..., C, I, H, D]`
                    entry = entry._apply_tensor(
                        lambda t: t.movedim(len(B), 0).contiguous()
                    )
                # `[E, C, I, H, D]`
                cache._record(
                    f"row_embedding.col_layer{i}",
                    entry,
                    dims={-3: -5, -1: -4},
                )
        return readout


def _mixed_radix_bases(num_classes: int, max_classes: int) -> list[int]:
    num_digits = math.ceil(math.log(num_classes) / math.log(max_classes))
    base = min(math.ceil(num_classes ** (1.0 / num_digits)), max_classes)
    bases = [base] * num_digits
    product = base**num_digits
    for i in range(num_digits):
        if product >= num_classes:
            break
        if bases[i] < max_classes:
            product = product // bases[i] * (bases[i] + 1)
            bases[i] += 1

    return bases


def _mixed_radix_digits(y: Tensor, bases: list[int]) -> Tensor:
    F = len(bases)
    divisors = [1] * F
    for i in range(F - 2, -1, -1):
        divisors[i] = divisors[i + 1] * bases[i + 1]

    size = (-1,) + (1,) * y.dim()
    divisor = torch.tensor(divisors, device=y.device).view(size)
    base = torch.tensor(bases, device=y.device).view(size)
    return (y.unsqueeze(0) // divisor) % base  # [F, ...]
