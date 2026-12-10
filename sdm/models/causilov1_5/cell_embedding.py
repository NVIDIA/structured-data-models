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

import math
from typing import Any, Literal, cast

import torch
from torch import Tensor
from torch.nn import Linear, Parameter

from sdm._memory import chunk_memory_limit
from sdm.cache import Cache


class CellEmbedding(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        num_frequencies: int,
        num_rank_frequencies: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.channels = channels
        self.num_frequencies = num_frequencies
        self.num_rank_frequencies = num_rank_frequencies

        self.freq = Parameter(torch.randn(num_frequencies, **factory_kwargs))
        self.rank_freq = Parameter(
            torch.randn(num_rank_frequencies, **factory_kwargs)
        )
        # Input dim: value waves, the value itself, rank waves.
        self.lin = Linear(
            2 * num_frequencies + 1 + 2 * num_rank_frequencies,
            channels,
            **factory_kwargs,
        )
        self.nan_lin = Linear(1, channels, bias=False, **factory_kwargs)

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        *,
        train_size: int | None = None,
        cache: Cache | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,  # [..., R, C, D]
    ) -> Tensor:  # [..., R, C, D]
        if out is not None and torch.is_grad_enabled():
            raise RuntimeError(
                "'out' is only supported when gradients are disabled"
            )

        *B, R, C = x.size()
        if out is not None and out.size() != (*B, R, C, self.channels):
            raise ValueError("'out' has an incorrect shape")

        # ECDF:
        if cache is not None and cache.is_replaying:
            ecdf = cast(Tensor, cache["cell_ecdf"])
        else:
            assert train_size is not None
            ecdf = self.fit_ecdf(x[..., :train_size, :])

        if cache is not None and cache.is_recording:
            cache["cell_ecdf"] = ecdf

        # As upstream, embed cells in float32, also under autocast:
        dtype = torch.float32

        # The missing-value flag is the last input feature. One weight per
        # column, so the batched product writes into the strided column
        # blocks of `out` (row-agnostic):
        weight = torch.cat([self.lin.weight, self.nan_lin.weight], dim=-1)
        weight = weight.to(dtype).mT.expand(C, -1, -1)  # [C, F, D]
        bias = self.lin.bias.to(dtype)

        if torch.is_grad_enabled():
            return self._forward(x, ecdf, weight, bias, out=out)

        num_tables = math.prod(B)
        if batch_size_limit == "auto":
            batch_size_limit = None
            if x.is_cuda and not torch.compiler.is_dynamo_compiling():
                # Budget features, Fourier scratch, and rank lookup scratch.
                feature_buffers = 2
                rank_lookup_slots = 4
                feature_bytes = weight.size(-2) * ecdf.element_size()
                bytes_per_cell = (
                    feature_buffers * feature_bytes
                    + rank_lookup_slots * torch.int64.itemsize
                )
                output_may_need_copy = out is not None and (
                    out.dtype != dtype or out.stride(-1) != 1
                )
                # Flattening table and column batches can also allocate a
                # separate projection.
                if num_tables > 1 or output_may_need_copy:
                    bytes_per_cell += self.channels * dtype.itemsize

                # Reserve the ECDF and scratch for the finite-value reduction.
                ecdf_buffers = 4
                fixed_bytes = ecdf_buffers * ecdf.nbytes

                memory_limit = chunk_memory_limit(x.device) - fixed_bytes
                batch_size_limit = memory_limit // max(bytes_per_cell, 1)
                batch_size_limit = max(batch_size_limit, 1)

        if batch_size_limit is None:
            return self._forward(x, ecdf, weight, bias, out=out)

        if out is None:
            out = x.new_empty((*B, R, C, self.channels), dtype=dtype)

        rows_per_chunk = max(1, batch_size_limit // max(num_tables * C, 1))
        for start in range(0, R, rows_per_chunk):
            rows = slice(start, start + rows_per_chunk)
            self._forward(
                x=x[..., rows, :],
                ecdf=ecdf,
                weight=weight,
                bias=bias,
                out=out[..., rows, :, :],
            )

        return out

    def _forward(
        self,
        x: Tensor,  # [..., R, C]
        ecdf: Tensor,  # [..., C, R_train]
        weight: Tensor,  # [C, F, D]
        bias: Tensor,  # [D]
        *,
        out: Tensor | None = None,  # [..., R, C, D]
    ) -> Tensor:  # [..., R, C, D]
        *B, R, C = x.size()
        F = self.num_frequencies
        F_r = self.num_rank_frequencies

        with torch.autocast(x.device.type, enabled=False):
            ranks = self.ecdf_ranks(x, ecdf).mT  # [..., C, R]
            x = x.to(weight.dtype).mT.contiguous()  # [..., C, R]
            missing = x.isnan()
            values = x.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)

            # Value waves, the value, rank waves, the missing-value flag:
            features = x.new_empty((*B, C, R, 2 * F + 1 + 2 * F_r + 1))
            waves = features[..., : 2 * F]
            rank_waves = features[..., 2 * F + 1 : 2 * F + 1 + 2 * F_r]
            self._fourier(values, self.freq, out=waves)
            self._fourier(ranks.nan_to_num(), self.rank_freq, out=rank_waves)
            waves.masked_fill_(missing.unsqueeze(-1), 0.0)
            rank_waves.masked_fill_(~ranks.isfinite().unsqueeze(-1), 0.0)
            features[..., 2 * F] = values
            features[..., 2 * F + 1 + 2 * F_r] = missing
            del waves, rank_waves, values, ranks, missing

            if (
                out is None
                or out.dtype != weight.dtype
                or torch.compiler.is_compiling()
            ):
                # projected: [..., R, C, D]
                projected = torch.matmul(features, weight).transpose(-3, -2)
                projected += bias
                if out is None:
                    return projected
                return out.copy_(projected)

            torch.matmul(features, weight, out=out.transpose(-3, -2))
            out += bias

        return out

    @staticmethod
    def fit_ecdf(
        x: Tensor,  # [..., R_train, C]
    ) -> Tensor:  # [..., C, R_train]
        # Sorted context values of each column, non-finite values last.
        dtype = torch.promote_types(x.dtype, torch.float32)
        ecdf = x.to(dtype).mT
        ecdf = ecdf.masked_fill(~ecdf.isfinite(), torch.inf)
        return ecdf.sort(dim=-1).values

    @staticmethod
    def ecdf_ranks(x: Tensor, ecdf: Tensor) -> Tensor:  # [..., R, C]
        # Mid-ranks `(#less + #less-or-equal) / 2 / #finite` among a column's
        # finite context values; NaN for non-finite values and for columns
        # without a finite context value.
        queries = x.to(ecdf.dtype).mT.contiguous()  # [..., C, R]
        finite = queries.isfinite()
        queries = queries.masked_fill(~finite, 0.0)
        left = torch.searchsorted(ecdf, queries)
        right = torch.searchsorted(ecdf, queries, right=True)
        count = ecdf.isfinite().sum(dim=-1, keepdim=True)  # [..., C, 1]
        ranks = (left + right).to(ecdf.dtype) * 0.5 / count.clamp_min(1)
        ranks = ranks.masked_fill(~finite | (count == 0), torch.nan)
        return ranks.mT

    @staticmethod
    def _fourier(
        x: Tensor,  # [...]
        freq: Tensor,  # [F]
        *,
        out: Tensor,  # [..., 2F]
    ) -> None:
        phases = 2 * math.pi * x.unsqueeze(-1) * freq  # [..., F]
        F = freq.size(-1)
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            out[..., :F] = phases.sin()
            out[..., F:] = phases.cos()
        else:
            torch.sin(phases, out=out[..., :F])
            torch.cos(phases, out=out[..., F:])
