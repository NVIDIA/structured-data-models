# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

from typing import Literal, cast

import torch
from torch import Tensor
from torch.nn import Linear

from sdm.cache import Cache
from sdm.models.tabfm.cell_embedding import CellEmbedding as TabFMCellEmbedding


class CellEmbedding(TabFMCellEmbedding):
    def __init__(
        self,
        channels: int,
        group_size: int,
        num_frequencies: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            channels=channels,
            group_size=group_size,
            num_frequencies=num_frequencies,
            device=device,
            dtype=dtype,
        )
        self.nan_lin = Linear(
            group_size,
            channels,
            bias=False,
            device=device,
            dtype=dtype,
        )

    def impute_mean(
        self,
        x: Tensor,  # [..., R, C]
        train_size: int | Tensor | None,
        *,
        cache: Cache | None = None,
    ) -> Tensor:  # [..., 1, C]
        r"""Computes the per-column mean of the observed context values.

        :meth:`forward` imputes missing values with this mean. Passing it to
        :meth:`forward` as ``impute_mean`` embeds a subset of rows exactly as
        within the full table and ignores ``train_size`` and ``cache``.

        Args:
            x: The cell values with shape ``[..., R, C]``, where missing values
                are ``NaN``.
            train_size: The number of leading context rows, either shared or
                per table with shape ``[...]``.
                Unused when ``cache`` is replaying.
            cache: The cache that records the mean or replays a recorded one.

        Returns:
            The mean with shape ``[..., 1, C]``, which is ``0`` for columns
            without observed context values.
        """
        if cache is not None and cache.is_replaying:
            return cast(Tensor, cache["cell_impute_mean"])

        assert train_size is not None
        if isinstance(train_size, Tensor):
            context = torch.arange(x.size(-2), device=x.device)
            context = context < train_size[..., None]
            observed = x.masked_fill(~context[..., None], torch.nan)
        else:
            observed = x[..., :train_size, :]
        impute_mean = observed.nanmean(dim=-2, keepdim=True)
        impute_mean = impute_mean.masked_fill(impute_mean.isnan(), 0.0)

        if cache is not None and cache.is_recording:
            # `[E, 1, C]`
            cache._record(
                "cell_impute_mean", impute_mean, dims={-3: -3, -1: -1}
            )

        return impute_mean

    def forward(  # type: ignore
        self,
        x: Tensor,  # [..., R, C]
        categorical_mask: Tensor,  # [..., C]
        *,
        train_size: int | Tensor | None = None,
        impute_mean: Tensor | None = None,  # [..., 1, C]
        num_columns: Tensor | None = None,  # [...]
        cache: Cache | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor:  # [..., R, C, D]
        missing = x.isnan()

        if impute_mean is None:
            impute_mean = self.impute_mean(x, train_size, cache=cache)

        x = torch.where(missing, impute_mean, x)

        return super().forward(
            x,
            categorical_mask,
            num_columns=num_columns,
            batch_size_limit=batch_size_limit,
            out=out,
            missing=missing,
        )

    def _forward(  # type: ignore
        self,
        x: Tensor,  # [..., R, C, G]
        freq: Tensor,  # [..., 1, C, G, F]
        weight: Tensor,  # [..., 1, C, G, D, 2F]
        bias: Tensor,  # [..., 1, C, D]
        *,
        missing: Tensor,  # [..., R, C, G]
        out: Tensor | None = None,
    ) -> Tensor:

        out = super()._forward(x, freq, weight, bias, out=out)
        out += self.nan_lin(missing.to(out.dtype))
        return out
