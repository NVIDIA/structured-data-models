# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, ClassVar, cast

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import SiLU

from sdm import Recipe, RelatedTables, Stype, TableTensor, Task
from sdm.cache import Cache
from sdm.models._huggingface import download_checkpoint
from sdm.models.base import ICLModel
from sdm.models.chronos2.util import rollout_quantiles
from sdm.models.chronos3.block import Chronos3Block
from sdm.models.chronos3.ckpt import remap_ckpt
from sdm.models.chronos3.recipe import default_recipe
from sdm.models.chronos3.util import (
    QUANTILES,
    frame_features,
    quantile_increments,
)
from sdm.nn import ResidualMLP, RMSNorm
from sdm.tensor.table import TableSchema


class Chronos3(ICLModel):
    """The time series forecasting foundation model Chronos-3 from
    `amazon-science/chronos-forecasting
    <https://github.com/amazon-science/chronos-forecasting>`_.

    :class:`Chronos3` forecasts one or more target series jointly with
    historical covariates and covariates known into the future. Each series is
    split into patches of 16 time steps, which are embedded together with
    their time indices and observation masks. Alternating time attention within
    each series and group attention across the series of an example share
    information over time and across variates, where group attention rotates
    queries and keys by a phase learned from each series' history. It returns
    103 quantile forecasts per target series and query time step: the 0.1st,
    0.5th, 99.5th and 99.9th percentiles, and every percentile from the 1st
    to the 99th. Forecasts of up to 1,024 time steps are decoded in a single
    forward pass; longer horizons use autoregressive rollout.

    Within the :class:`~sdm.models.ICLModel` protocol, :class:`Chronos3`
    treats rows as ordered time steps and uses up to 32,768 time steps as
    context. In a default forward pass, ``x_context`` contains historical
    covariates, ``y_context`` contains one or more past target series, and
    ``x_query`` contains future-known covariates (which must also be present in
    ``x_context``). By default, examples in a batch are forecasted
    independently; ``cross_learning=True`` allows group attention to share
    information across examples in the batch.

    With ``num_estimators=2``, forecasts are averaged with those of negated
    inputs, except for targets with observed minimum zero, as in the original
    model. Forecasts are clipped at zero or rounded for nonnegative or integer
    targets, and are zero for targets without observed context values.

    Args:
        pretrained: Whether to load the pretrained checkpoint.
        device: The device.

    Additional Forward Parameters:
        cross_learning (bool): Whether examples in a batch will share
            information through group attention. (default: ``False``)
    """

    supported_feature_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical}
    )
    supported_target_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical}
    )
    supports_multi_target: ClassVar[bool] = True
    supports_context_only_columns: ClassVar[bool] = True
    supports_related_tables: ClassVar[bool] = False

    paper: ClassVar[str] = "https://huggingface.co/amazon/chronos-3-base"
    source: ClassVar[str] = (
        "https://github.com/amazon-science/chronos-forecasting"
    )
    release_date: ClassVar[str] = "2026-12-06"
    parameter_count: ClassVar[str] = "424.47M"
    code_license: ClassVar[tuple[str, str]] = (
        "Apache-2.0",
        "https://github.com/amazon-science/chronos-forecasting/blob/main/LICENSE",
    )
    weights_license: ClassVar[tuple[str, str]] = (
        "Apache-2.0",
        "https://huggingface.co/amazon/chronos-3-base",
    )
    metadata: ClassVar[Mapping[str, str]] = {
        "Output": (
            "103 quantiles per target and time step named "
            '``"{target}__q0.1"``, ``"{target}__q0.5"``, ``"{target}__q01"`` '
            'through ``"{target}__q99"``, ``"{target}__q99.5"``, '
            '``"{target}__q99.9"``'
        ),
        "Missing Values": "Handled natively",
        "Pretraining Scope": "Up to 32,768 rows",
    }

    def __init__(
        self,
        pretrained: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(task=Task.regression)

        self.model = _Chronos3(device="meta" if pretrained else device)

        if pretrained:
            self._load_from_pretrained(device)

        self.eval()

    def forward(
        self,
        x_context: Tensor | TableTensor,
        y_context: Tensor | TableTensor,
        *args: Any,
        cross_learning: bool = False,
        **kwargs: Any,
    ) -> TableTensor:
        r""":meta private:"""  # noqa: D415
        x_context = x_context[..., -self.model.context_length :, :]
        y_context = y_context[..., -self.model.context_length :, :]
        if cross_learning:  # Keep estimator groups separate:
            kwargs["estimator_batch_size"] = 1
        # Keeps only one estimator for targets with observed minimum zero:
        values = (
            y_context.numerical
            if isinstance(y_context, TableTensor)
            else y_context
        )
        if (
            kwargs.get("recipe") is None
            and kwargs.get("num_estimators") not in (None, 1)
            and (values.nan_to_num(nan=torch.inf).amin(dim=-2) == 0).all()
        ):
            kwargs["num_estimators"] = 1
        return super().forward(
            x_context,
            y_context,
            *args,
            cross_learning=cross_learning,
            **kwargs,
        )

    def fit(
        self,
        x: Tensor | TableTensor,
        y: Tensor | TableTensor,
        *args: Any,
        cross_learning: bool = False,
        **kwargs: Any,
    ) -> None:
        r""":meta private:"""  # noqa: D415
        x = x[..., -self.model.context_length :, :]
        y = y[..., -self.model.context_length :, :]
        if cross_learning:  # Keep estimator groups separate:
            kwargs["estimator_batch_size"] = 1
        # Keeps only one estimator for targets with observed minimum zero:
        values = y.numerical if isinstance(y, TableTensor) else y
        if (
            kwargs.get("recipe") is None
            and kwargs.get("num_estimators") not in (None, 1)
            and (values.nan_to_num(nan=torch.inf).amin(dim=-2) == 0).all()
        ):
            kwargs["num_estimators"] = 1
        super().fit(
            x,
            y,
            *args,
            cross_learning=cross_learning,
            **kwargs,
        )

    def default_recipe(self) -> Recipe:
        r""":meta private:"""  # noqa: D415
        return default_recipe(len(QUANTILES))

    def _load_from_pretrained(
        self,
        device: torch.device | str | None,
    ) -> Chronos3:
        device = torch.get_default_device() if device is None else device

        path = download_checkpoint(
            repo_id="amazon/chronos-3-base",
            filename="model.safetensors",
            revision="82143e8cca0640097599f53020829e66423e1f20",
        )
        state = remap_ckpt(load_file(path, device=str(device)))
        self.model.load_state_dict(state, assign=True)
        return self

    def _forward(
        self,
        x_context: TableTensor | None,  # [..., R_context, D]
        y_context: TableTensor | None,  # [..., R_context, Y]
        x_query: TableTensor | None,  # [..., R_query, D]
        x_context_only: TableTensor | None,  # [..., R_context, D_only]
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        cross_learning: bool = False,
        **kwargs: Any,
    ) -> TableTensor:  # [..., R_query, Y * 103]

        if cache is None or cache.is_recording:
            assert x_context is not None
            x_context: Tensor = x_context.numerical
            assert y_context is not None
            y = y_context.numerical
            if x_context_only is not None:
                x_context_only: Tensor = x_context_only.numerical
            else:
                x_context_only: Tensor = y.new_empty((*y.size()[:-1], 0))
            y_schema = y_context.schema
        else:
            x_context: Tensor = cast(Tensor, cache["x_context"])
            y = cast(Tensor, cache["y"])
            x_context_only: Tensor = cast(Tensor, cache["x_context_only"])
            y_schema = cast(TableSchema, cache["y_schema"])

        if cache is not None and cache.is_recording:
            cache["x_context"] = x_context
            cache["x_context_only"] = x_context_only
            cache["y"] = y
            cache["y_schema"] = y_schema

        if x_query is None or x_query.size(-2) == 0:
            out = y.new_empty((*y.size()[:-2], 0, y.size(-1) * len(QUANTILES)))
        else:
            # Targets, past-only covariates, then known covariates:
            context = torch.cat([y, x_context_only, x_context], dim=-1)
            context = context.transpose(-2, -1)  # [..., V, R_context]
            query = context.new_full(
                (*context.shape[:-1], x_query.size(-2)), torch.nan
            )
            query[..., y.size(-1) + x_context_only.size(-1) :, :] = (
                x_query.numerical.transpose(-2, -1)
            )
            shape = context.size()[:-1]
            if cross_learning:
                context = context.flatten(0, -2)
                query = query.flatten(0, -2)
            out = self.model(context, query)  # [..., V, Q, R_query]
            if cross_learning:
                out = out.unflatten(-3, shape)
            # Forecast zero for targets without observed context values:
            unobserved = ~y.isfinite().any(dim=-2)  # [..., Y]
            out = out[..., : y.size(-1), :, :]
            out = out.masked_fill(unobserved[..., None, None], 0.0)
            out = out.movedim(-1, -3).flatten(-2)  # [..., R_query, Y * Q]

        return TableTensor(
            columns={
                Stype.numerical: [
                    f"{name}__q{q * 100:02g}"
                    for name in y_schema.columns[Stype.numerical]
                    for q in QUANTILES
                ],
            },
            numerical=out,
        )


class _Chronos3(torch.nn.Module):
    increments: Tensor

    def __init__(
        self,
        channels: int = 1024,
        hidden_channels: int = 4096,
        num_layers: int = 24,
        num_heads: int = 16,
        patch_size: int = 16,
        context_length: int = 32_768,
        max_output_patches: int = 64,
        time_scale: int = 8_192,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.patch_size = patch_size
        self.context_length = context_length
        self.max_output_patches = max_output_patches
        self.time_scale = time_scale

        self.patch_embedding = ResidualMLP(
            in_channels=3 * patch_size,
            hidden_channels=hidden_channels,
            out_channels=channels,
            activation=SiLU(),
            **factory_kwargs,
        )
        self.reg_token = torch.nn.Parameter(
            torch.zeros(channels, **factory_kwargs)
        )
        # Without text, the task and text tokens are a learned no-text token:
        self.no_text_token = torch.nn.Parameter(
            torch.zeros(channels, **factory_kwargs)
        )
        self.frame_embedding = ResidualMLP(
            in_channels=11,
            hidden_channels=hidden_channels,
            out_channels=channels,
            activation=SiLU(),
            **factory_kwargs,
        )
        self.blocks = torch.nn.ModuleList(
            Chronos3Block(
                channels=channels,
                hidden_channels=hidden_channels,
                num_heads=num_heads,
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(channels, eps=1e-6, **factory_kwargs)
        self.head = ResidualMLP(
            in_channels=channels,
            hidden_channels=hidden_channels,
            out_channels=len(QUANTILES) * patch_size,
            activation=SiLU(),
            **factory_kwargs,
        )
        self.register_buffer("increments", quantile_increments().to(device))

    def forward(
        self,
        context: Tensor,  # [..., V, R_context]
        query: Tensor,  # [..., V, R_query]
    ) -> Tensor:  # [..., V, Q, R_query]
        prediction_size = remaining = query.size(-1)
        out = self._predict(context, query)
        remaining -= out.size(-1)
        outs = [out]

        # Roll out nine quantile paths as separate groups:
        num_paths = 9
        paths = [QUANTILES.index(i / 10) for i in range(1, 10)]
        if remaining > 0:
            context = context.unsqueeze(-3).expand(
                *context.size()[:-2], num_paths, *context.size()[-2:]
            )
            query = query.unsqueeze(-3).expand(
                *query.size()[:-2], num_paths, *query.size()[-2:]
            )

        while remaining > 0:
            out = out[..., paths, :].transpose(-3, -2)  # [..., 9, V, R]
            known = query[..., : out.size(-1)]
            out = out.where(known.isnan(), known)
            context = torch.cat([context, out], dim=-1)
            context = context[..., -self.context_length :]
            query = query[..., out.size(-1) :]

            out = self._predict(context, query)  # [..., 9, V, Q, R]
            out = out.transpose(-4, -3).flatten(-3, -2)  # [..., V, 9 * Q, R]
            out = rollout_quantiles(out, QUANTILES)
            outs.append(out)
            remaining -= out.size(-1)

        return torch.cat(outs, dim=-1)[..., :prediction_size]

    def _predict(
        self,
        context: Tensor,  # [..., V, R_context]
        query: Tensor,  # [..., V, R_query]
    ) -> Tensor:  # [..., V, Q, min(R_query, max. horizon)]
        query = query[..., : self.max_output_patches * self.patch_size]
        num_queries = query.size(-1)
        num_output_patches = math.ceil(num_queries / self.patch_size)
        shape = context.size()[:-1]
        context = context.reshape(-1, *context.shape[-2:])  # [G, V, R_context]
        query = query.reshape(-1, *query.shape[-2:])  # [G, V, R_query]
        num_groups, num_series = context.shape[:2]

        # Normalize each series by its observed context values:
        context = context[..., -self.context_length :].float()
        loc = context.nanmean(dim=-1, keepdim=True).nan_to_num(0.0)
        scale = (context - loc).square().nanmean(dim=-1, keepdim=True)
        scale = scale.sqrt().nan_to_num(1.0)
        # Constant series normalize to exactly zero:
        observed = ~context.isnan()
        high = context.where(observed, -torch.inf).amax(dim=-1, keepdim=True)
        low = context.where(observed, torch.inf).amin(dim=-1, keepdim=True)
        constant = high == low
        loc = high.where(constant, loc)  # [G, V, 1]
        scale = scale.masked_fill(constant | (scale == 0), 1e-5)  # [G, V, 1]
        values = ((context - loc) / scale).asinh()
        future = ((query.float() - loc) / scale).asinh()

        # Patch context and future with time indices and observation masks:
        padding = -values.size(-1) % self.patch_size
        values = F.pad(values, (padding, 0), value=torch.nan)
        future = F.pad(
            future,
            (0, num_output_patches * self.patch_size - num_queries),
            value=torch.nan,
        )
        x = torch.cat([values, future], dim=-1)
        observed = ~x.isnan()
        x = x.where(observed, 0.0)
        time = torch.arange(
            -values.size(-1),
            future.size(-1),
            device=x.device,
            dtype=torch.float32,
        )
        time = (time / self.time_scale).expand_as(x)
        x = torch.stack([time, x, observed.float()], dim=-2)
        x = x.unflatten(-1, (-1, self.patch_size))  # [G, V, 3, N, P]
        x = self.patch_embedding(x.transpose(-3, -2).flatten(-2))
        num_patches = values.size(-1) // self.patch_size
        patch_mask = (
            observed[..., : values.size(-1)]
            .unflatten(-1, (num_patches, self.patch_size))
            .any(dim=-1)
        )  # [G, V, N]

        # Prepend two no-text tokens and a frame token, and insert [REG]:
        frame = frame_features(
            context.flatten(0, 1),
            loc.flatten(0, 1),
            scale.flatten(0, 1),
        ).view(num_groups, num_series, -1)
        frame = self.frame_embedding(frame)
        no_text = self.no_text_token.expand_as(frame)
        reg = self.reg_token.expand_as(frame)
        x = torch.cat(
            [
                no_text[..., None, :],
                no_text[..., None, :],
                frame[..., None, :],
                x[..., :num_patches, :],
                reg[..., None, :],
                x[..., num_patches:, :],
            ],
            dim=-2,
        )
        keep = F.pad(patch_mask, (3, 1 + num_output_patches), value=True)

        # Prefix tokens sit just before the group's first observed patch, or
        # before its last patch if none is observed:
        first = patch_mask.int().argmax(dim=-1)  # [G, V]
        first = first.where(patch_mask.any(dim=-1), num_patches).amin(dim=-1)
        anchor = (first.clamp(max=num_patches - 1) - 1)[:, None, None]
        num_positions = num_patches + 1 + num_output_patches
        pos = torch.arange(num_positions, device=x.device)
        pos = torch.cat(
            [
                anchor.expand(-1, num_series, 3),
                pos.expand(num_groups, num_series, -1),
            ],
            dim=-1,
        )

        # Logarithmic query scaling by the attended keys except forecasts:
        time_len = keep[..., :-num_output_patches].sum(dim=-1)

        context_positions = slice(3, 3 + num_patches)
        for block in self.blocks[:-1]:
            x = block(
                x,
                keep=keep,
                pos=pos,
                time_len=time_len,
                context=context_positions,
            )
        x = self.blocks[-1](  # Only forecast positions.
            x,
            keep=keep,
            pos=pos,
            time_len=time_len,
            context=context_positions,
            num_queries=num_output_patches,
        )
        x = self.norm(x)

        out = self.head(x).float()  # [G, V, N_out, Q * P]
        out = out.unflatten(-1, (len(QUANTILES), self.patch_size))
        out = out.transpose(-3, -2).flatten(-2)  # [G, V, Q, N_out * P]
        median = QUANTILES.index(0.5)
        center = out[..., median : median + 1, :]
        steps = F.softplus(out) * self.increments[:, None]
        upper = center + steps[..., median + 1 :, :].cumsum(dim=-2)
        lower = center - steps[..., :median, :].flip(-2).cumsum(-2).flip(-2)
        out = torch.cat([lower, center, upper], dim=-2)
        out = out.sinh() * scale[..., None] + loc[..., None]
        out = out.cummax(dim=-2).values[..., :num_queries]
        return out.reshape(*shape, *out.shape[-2:])
