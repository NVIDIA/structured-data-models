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
from sdm.models.chronos3.ckpt import remap_ckpt
from sdm.models.chronos3.frame import FrameEmbedding
from sdm.models.chronos3.head import QUANTILES
from sdm.models.chronos3.icl import ICLBlock
from sdm.models.chronos3.recipe import default_recipe, default_window_recipe
from sdm.nn import ResidualMLP, RevIN
from sdm.processing import InvertibleMixin
from sdm.tensor.table import TableSchema


class Chronos3(ICLModel):
    """The time series forecasting foundation model Chronos-3 from
    `amazon-science/chronos-forecasting
    <https://github.com/amazon-science/chronos-forecasting>`_.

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
        #: The steps applied to each forecast window: to the context and query
        #: of the window, and to the model outputs before the target steps
        #: are inverted.
        self.window_recipe: Recipe = default_window_recipe()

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
        return default_recipe()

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
            context = context.transpose(-2, -1)  # [..., C, R_context]
            query = context.new_full(
                (*context.shape[:-1], x_query.size(-2)), torch.nan
            )
            query[..., y.size(-1) + x_context_only.size(-1) :, :] = (
                x_query.numerical.transpose(-2, -1)
            )
            sizes = (y.size(-1), x_context_only.size(-1), x_context.size(-1))
            out = self._rollout(context, query, sizes, cross_learning)
            out = out[..., : y.size(-1), :, :].movedim(-1, -3).flatten(-2)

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

    def _rollout(
        self,
        context: Tensor,  # [..., C, R_context]
        query: Tensor,  # [..., C, R_query]
        sizes: tuple[int, int, int],
        cross_learning: bool,
    ) -> Tensor:  # [..., C, Q, R_query]
        # Cross-learning groups the series of all batch dimensions, but keeps
        # rollout paths apart:
        batch_dims = context.dim() - 2 if cross_learning else 0
        patch_size = self.model.patch_size
        prediction_size = remaining = query.size(-1)
        num_output_patches = min(
            math.ceil(remaining / patch_size), self.model.max_output_patches
        )
        out = self._window(
            context, query, sizes, num_output_patches, batch_dims
        )
        remaining -= out.size(-1)
        outs = [out]

        # Roll out nine quantile paths as separate groups:
        num_paths = 9
        paths = [QUANTILES.index(i / 10) for i in range(1, 10)]
        if remaining > 0:
            context, query = (
                t.unsqueeze(-3).expand(
                    *t.size()[:-2], num_paths, *t.size()[-2:]
                )
                for t in (context, query)
            )

        while remaining > 0:
            out = out[..., paths, :].transpose(-3, -2)  # [..., 9, C, R]
            known = query[..., : out.size(-1)]
            out = out.where(known.isnan(), known)
            context = torch.cat([context, out], dim=-1)
            context = context[..., -self.model.context_length :]
            query = query[..., out.size(-1) :]

            num_output_patches = min(
                math.ceil(remaining / patch_size),
                self.model.max_output_patches,
            )
            out = self._window(
                context, query, sizes, num_output_patches, batch_dims
            )
            out = out.transpose(-4, -3).flatten(-3, -2)  # [..., C, 9 * Q, R]
            out = rollout_quantiles(out, QUANTILES)
            outs.append(out)
            remaining -= out.size(-1)

        return torch.cat(outs, dim=-1)[..., :prediction_size]

    def _window(
        self,
        context: Tensor,  # [..., C, R_context]
        query: Tensor,  # [..., C, R_query]
        sizes: tuple[int, int, int],
        num_output_patches: int,
        batch_dims: int,
    ) -> Tensor:  # [..., C, Q, num_output_patches * patch_size]
        # Targets and covariates run through the window recipe separately and
        # are refitted on every window:
        context = context[..., -self.model.context_length :]
        query = query[..., : num_output_patches * self.model.patch_size]
        processors = (self.window_recipe.target, self.window_recipe.features)
        groups = (sizes[0], sizes[1] + sizes[2])
        contexts, queries = [], []
        for processor, c, q in zip(
            processors,
            context.split(groups, dim=-2),
            query.split(groups, dim=-2),
            strict=True,
        ):
            if c.size(-2) > 0:
                c = processor.fit_transform(_table(c.transpose(-2, -1)))
                q = processor.transform(_table(q.transpose(-2, -1)))
                c, q = (t.numerical.transpose(-2, -1) for t in (c, q))
            contexts.append(c)
            queries.append(q)

        raw = context
        context, query = torch.cat(contexts, -2), torch.cat(queries, -2)
        paths = context.dim() - 2 - batch_dims
        shape = context.size()[:batch_dims] + context.size()[-2:-1]
        if batch_dims > 0:  # Move rollout paths first, merge batch and series:
            raw, context, query = (
                t.movedim(
                    tuple(range(batch_dims)),
                    tuple(range(paths, paths + batch_dims)),
                ).flatten(paths, -2)
                for t in (raw, context, query)
            )
        out = self.model(context, query, raw, num_output_patches)
        if batch_dims > 0:
            out = out.unflatten(paths, shape).movedim(
                tuple(range(paths, paths + batch_dims)),
                tuple(range(batch_dims)),
            )  # [..., C, Q, R]

        # Decode and invert the outputs of each group:
        outs = []
        for processor, o in zip(
            processors, out.split(groups, dim=-3), strict=True
        ):
            if o.size(-3) > 0:
                o = o.movedim(-1, -3).flatten(-2)  # [..., R, K * Q]
                o = self.window_recipe.output.transform(_table(o))
                assert isinstance(processor, InvertibleMixin)
                o = processor.inverse_transform(o).numerical
                o = o.unflatten(-1, (-1, len(QUANTILES))).movedim(-3, -1)
            outs.append(o)
        return torch.cat(outs, dim=-3)


def _table(values: Tensor) -> TableTensor:  # [..., R, D]
    return TableTensor.from_tensor(
        values, columns=[f"c{i}" for i in range(values.size(-1))]
    )


class _Chronos3(torch.nn.Module):
    def __init__(
        self,
        channels: int = 1024,
        hidden_channels: int = 4096,
        num_layers: int = 24,
        num_heads: int = 16,
        patch_size: int = 16,
        context_length: int = 32_768,
        max_output_patches: int = 64,
        time_scale: int = 8192,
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
            torch.zeros(1, channels, **factory_kwargs)
        )
        # Without text, the task and text tokens are a learned no-text token:
        self.no_text_token = torch.nn.Parameter(
            torch.zeros(1, channels, **factory_kwargs)
        )
        self.frame_embedding = FrameEmbedding(
            channels=channels,
            hidden_channels=hidden_channels,
            **factory_kwargs,
        )
        self.icl_block = ICLBlock(
            channels=channels,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_channels=hidden_channels,
            **factory_kwargs,
        )
        self.head = ResidualMLP(
            in_channels=channels,
            hidden_channels=hidden_channels,
            out_channels=len(QUANTILES) * patch_size,
            activation=SiLU(),
            **factory_kwargs,
        )

    def forward(
        self,
        context: Tensor,  # [..., C, R_context]
        query: Tensor,  # [..., C, R_query]
        raw: Tensor,  # [..., C, R_context]
        num_output_patches: int,
    ) -> Tensor:  # [..., C, Q, num_output_patches * patch_size]
        """The quantiles of one forecast window.

        ``context`` and ``query`` are the preprocessed values, and ``raw`` the
        original context values.
        """
        loc, scale = _stats(raw.float())
        frame = self.frame_embedding(raw.float(), loc, scale)  # [..., C, D]

        # Patch context and query with time indices and observation masks:
        context_mask = ~context.isnan()
        context = context.masked_fill(~context_mask, 0)
        padding = -context.size(-1) % self.patch_size
        context = F.pad(context, (padding, 0))
        context = context.unflatten(-1, (-1, self.patch_size))
        context_mask = F.pad(context_mask, (padding, 0))
        context_mask = context_mask.unflatten(-1, (-1, self.patch_size))
        num_patches = context.size(-2)
        context_size = num_patches * self.patch_size

        query_size = num_output_patches * self.patch_size
        query = query[..., :query_size]
        query = F.pad(query, (0, query_size - query.size(-1)), value=torch.nan)
        query_mask = ~query.isnan()
        query = query.masked_fill(~query_mask, 0)
        query = query.unflatten(-1, (num_output_patches, self.patch_size))
        query_mask = query_mask.unflatten(
            -1, (num_output_patches, self.patch_size)
        )

        time = torch.arange(
            -context_size,
            query_size,
            device=context.device,
            dtype=context.dtype,
        )
        time = (time / self.time_scale).view(-1, self.patch_size)

        x = torch.cat([context, query], dim=-2)
        mask = torch.cat([context_mask, query_mask], dim=-2)
        time = time.expand_as(x)

        x = torch.cat([time, x, mask.to(x.dtype)], dim=-1)
        x = self.patch_embedding(x)

        x = torch.cat(  # Prepend no-text and frame tokens, inject [REG]:
            [
                self.no_text_token.expand(*x.size()[:-2], 2, -1),
                frame[..., None, :],
                x[..., :num_patches, :],
                self.reg_token.expand(*x.size()[:-2], 1, -1),
                x[..., num_patches:, :],
            ],
            dim=-2,
        )

        patch_mask = context_mask.any(dim=-1)  # [..., C, N]
        keep = F.pad(patch_mask, (3, 1 + num_output_patches), value=True)

        # Prefix tokens sit just before the group's first observed patch, or
        # before its last patch if none is observed:
        first = patch_mask.int().argmax(dim=-1)  # [..., C]
        first = first.where(patch_mask.any(dim=-1), num_patches).amin(dim=-1)
        anchor = first.clamp(max=num_patches - 1) - 1  # [...]
        num_positions = num_patches + 1 + num_output_patches
        pos = torch.arange(num_positions, device=x.device)
        pos = torch.cat(
            [
                anchor[..., None, None].expand(*patch_mask.shape[:-1], 3),
                pos.expand(*patch_mask.shape[:-1], -1),
            ],
            dim=-1,
        )  # [..., C, S]

        # Logarithmic query scaling by the attended keys except forecasts:
        time_len = keep[..., :-num_output_patches].sum(dim=-1)

        x = self.icl_block(
            x,
            keep=keep,
            pos=pos,
            time_len=time_len,
            context=slice(3, 3 + num_patches),
            num_output_patches=num_output_patches,
        )
        out = self.head(x).float()  # [..., C, N_out, Q * P]
        out = out.unflatten(-1, (len(QUANTILES), self.patch_size))
        return out.transpose(-3, -2).flatten(-2)  # [..., C, Q, N_out * P]


def _stats(
    context: Tensor,  # [..., C, R]
) -> tuple[Tensor, Tensor]:  # [..., C, 1]
    # Mean and scale of each series, constant series centered at their value:
    loc, scale = (t.float() for t in RevIN.stats(context, correction=0))
    observed = ~context.isnan()
    high = context.where(observed, -torch.inf).amax(dim=-1, keepdim=True)
    low = context.where(observed, torch.inf).amin(dim=-1, keepdim=True)
    constant = high == low
    return high.where(constant, loc), scale.masked_fill(
        constant | (scale == 0), 1e-5
    )
