# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from itertools import pairwise
from statistics import NormalDist
from typing import ClassVar, Literal

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor
from torch.nn import Parameter, SiLU

from sdm import Recipe, Task
from sdm.models._chronos import _Chronos, _ChronosModel
from sdm.models._huggingface import download_checkpoint
from sdm.models.chronos2.util import rollout_quantiles
from sdm.models.chronos3.block import _Encoder
from sdm.models.chronos3.ckpt import _remap_ckpt
from sdm.models.chronos3.recipe import default_recipe
from sdm.nn import ResidualMLP

_Size = Literal["tiny", "mini", "small", "base", "large"]

# Model dimensions and Hugging Face checkpoint revisions for upstream v3.0.0.
_CHECKPOINTS: dict[_Size, tuple[int, int, int, str]] = {
    "tiny": (384, 4, 8, "2e83f1493447bff4ff28c9e810298afca3d52273"),
    "mini": (512, 6, 8, "5cb6b99d5bc3d8c2817dd54045e683835aba4746"),
    "small": (768, 12, 12, "807c03969daac1d7048aa2af2b7dadcee11d4747"),
    "base": (1024, 24, 16, "82143e8cca0640097599f53020829e66423e1f20"),
    "large": (1536, 36, 24, "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"),
}
_QUANTILES = (0.001, 0.005, *(i / 100 for i in range(1, 100)), 0.995, 0.999)
_MEDIAN = _QUANTILES.index(0.5)
_PATHS = tuple(_QUANTILES.index(i / 10) for i in range(1, 10))
_NORMAL_KNOTS = tuple(map(NormalDist().inv_cdf, _QUANTILES))
_GAPS = tuple((hi - lo) / math.log(2.0) for lo, hi in pairwise(_NORMAL_KNOTS))
_INCREMENT_SCALE = (*_GAPS[:_MEDIAN], 0.0, *_GAPS[_MEDIAN:])


class Chronos3(_Chronos):
    """Chronos-3 for numeric time-series forecasting.

    See the `Chronos-3 release
    <https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language>`_.

    Each row is an ordered time step. The model forecasts one or more
    numerical targets jointly, with optional historical and future-known
    numerical covariates. It supports NaN observations, up to 32,768 context
    steps, and up to 1,024 forecast steps per pass. Longer horizons use
    quantile rollout. Each target has 103 ordered quantiles, with columns
    such as ``target__q001`` (0.1%), ``target__q01`` (1%), and
    ``target__q50`` (50%).

    This implements raw pointwise quantile forecasts with the learned
    no-text prefix, using the Apache-2.0 architecture and weights from
    upstream revision ``e92ce1f306e69c4a2f734057178dc33b7d11e218``.
    For upstream comparisons, disable context upsampling, symmetric
    averaging, trend differencing, nonnegative clipping, integer snapping,
    and the all-NaN fallback.

    Args:
        pretrained: Whether to load the pretrained checkpoint.
        device: The device.
        size: The size of the Chronos-3 checkpoint.

    Additional Forward Parameters:
        cross_learning (bool): Whether examples in the batch share
            information through group attention. Defaults to ``False``.
    """

    quantile_names = tuple(
        f"q{round(q * 100):02d}" if 0.01 <= q <= 0.99 else f"q{q * 1000:03.0f}"
        for q in _QUANTILES
    )
    paper: ClassVar[str] = (
        "https://www.amazon.science/blog/"
        "introducing-chronos-3-steering-forecasts-with-natural-language"
    )
    source: ClassVar[str] = (
        "https://github.com/amazon-science/chronos-forecasting/"
        "tree/e92ce1f306e69c4a2f734057178dc33b7d11e218"
    )
    release_date: ClassVar[str] = "2026-12-04"
    parameter_count: ClassVar[str] = "24.7M to 1.51B (upstream)"
    code_license: ClassVar[tuple[str, str]] = (
        "Apache-2.0",
        "https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/LICENSE",
    )
    weights_license: ClassVar[tuple[str, str]] = (
        "Apache-2.0",
        "https://huggingface.co/amazon/chronos-3-mini",
    )

    def __init__(
        self,
        pretrained: bool = True,
        device: torch.device | str | None = None,
        *,
        size: _Size = "mini",
    ) -> None:
        super().__init__(task=Task.regression)
        channels, num_layers, num_heads, revision = _CHECKPOINTS[size]
        self.model = _Chronos3(
            channels=channels,
            num_layers=num_layers,
            num_heads=num_heads,
            device="meta" if pretrained else device,
        )
        if pretrained:
            device = torch.get_default_device() if device is None else device
            path = download_checkpoint(
                repo_id=f"amazon/chronos-3-{size}",
                filename="model.safetensors",
                revision=revision,
            )
            # Load only the parameters used by numeric pointwise inference.
            dtype = self.model.reg_token.dtype
            with safe_open(path, framework="pt") as checkpoint:
                state = _remap_ckpt(
                    get_tensor=lambda key: checkpoint.get_tensor(key).to(
                        device=device, dtype=dtype
                    ),
                    num_layers=num_layers,
                )
            self.model.load_state_dict(state, assign=True)
        self.eval()

    def default_recipe(self) -> Recipe:
        r""":meta private:"""  # noqa: D415
        return default_recipe()


class _Chronos3(_ChronosModel):
    context_length = 32_768
    patch_size = 16
    max_output_patches = 64

    def __init__(
        self,
        channels: int,
        num_layers: int,
        num_heads: int,
        device: torch.device | str | None,
    ) -> None:
        super().__init__()
        hidden_channels = 4 * channels
        self.patch_embedding = ResidualMLP(
            in_channels=3 * self.patch_size,
            hidden_channels=hidden_channels,
            out_channels=channels,
            activation=SiLU(),
            device=device,
        )
        self.reg_token = Parameter(torch.zeros(1, channels, device=device))
        self.no_text_token = Parameter(torch.zeros(1, channels, device=device))
        self.frame = ResidualMLP(
            in_channels=11,
            hidden_channels=hidden_channels,
            out_channels=channels,
            activation=SiLU(),
            device=device,
        )
        self.encoder = _Encoder(
            channels=channels,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_channels=hidden_channels,
            device=device,
        )
        self.head = ResidualMLP(
            in_channels=channels,
            hidden_channels=hidden_channels,
            out_channels=len(_QUANTILES) * self.patch_size,
            activation=SiLU(),
            device=device,
        )

    def forward(
        self,
        context: Tensor,  # [..., C, R_context]
        query: Tensor,  # [..., C, R_query]
    ) -> Tensor:  # [..., C, Q, R_query]
        context = context.float()
        query = query.float()
        chunk_size = self.max_output_patches * self.patch_size
        chunks = query.split(chunk_size, dim=-1)
        out = self._predict(context, chunks[0])
        if len(chunks) == 1:
            return out

        forecasts = [out]
        paths = context.unsqueeze(-3).expand(
            *context.shape[:-2], len(_PATHS), *context.shape[-2:]
        )
        for known, future in pairwise(chunks):
            next_values = out[..., _PATHS, :].transpose(-3, -2)
            known = known.unsqueeze(-3)
            paths = torch.cat(
                (paths, next_values.where(known.isnan(), known)), dim=-1
            )[..., -self.context_length :]
            future = future.unsqueeze(-3).expand(
                *future.shape[:-2], len(_PATHS), *future.shape[-2:]
            )
            out = self._predict(paths, future)
            out = out.transpose(-4, -3).flatten(-3, -2)
            out = rollout_quantiles(out, _QUANTILES)
            forecasts.append(out)
        return torch.cat(forecasts, dim=-1)

    def _predict(self, context: Tensor, query: Tensor) -> Tensor:
        patch_size = self.patch_size
        horizon = query.size(-1)
        context = context[..., -self.context_length :]
        if context.size(-1) == 0:
            context = F.pad(context, (1, 0), value=torch.nan)

        observed = ~context.isnan()
        count = observed.sum(-1, keepdim=True)
        loc = context.nansum(-1, keepdim=True) / count.clamp_min(1)
        high = context.masked_fill(~observed, -torch.inf).amax(
            -1, keepdim=True
        )
        low = context.masked_fill(~observed, torch.inf).amin(-1, keepdim=True)
        constant = high == low
        loc = torch.where(constant, high, loc)
        centered = context.where(observed, loc) - loc
        var = centered.square().sum(-1, keepdim=True) / count.clamp_min(1)
        var = torch.where(count == 0, 1.0, var)
        scale = torch.where(var == 0, 1e-10, var).sqrt()

        history = F.pad(
            (centered / scale).asinh().masked_fill(~observed, torch.nan),
            (-context.size(-1) % patch_size, 0),
            value=torch.nan,
        ).unflatten(-1, (-1, patch_size))
        known = ~query.isnan()
        query = (query.where(known, loc) - loc) / scale
        future = F.pad(
            query.asinh().masked_fill(~known, torch.nan),
            (0, -horizon % patch_size),
            value=torch.nan,
        ).unflatten(-1, (-1, patch_size))
        values = torch.cat((history, future), dim=-2)
        mask = ~values.isnan()
        time = (
            torch.arange(
                -history.size(-2) * patch_size,
                future.size(-2) * patch_size,
                device=values.device,
                dtype=torch.float32,
            ).view(-1, patch_size)
            / 8192
        )
        tokens = torch.cat(
            (time.expand_as(values), values.masked_fill(~mask, 0.0), mask),
            dim=-1,
        )
        dtype = self.reg_token.dtype
        tokens = self.patch_embedding(tokens.to(dtype))

        # Each numeric forecast uses two no-text tokens and a frame token.
        frame = self.frame(_frame_features(context, loc, scale).to(dtype))
        prefix = self.no_text_token.expand(*tokens.shape[:-2], 2, -1)
        reg = self.reg_token.expand(*tokens.shape[:-2], 1, -1)
        n = history.size(-2)
        tokens = torch.cat(
            (
                prefix,
                frame.unsqueeze(-2),
                tokens[..., :n, :],
                reg,
                tokens[..., n:, :],
            ),
            dim=-2,
        )
        keep = mask.new_ones(tokens.shape[:-1])
        keep[..., 3 : 3 + n] = mask[..., :n, :].any(-1)

        out = self.head(self.encoder(tokens, keep, future.size(-2)))
        out = out.unflatten(-1, (len(_QUANTILES), patch_size))
        out = out.transpose(-3, -2).flatten(-2)[..., :horizon].float()
        median = out[..., _MEDIAN : _MEDIAN + 1, :]
        increments = (
            F.softplus(out) * out.new_tensor(_INCREMENT_SCALE)[:, None]
        )
        lower = median - increments[..., :_MEDIAN, :].flip(-2).cumsum(-2).flip(
            -2
        )
        upper = median + increments[..., _MEDIAN + 1 :, :].cumsum(-2)
        out = torch.cat((lower, median, upper), dim=-2)
        out = out.sinh() * scale.unsqueeze(-1) + loc.unsqueeze(-1)
        return out if self.training else out.cummax(dim=-2).values


def _frame_features(context: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
    # The frame records units and the spread of four trailing history windows.
    safe_scale = scale.clamp_min(1e-3)
    finite = context.isfinite()
    length = context.size(-1)
    steps = torch.arange(length, device=context.device)
    first = torch.where(finite, steps, length).amin(-1, keepdim=True)
    observed_length = length - first
    features = [
        (loc / safe_scale).asinh(),
        loc.sign() * loc.abs().log1p(),
        safe_scale.log(),
        (scale < 1e-3).to(scale.dtype),
    ]
    for divisor in (1, 2, 4, 8):
        width = (length + divisor - 1) // divisor
        window = context[..., -width:]
        keep = finite[..., -width:] & (
            steps[-width:] >= length - observed_length // divisor
        )
        count = keep.sum(-1, keepdim=True)
        ordered = window.masked_fill(~keep, torch.inf).sort(-1).values
        last = (count - 1).clamp_min(0)
        quartiles = last * context.new_tensor([0.25, 0.75])
        lo = quartiles.floor().long()
        hi = torch.minimum(lo + 1, last)
        left = ordered.gather(-1, lo).masked_fill(count == 0, 0.0)
        right = ordered.gather(-1, hi).masked_fill(count == 0, 0.0)
        q1, q3 = (left + (right - left) * (quartiles - lo)).split(1, dim=-1)
        spread = q3 - q1
        if divisor != 1:
            mean = window.masked_fill(~keep, 0).sum(-1, keepdim=True)
            mean = mean / count.clamp_min(1)
            var = (window - mean).masked_fill(~keep, 0).square()
            var = var.sum(-1, keepdim=True) / count.clamp_min(1)
            std = var.clamp_min((safe_scale * 1e-3).square()).sqrt()
            spread = torch.cat((std, spread), dim=-1)
        spread = torch.where(count >= 2, spread, 0.0)
        features.append((spread / safe_scale).clamp_min(1e-3).log())
    return torch.cat(features, dim=-1)
