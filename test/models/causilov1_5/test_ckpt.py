# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
from torch import Tensor

from sdm.models.causilov1_5.ckpt import remap_ckpt
from sdm.models.causilov1_5.model import _CausiloV1_5


def _distinct_values(*shape: int, offset: float, scale: float = 1.0) -> Tensor:
    # Distinct, mixed-sign values, as in the upstream reference scripts.
    values = torch.arange(math.prod(shape)) * 0.37 + offset
    return values.sin().reshape(shape) * scale


def _attention(
    channels: int,
    num_heads: int,
    query_scaling: bool,
) -> dict[str, tuple[int, ...]]:
    # An upstream `Attention`: packed `[q; k; v]` and output projections, and
    # the gains of its query scaling.
    shapes: dict[str, tuple[int, ...]] = {
        "projection.weight": (3 * channels, channels),
        "projection.bias": (3 * channels,),
        "output.weight": (channels, channels),
        "output.bias": (channels,),
    }
    if query_scaling:
        head_channels = channels // num_heads
        shapes |= {
            "scaling.length.0.weight": (64, 1),
            "scaling.length.0.bias": (64,),
            "scaling.length.2.weight": (channels, 64),
            "scaling.length.2.bias": (channels,),
            "scaling.content.0.weight": (64, head_channels),
            "scaling.content.0.bias": (64,),
            "scaling.content.2.weight": (head_channels, 64),
            "scaling.content.2.bias": (head_channels,),
        }
    return shapes


def _feedforward(channels: int) -> dict[str, tuple[int, ...]]:
    return {
        "feedforward.value.weight": (2 * channels, channels),
        "feedforward.value.bias": (2 * channels,),
        "feedforward.gate.weight": (2 * channels, channels),
        "feedforward.gate.bias": (2 * channels,),
        "feedforward.output.weight": (channels, 2 * channels),
        "feedforward.output.bias": (channels,),
        "feedforward_norm.weight": (channels,),
    }


def _attention_layer(
    prefix: str,
    channels: int,
    num_heads: int,
    query_scaling: bool,
) -> dict[str, tuple[int, ...]]:
    # An upstream `AttentionLayer`: a normed attention and a feed-forward.
    attention = _attention(channels, num_heads, query_scaling)
    shapes = {f"attention.{name}": size for name, size in attention.items()}
    shapes |= {"attention_norm.weight": (channels,)} | _feedforward(channels)
    return {prefix + name: size for name, size in shapes.items()}


def _upstream_ckpt(num_classes: int) -> dict[str, Tensor]:
    # Upstream's state dict at the dimensions of the reference: four channels
    # and two layers per stage, two heads everywhere, seven inducing points,
    # four readout tokens and three quantiles in regression.
    D, W, H = 4, 16, 2
    shapes: dict[str, tuple[int, ...]] = {
        "feature_embedding.frequencies": (1, 16),
        "feature_embedding.rank_frequencies": (1, 4),
        "feature_embedding.missing": (1, D),
        "feature_embedding.projection.weight": (D, 41),
        "feature_embedding.projection.bias": (D,),
        "feature_embedding.target.projection.weight": (D, num_classes or 1),
        "feature_embedding.target.projection.bias": (D,),
        "row.latents": (4, D),
        "row.output_norm.weight": (D,),
        "prediction.target.projection.weight": (W, num_classes or 1),
        "prediction.target.projection.bias": (W,),
        "prediction.head.normalize.weight": (W,),
        "prediction.head.hidden.weight": (2 * W, W),
        "prediction.head.hidden.bias": (2 * W,),
        "prediction.head.output.weight": (num_classes or 3, 2 * W),
        "prediction.head.output.bias": (num_classes or 3,),
    }
    for i in range(2):
        column = f"columns.layers.{i}."
        shapes[f"{column}latents"] = (7, D)
        shapes |= _attention_layer(f"{column}gather.", D, H, True)
        shapes |= _attention_layer(f"{column}broadcast.", D, H, False)
        row = f"row.layers.{i}."
        for name in ("gather", "broadcast"):
            shapes |= {
                f"{row}{name}.{key}": size
                for key, size in _attention(D, H, True).items()
            }
            shapes[f"{row}{name}_norm.weight"] = (D,)
        shapes |= {
            f"{row}{key}": size for key, size in _feedforward(D).items()
        }
        shapes |= _attention_layer(f"prediction.layers.{i}.", W, H, True)

    # Each parameter by formula from its index in the sorted state dict.
    ckpt = {}
    for i, name in enumerate(sorted(shapes)):
        if "norm" in name:
            scale = 1.0
        elif name.endswith(".bias"):
            scale = 0.1
        elif ".scaling." in name and ".2." in name:
            scale = 0.05
        else:
            scale = 0.4
        ckpt[name] = _distinct_values(
            *shapes[name], offset=0.1 * i, scale=scale
        )
    return ckpt


def _table() -> Tensor:
    # The first three rows are context; NaN in context and query rows.
    nan = math.nan
    return torch.tensor(
        [
            [0.7, nan, 1.9],
            [-1.3, 0.2, -0.4],
            [0.7, -0.6, 0.3],
            [2.4, -0.6, nan],
            [-0.2, 1.1, -0.4],
        ]
    )


@pytest.mark.parametrize("num_classes", [10, 0])
def test_remap_ckpt(num_classes: int) -> None:
    # Reference: `causilo.v1_5.execution.runner.ModelRunner._predict_direct`
    # with upstream's state dict.
    module = _CausiloV1_5(
        num_classes=num_classes,
        num_quantiles=0 if num_classes else 3,
        channels=4,
        num_embedding_layers=2,
        num_embedding_col_heads=2,
        num_embedding_row_heads=2,
        num_inducing_points=7,
        num_readout_tokens=4,
        num_icl_layers=2,
        num_icl_heads=2,
    )
    ckpt = _upstream_ckpt(num_classes)

    module.load_state_dict(remap_ckpt(ckpt, is_classifier=num_classes > 0))

    if num_classes:
        y = torch.tensor([2, 0, 7])
        expected = torch.tensor(
            [
                [
                    1.598008,
                    0.94071889,
                    -0.15476477,
                    -1.1394506,
                    -1.5247023,
                    -1.1277626,
                    -0.16243669,
                    0.87066472,
                    1.4386438,
                    1.2468683,
                ],
                [
                    1.6258535,
                    0.98068887,
                    -0.12284782,
                    -1.131699,
                    -1.5450293,
                    -1.1659068,
                    -0.19914186,
                    0.85392797,
                    1.4503245,
                    1.2810696,
                ],
            ]
        )
    else:
        y = torch.tensor([0.3, -1.1, 0.8])
        expected = torch.tensor(
            [
                [1.5848221, 0.81618875, -0.32777375],
                [1.619728, 0.84893906, -0.31371194],
            ]
        )
    torch.testing.assert_close(module(_table(), y), expected)


def test_remap_ckpt_rejects_unknown_parameters() -> None:
    ckpt = _upstream_ckpt(num_classes=10)
    ckpt["prediction.layers.0.attention.extra.weight"] = torch.ones(1)

    with pytest.raises(ValueError, match="Unexpected checkpoint parameter"):
        remap_ckpt(ckpt, is_classifier=True)
