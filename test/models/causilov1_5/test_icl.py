# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import cast

import pytest
import torch
from torch import Tensor
from torch.nn import Embedding

from sdm.cache import Cache
from sdm.models.causilov1_5.icl import ICLBlock
from sdm.testing import withCUDA


def _distinct_values(*shape: int, offset: float, scale: float = 1.0) -> Tensor:
    # Distinct, mixed-sign values, as in the upstream reference scripts.
    values = torch.arange(math.prod(shape)) * 0.37 + offset
    return values.sin().reshape(shape) * scale


def _fill_parameters(
    module: torch.nn.Module,
    spec: dict[str, tuple[float, float]],
) -> None:
    # Every parameter from `{name: (offset, scale)}`; all must be listed.
    params = dict(module.named_parameters())
    assert params.keys() == spec.keys()
    with torch.no_grad():
        for name, (offset, scale) in spec.items():
            param = params[name]
            param.copy_(
                _distinct_values(*param.size(), offset=offset, scale=scale)
            )


def _icl_block(num_classes: int, device: torch.device) -> ICLBlock:
    # Eight channels in two heads, two layers; three quantiles in regression.
    module = ICLBlock(
        num_classes=num_classes,
        out_channels=num_classes or 3,
        channels=8,
        num_layers=2,
        num_heads=2,
        device=device,
    )
    spec = {
        "norm.weight": (0.8, 1.0),
        "head.0.weight": (0.9, 0.4),
        "head.0.bias": (1.0, 0.1),
        "head.2.weight": (1.1, 0.4),
        "head.2.bias": (1.2, 0.1),
    }
    if num_classes:
        spec["y_emb.weight"] = (0.6, 2.0)  # Overwritten below.
    else:
        spec |= {"y_lin.weight": (0.6, 2.0), "y_lin.bias": (0.7, 0.1)}
    for i in range(2):
        base = 2.0 + 10 * i
        spec |= {
            f"layers.{i}.{name}": (base + offset, scale)
            for name, (offset, scale) in {
                "attn.qkv_lin.weight": (0.0, 0.5),
                "attn.qkv_lin.bias": (0.1, 0.1),
                "attn.out_lin.weight": (0.2, 0.4),
                "attn.out_lin.bias": (0.3, 0.1),
                "query_norm.weight": (0.4, 1.0),
                "attn.query_scaling.scale.0.weight": (0.5, 0.5),
                "attn.query_scaling.scale.0.bias": (0.6, 0.3),
                "attn.query_scaling.scale.2.weight": (0.7, 0.05),
                "attn.query_scaling.scale.2.bias": (0.8, 0.1),
                "attn.query_scaling.gate.0.weight": (0.9, 0.4),
                "attn.query_scaling.gate.0.bias": (1.0, 0.2),
                "attn.query_scaling.gate.2.weight": (1.1, 0.05),
                "attn.query_scaling.gate.2.bias": (1.2, 0.05),
                "mlp.1.up_lin.weight": (1.3, 0.4),
                "mlp.1.up_lin.bias": (1.4, 0.1),
                "mlp.1.gate_lin.weight": (1.5, 0.4),
                "mlp.1.gate_lin.bias": (1.6, 0.1),
                "mlp.1.down_lin.weight": (1.7, 0.3),
                "mlp.1.down_lin.bias": (1.8, 0.1),
                "mlp.0.weight": (1.9, 1.0),
            }.items()
        }
    _fill_parameters(module, spec)
    if num_classes:
        # Upstream embeds one-hot classes with a linear layer; the embedding's
        # rows are that layer's weight columns plus its bias.
        weight = _distinct_values(8, num_classes, offset=0.6, scale=2.0)
        bias = _distinct_values(8, offset=0.7, scale=0.1)
        with torch.no_grad():
            cast(Embedding, module.y_emb).weight.copy_(weight.T + bias)
    return module


def _check_paths(module: ICLBlock, x: Tensor, y: Tensor, out: Tensor) -> None:
    # Without gradients, the layers write into `x`.
    with torch.no_grad():
        torch.testing.assert_close(module(x.clone(), y), out)

    # The context recorded in `fit` predicts the query rows alone.
    for grad in (True, False):
        with torch.set_grad_enabled(grad):
            cache = Cache()
            module(x[:3].clone(), y, cache=cache)
            replayed = module(x[3:].clone(), y[:0], cache=cache.freeze())
        torch.testing.assert_close(replayed, out)


@withCUDA
def test_icl_block_classification(device: torch.device) -> None:
    # Reference: `causilo.v1_5.execution.predictor.PredictionRunner` on a
    # classifier with these dimensions.
    module = _icl_block(num_classes=10, device=device)
    x = _distinct_values(5, 8, offset=0.3, scale=1.5).to(device)
    y = torch.tensor([2, 0, 7], device=device)

    out = module(x.clone(), y)

    expected = torch.tensor(
        [
            [
                0.59186018,
                0.82974094,
                0.95888519,
                0.96247846,
                0.84014529,
                0.60798931,
                0.29646733,
                -0.05359466,
                -0.39636996,
                -0.68701923,
            ],
            [
                0.35399342,
                0.4976041,
                0.57580912,
                0.57843804,
                0.50524348,
                0.36591715,
                0.1788082,
                -0.031493828,
                -0.23739192,
                -0.41190377,
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))
    _check_paths(module, x, y, out)


@withCUDA
def test_icl_block_regression(device: torch.device) -> None:
    # Reference: `causilo.v1_5.execution.predictor.PredictionRunner` on a
    # regressor with these dimensions.
    module = _icl_block(num_classes=0, device=device)
    x = _distinct_values(5, 8, offset=0.3, scale=1.5).to(device)
    y = torch.tensor([0.3, -1.1, 0.8], device=device)

    out = module(x.clone(), y)

    expected = torch.tensor(
        [
            [0.61636889, 0.84710687, 0.96684289],
            [0.39742127, 0.5351463, 0.60256767],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))
    _check_paths(module, x, y, out)


@withCUDA
@pytest.mark.parametrize("num_classes", [0, 10])
def test_icl_head_autocast(device: torch.device, num_classes: int) -> None:
    module = _icl_block(num_classes, device)
    x = _distinct_values(5, 8, offset=0.3, scale=1.5).to(device)
    y = torch.tensor(
        [2, 0, 7] if num_classes else [0.3, -1.1, 0.8], device=device
    )
    dtypes = (
        (torch.float16, torch.bfloat16)
        if device.type == "cuda"
        else (torch.bfloat16,)
    )

    for dtype in dtypes:
        with torch.no_grad(), torch.autocast(device.type, dtype=dtype):
            out = module(x.clone(), y)

        assert out.dtype == torch.float32
