# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerical checks for eager inference kernels against PyTorch."""

import math
from unittest.mock import patch

from typing import cast

import pytest
import torch

from sdm._kernels import eager_transformer
from sdm.nn import QASSMax, RotaryEmbedding
from sdm.testing import onlyCUDA

native = pytest.importorskip("sdm._kernels.triton.eager_transformer")
add_norm = native.add_norm
layer_norm = native.layer_norm
linear_gelu = native.linear_gelu


@pytest.mark.parametrize("channels", [128, 512])
@pytest.mark.parametrize("view", ["contiguous", "column", "prefix"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("bias", [False, True])
@onlyCUDA
def test_layer_norm(
    channels: int, view: str, dtype: torch.dtype, bias: bool
) -> None:
    x = torch.randn(2, 17, 7, channels, device="cuda", dtype=dtype)
    if view == "column":
        x = x.transpose(1, 2)
    elif view == "prefix":
        x = x[:, :, :4]
    module = torch.nn.LayerNorm(channels, bias=bias, device="cuda")
    with (
        torch.inference_mode(),
        torch.autocast(
            "cuda", dtype=torch.float16, enabled=dtype == torch.float16
        ),
    ):
        actual = layer_norm(x, module.weight, module.bias, module.eps)
        expected = module(x)
    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-3 if dtype == torch.float16 else 1e-5,
        atol=2e-3 if dtype == torch.float16 else 1e-5,
    )


@pytest.mark.parametrize("channels", [16, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@onlyCUDA
def test_rope(channels: int, dtype: torch.dtype) -> None:
    module = RotaryEmbedding(
        channels=channels, layout="split_half", device="cuda"
    )
    x = torch.randn(2, 17, 3 * 8 * channels, device="cuda", dtype=dtype)
    x = x[..., : 8 * channels].unflatten(-1, (8, channels))
    with torch.inference_mode():
        actual = native.rotary(x, native.rotary_tables(module.inv_freq, x.size(-3)))
        with patch.object(eager_transformer, "_native", None):
            expected = module(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("channels", [16, 64])
@pytest.mark.parametrize("key_len", [128, 1536, 6144])
@onlyCUDA
def test_qass(channels: int, key_len: int) -> None:
    module = QASSMax(channels=channels, num_heads=8, device="cuda")
    torch.nn.init.normal_(cast(torch.Tensor, module.gate[2].weight), std=0.1)
    torch.nn.init.normal_(cast(torch.Tensor, module.gate[2].bias), std=0.1)
    x = torch.randn(
        2, 17, 3 * 8 * channels, device="cuda", dtype=torch.float16
    )
    x = x[..., : 8 * channels].unflatten(-1, (8, channels))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        scale = module.scale(x.new_full((1, 1, 1), math.log(key_len)))
        actual = native.qass(x, module.gate[0].weight, module.gate[0].bias,
                             module.gate[2].weight, module.gate[2].bias, scale)
        with patch.object(eager_transformer, "_native", None):
            expected = module(x, key_len=key_len)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)


@pytest.mark.parametrize("channels", [128, 512])
@pytest.mark.parametrize("broadcast", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
@onlyCUDA
def test_add_norm(channels: int, broadcast: bool, inplace: bool) -> None:
    module = torch.nn.LayerNorm(channels, device="cuda")
    query = torch.randn(
        2, 17, 7, channels, device="cuda", dtype=torch.float16
    ).transpose(1, 2)
    if broadcast:
        query = query[0, 0].float()
    attention = torch.randn(
        2, 7, 17, channels, device="cuda", dtype=torch.float16
    )
    out = None
    if inplace:
        query = query.expand_as(attention).clone()
        out = query
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected = query + attention
        normalized = module(expected).half()
        actual, norm = add_norm(query, attention, module, out)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(norm, normalized, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("channels", [128, 512])
@pytest.mark.parametrize("rows", [17, 257])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.float32])
@onlyCUDA
def test_linear_gelu(channels: int, rows: int, weight_dtype: torch.dtype) -> None:
    x = torch.randn(rows, channels, device="cuda", dtype=torch.float16)
    weight = (
        torch.randn(2 * channels, channels, device="cuda", dtype=weight_dtype)
        / channels**0.5
    )
    bias = torch.randn(2 * channels, device="cuda", dtype=weight_dtype)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected = torch.nn.functional.gelu(
            torch.nn.functional.linear(x, weight, bias)
        )
        actual = linear_gelu(x, weight, bias)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
