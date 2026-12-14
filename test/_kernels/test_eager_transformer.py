# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerical checks for eager inference kernels against PyTorch."""

import math
from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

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
        actual = native.rotary(
            x, native.rotary_tables(module.inv_freq, x.size(-3))
        )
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
        actual = native.qass(
            x,
            module.gate[0].weight,
            module.gate[0].bias,
            module.gate[2].weight,
            module.gate[2].bias,
            scale,
        )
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
def test_linear_gelu(
    channels: int, rows: int, weight_dtype: torch.dtype
) -> None:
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


@onlyCUDA
@pytest.mark.parametrize(
    ("queries", "keys"),
    [(20, 20), (68, 68), (4, 68), (128, 96), (4, 260), (4, 512)],
)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("scale", [None, 0.5, 0.125])
def test_short_attention(
    queries: int, keys: int, strided: bool, scale: float | None
) -> None:
    heads, channels = 8, 16
    width = channels * heads * (3 if strided else 1)
    q = torch.randn(256, queries, width, device="cuda", dtype=torch.float16)
    k = torch.randn(256, keys, width, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    q = q[..., : heads * channels].unflatten(-1, (heads, channels))
    k = k[..., : heads * channels].unflatten(-1, (heads, channels))
    v = v[..., : heads * channels].unflatten(-1, (heads, channels))
    with torch.inference_mode():
        actual = eager_transformer.short_attention(q, k, v, scale=scale)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            scale=scale,
        ).transpose(1, 2)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@onlyCUDA
@pytest.mark.parametrize("channels", [128, 512])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("inplace", [False, True])
def test_project_residual_norm(
    channels: int, dtype: torch.dtype, inplace: bool
) -> None:
    x = torch.randn(2, 34, channels, device="cuda", dtype=dtype)[:, ::2]
    attention = torch.randn(
        2, 17, channels, device="cuda", dtype=torch.float16
    )
    weight = torch.randn(channels, channels, device="cuda") / channels**0.5
    bias = torch.randn(channels, device="cuda")
    norm = torch.nn.LayerNorm(channels, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected = torch.nn.functional.linear(attention, weight, bias) + x
        normalized = norm(expected).half()
        actual = eager_transformer.project_add_norm(
            attention,
            x,
            weight,
            bias,
            norm.weight,
            norm.bias,
            norm.eps,
            out=x if inplace else None,
        )
    assert actual is not None
    torch.testing.assert_close(actual[0], expected, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(actual[1], normalized, rtol=2e-3, atol=2e-3)


@onlyCUDA
@pytest.mark.parametrize("channels", [128, 512])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("inplace", [False, True])
def test_linear_residual(
    channels: int, dtype: torch.dtype, inplace: bool
) -> None:
    residual = torch.randn(2, 34, channels, device="cuda", dtype=dtype)[:, ::2]
    x = torch.randn(2, 17, 2 * channels, device="cuda", dtype=torch.float16)
    weight = (
        torch.randn(channels, 2 * channels, device="cuda")
        / (2 * channels) ** 0.5
    )
    bias = torch.randn(channels, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected = torch.nn.functional.linear(x, weight, bias) + residual
        actual = eager_transformer.linear_add(
            x, weight, bias, residual, out=residual if inplace else None
        )
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@onlyCUDA
@pytest.mark.parametrize("seq", [20, 68, 260])
@pytest.mark.parametrize("extra", [0, 32])
@pytest.mark.parametrize("strided", [False, True])
def test_normalize_project_rotate(seq: int, extra: int, strided: bool) -> None:
    x = torch.randn(
        2, seq * (2 if strided else 1), 128, device="cuda", dtype=torch.float16
    )
    if strided:
        x = x[:, ::2]
    weight = torch.randn(384, 128, device="cuda") / 128**0.5
    bias = torch.randn(384, device="cuda")
    norm = torch.nn.LayerNorm(128, device="cuda")
    rope = RotaryEmbedding(channels=16, layout="split_half", device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        projected = torch.nn.functional.linear(norm(x), weight, bias)
        q, k, v = projected.unflatten(-1, (3, 8, 16)).unbind(-3)
        expected = (rope(q), rope(k), v)
        table = native.rotary_tables(rope.inv_freq, seq + extra)
        actual = eager_transformer.norm_qkv_rope(
            x, norm.weight, norm.bias, weight, bias, table, norm.eps
        )
        assert actual is not None
        actual = actual.unflatten(-1, (3, 8, 16)).unbind(-3)
    for result, reference in zip(actual, expected, strict=True):
        # GEMM rounding differences can add when RoPE combines two FP16 terms.
        torch.testing.assert_close(result, reference, rtol=2e-3, atol=4e-3)
        assert (
            result.float() - reference.float()
        ).square().mean().sqrt() < 1e-3


@onlyCUDA
@pytest.mark.parametrize("channels", [128, 512])
def test_scalar_mlp(channels: int) -> None:
    x = torch.randn(1, 1, 1, device="cuda", dtype=torch.float16)
    w1 = torch.randn(64, 1, device="cuda")
    b1 = torch.randn(64, device="cuda")
    w2 = torch.randn(channels, 64, device="cuda") / 64**0.5
    b2 = torch.randn(channels, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected = torch.nn.functional.linear(
            torch.nn.functional.gelu(torch.nn.functional.linear(x, w1, b1)),
            w2,
            b2,
        )
        actual = eager_transformer.scalar_mlp(x, w1, b1, w2, b2)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@onlyCUDA
@pytest.mark.parametrize("channels", [16, 64])
@pytest.mark.parametrize("key_len", [1, 97, 75000])
@pytest.mark.parametrize("strided", [False, True])
def test_qass_complete(channels: int, key_len: int, strided: bool) -> None:
    module = QASSMax(channels=channels, num_heads=8, device="cuda")
    with torch.no_grad():
        last = cast(torch.nn.Linear, module.gate[-1])
        last.weight.normal_(std=0.02)
        last.bias.normal_(std=0.02)
    x = torch.randn(2, 34, 8, channels, device="cuda", dtype=torch.float16)
    if strided:
        x = x[:, ::2]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        actual = module(x, key_len=key_len)
        with patch.object(eager_transformer, "_native", None):
            expected = module(x, key_len=key_len)
    torch.testing.assert_close(actual, expected, rtol=4e-3, atol=4e-3)


@onlyCUDA
@pytest.mark.parametrize("rows", [17, 73])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_cross_attention_block(
    rows: int, weight_dtype: torch.dtype, bias: bool, packed: bool
) -> None:
    query = torch.randn(2, 3, rows, 128, device="cuda", dtype=torch.float16)
    if packed:
        kv = torch.randn(2, 3, 128, 256, device="cuda", dtype=torch.float16)
        key, value = kv.chunk(2, dim=-1)
    else:
        key = torch.randn(2, 3, 128, 128, device="cuda", dtype=torch.float16)
        value = torch.randn_like(key)
    norm_weight = torch.randn(128, device="cuda", dtype=weight_dtype) * 0.1 + 1
    mlp_norm_weight = torch.randn_like(norm_weight) * 0.1 + 1
    norm_bias = torch.randn_like(norm_weight) * 0.02 if bias else None
    mlp_norm_bias = torch.randn_like(norm_weight) * 0.02 if bias else None
    qkv_weight = (
        torch.randn(384, 128, device="cuda", dtype=weight_dtype) * 0.02
    )
    projection_weight = (
        torch.randn(128, 128, device="cuda", dtype=weight_dtype) * 0.02
    )
    first_weight = (
        torch.randn(256, 128, device="cuda", dtype=weight_dtype) * 0.02
    )
    last_weight = (
        torch.randn(128, 256, device="cuda", dtype=weight_dtype) * 0.02
    )
    qkv_bias = (
        torch.randn(384, device="cuda", dtype=weight_dtype) * 0.02
        if bias
        else None
    )
    projection_bias = torch.randn_like(norm_weight) * 0.02 if bias else None
    first_bias = (
        torch.randn(256, device="cuda", dtype=weight_dtype) * 0.02
        if bias
        else None
    )
    last_bias = torch.randn_like(norm_weight) * 0.02 if bias else None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        normalized = F.layer_norm(
            query.float(), (128,), norm_weight, norm_bias, 1e-5
        ).half()
        projected = F.linear(
            normalized,
            qkv_weight[:128],
            None if qkv_bias is None else qkv_bias[:128],
        )
        attended = (
            F.scaled_dot_product_attention(
                projected.reshape(-1, rows, 8, 16).transpose(1, 2),
                key.reshape(-1, 128, 8, 16).transpose(1, 2),
                value.reshape(-1, 128, 8, 16).transpose(1, 2),
            )
            .transpose(1, 2)
            .reshape_as(query)
        )
        residual = (
            F.linear(attended, projection_weight, projection_bias) + query
        )
        normalized = F.layer_norm(
            residual.float(), (128,), mlp_norm_weight, mlp_norm_bias, 1e-5
        ).half()
        expected = (
            F.linear(
                F.gelu(F.linear(normalized, first_weight, first_bias)),
                last_weight,
                last_bias,
            )
            + residual
        )
        actual = native.cross_attention_block(
            query=query,
            key=key,
            value=value,
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            qkv_weight=qkv_weight,
            qkv_bias=qkv_bias,
            projection_weight=projection_weight,
            projection_bias=projection_bias,
            mlp_norm_weight=mlp_norm_weight,
            mlp_norm_bias=mlp_norm_bias,
            first_weight=first_weight,
            first_bias=first_bias,
            last_weight=last_weight,
            last_bias=last_bias,
            eps=1e-5,
            mlp_eps=1e-5,
        )
    torch.testing.assert_close(actual, expected, rtol=4e-3, atol=4e-3)
