# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Any, Literal, Never, cast
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from sdm.cache import (
    Float8PerHead,
    Float8Tensor,
    Int8KeyFloat8Value,
    KVCacheEntry,
    KVCacheFormat,
    QuantizedTensor,
)
from sdm.nn import (
    SDPA,
    Attention,
    QASSMax,
    SoftplusScale,
    TransformerBlock,
)
from sdm.nn.attention import _chunk
from sdm.nn.attention_backend import (
    AttentionBackend,
    FP8QueryScaleAttentionBackend,
    SageAttentionBackend,
    TorchAttentionBackend,
)
from sdm.testing import onlyCUDA, withCUDA


def reference_sdpa(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None = None,
    scale: float | None = None,
) -> Tensor:
    # Expand KV for MQA and GQA
    groups = query.size(-2) // key.size(-2)
    key = key.repeat_interleave(groups, dim=-2)
    value = value.repeat_interleave(groups, dim=-2)
    return F.scaled_dot_product_attention(
        query=query.transpose(-3, -2),
        key=key.transpose(-3, -2),
        value=value.transpose(-3, -2),
        attn_mask=attn_mask,
        scale=scale,
    ).transpose(-3, -2)


@withCUDA
def test_attention_transforms(device: torch.device) -> None:
    module = Attention(
        channels=4,
        num_query_heads=2,
        query_transform=torch.nn.Sequential(
            torch.nn.RMSNorm(2, eps=1e-6, device=device),
            SoftplusScale(2, device=device),
        ),
        key_transform=torch.nn.RMSNorm(2, eps=1e-6, device=device),
        scale=1.0,
        device=device,
    )
    query = torch.randn(2, 3, 4, device=device)

    assert module(query).shape == query.shape


@withCUDA
@pytest.mark.parametrize(
    "num_key_value_heads",
    [
        pytest.param(None, id="mha"),
        pytest.param(1, id="mqa"),
        pytest.param(2, id="gqa"),
    ],
)
def test_sdpa(
    device: torch.device,
    num_key_value_heads: int | None,
) -> None:
    channels = 3
    num_query_heads = 4
    module = SDPA(
        num_query_heads=num_query_heads,
        num_key_value_heads=num_key_value_heads,
    )
    if num_key_value_heads is None:
        num_key_value_heads = num_query_heads

    # Match torch SDPA for unbatched query, key, and value tensors.
    query = torch.randn(4, num_query_heads, channels, device=device)
    key = torch.randn(5, num_key_value_heads, channels, device=device)
    value = torch.randn(5, num_key_value_heads, channels, device=device)

    out = module(query=query, key=key, value=value)

    expected = reference_sdpa(query=query, key=key, value=value)
    torch.testing.assert_close(out, expected)

    # Broadcast batch dimensions and apply a boolean attention mask.
    query = torch.randn(2, 3, num_query_heads, channels, device=device)
    key = torch.randn(5, num_key_value_heads, channels, device=device)
    value = torch.randn(1, 5, num_key_value_heads, channels, device=device)
    attn_mask = torch.randint(0, 2, (1, 3, 5), dtype=torch.bool, device=device)

    out = module(
        query=query,
        key=key,
        value=value,
        attn_mask=attn_mask,
    )
    expected = reference_sdpa(
        query=query,
        key=key.expand(2, -1, -1, -1),
        value=value.expand(2, -1, -1, -1),
        attn_mask=attn_mask,
    )
    torch.testing.assert_close(out, expected)

    # Empty key/value sequences produce a zero attention result.
    query = torch.randn(2, 3, num_query_heads, channels, device=device)
    key = torch.empty(1, 0, num_key_value_heads, channels, device=device)
    value = torch.empty(2, 0, num_key_value_heads, channels, device=device)
    out = module(
        query=query,
        key=key,
        value=value,
    )
    assert out.size() == query.size()
    torch.testing.assert_close(out, torch.zeros_like(query))

    # Apply sequence lengths to mask keys.
    batch_size = 2
    query_len = 4
    key_value_len = 5
    query = torch.randn(
        batch_size,
        query_len,
        num_query_heads,
        channels,
        device=device,
    )
    key = torch.randn(
        batch_size,
        key_value_len,
        num_key_value_heads,
        channels,
        device=device,
    )
    value = torch.randn(
        batch_size,
        key_value_len,
        num_key_value_heads,
        channels,
        device=device,
    )
    value[0, 3:] = 1000
    value[1, 1:] = -1000
    seqused_key_value = torch.tensor([3, 1], dtype=torch.int32, device=device)

    out = module(
        query=query,
        key=key,
        value=value,
        seqused_key_value=seqused_key_value,
    )

    key_index = torch.arange(key_value_len, device=device).view(
        1, 1, key_value_len
    )
    attn_mask = key_index < seqused_key_value.view(batch_size, 1, 1, 1)
    attn_mask = attn_mask.expand(batch_size, 1, query_len, key_value_len)
    expected = reference_sdpa(
        query=query,
        key=key,
        value=value,
        attn_mask=attn_mask,
    )
    torch.testing.assert_close(out, expected)

    # Test rows share the same in-context training examples.
    batch_size = 2
    num_test = 4
    num_queries = 1
    num_train = 5
    query = torch.randn(
        batch_size,
        num_test,
        num_queries,
        num_query_heads,
        channels,
        device=device,
    )
    key = torch.randn(
        batch_size,
        1,
        num_train,
        num_key_value_heads,
        channels,
        device=device,
    )
    value = torch.randn(
        batch_size,
        1,
        num_train,
        num_key_value_heads,
        channels,
        device=device,
    )

    out = module(query=query, key=key, value=value)
    expected = reference_sdpa(
        query=query,
        key=key.expand(-1, num_test, -1, -1, -1),
        value=value.expand(-1, num_test, -1, -1, -1),
    )
    torch.testing.assert_close(out, expected)


@withCUDA
def test_sdpa_scale(device: torch.device) -> None:
    channels = 4
    num_heads = 2
    scale = 1.0
    module = SDPA(num_query_heads=num_heads, scale=scale)
    query = torch.randn(2, 3, num_heads, channels, device=device)
    key = torch.randn(2, 5, num_heads, channels, device=device)
    value = torch.randn(2, 5, num_heads, channels, device=device)

    out = module(query=query, key=key, value=value)
    expected = reference_sdpa(
        query=query,
        key=key,
        value=value,
        scale=scale,
    )

    torch.testing.assert_close(out, expected)


@withCUDA
def test_sdpa_additive_bias(device: torch.device) -> None:
    module = SDPA(num_query_heads=2)
    query = torch.randn(2, 4, 2, 8, device=device)
    key = torch.randn(5, 2, 8, device=device)
    value = torch.randn_like(key)
    bias = torch.randn(2, 2, 1, 5, device=device, requires_grad=True)

    out = module(query=query, key=key, value=value, attn_mask=bias)
    expected = reference_sdpa(
        query=query,
        key=key,
        value=value,
        attn_mask=bias,
    )
    torch.testing.assert_close(out, expected)
    (gradient,) = torch.autograd.grad(out.square().sum(), bias)
    (expected_gradient,) = torch.autograd.grad(expected.square().sum(), bias)
    torch.testing.assert_close(gradient, expected_gradient)


@withCUDA
@pytest.mark.parametrize("value_channels", [8, 4])
def test_sdpa_empty_batch(device: torch.device, value_channels: int) -> None:
    # Empty key/value batches should give empty results, even with queries.
    module = SDPA(num_query_heads=2)
    query = torch.randn(3, 2, 8, dtype=torch.bfloat16, device=device)
    key = torch.randn(0, 5, 2, 8, dtype=torch.bfloat16, device=device)
    value = torch.randn(
        0, 5, 2, value_channels, dtype=torch.bfloat16, device=device
    )
    for tensor in (query, key, value):
        tensor.requires_grad_()

    out = module(query=query, key=key, value=value)
    assert out.size() == (0, 3, 2, value_channels)
    out.sum().backward()
    for tensor in (query, key, value):
        torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))


def test_sdpa_errors() -> None:
    channels = 3
    num_heads = 2
    module = SDPA(num_query_heads=num_heads)

    query = torch.randn(1, 2, num_heads, channels)
    key = torch.randn(1, 2, num_heads, channels)
    value = torch.randn(1, 2, num_heads, channels)
    attn_mask = torch.ones(1, 2, 2, dtype=torch.bool)

    with pytest.raises(ValueError, match="Cannot pass both"):
        module(
            query=query,
            key=key,
            value=value,
            seqused_key_value=torch.tensor([1], dtype=torch.int32),
            attn_mask=attn_mask,
        )

    with pytest.raises(
        ValueError,
        match=r"`seqused_key_value` must have dtype torch\.int32",
    ):
        module(
            query=query,
            key=key,
            value=value,
            seqused_key_value=torch.tensor([1], dtype=torch.int64),
        )

    with pytest.raises(ValueError, match="must be divisible"):
        SDPA(num_query_heads=4, num_key_value_heads=3)


def reference_lse(query: Tensor, key: Tensor, scale: float) -> Tensor:
    groups = query.size(-2) // key.size(-2)
    key = key.repeat_interleave(groups, dim=-2)
    logits = torch.einsum("...qhc,...khc->...qhk", query, key)
    return logits.mul(scale).logsumexp(dim=-1)  # [..., Q, H]


@withCUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sdpa_lse(device: torch.device, dtype: torch.dtype) -> None:
    module = SDPA(num_query_heads=4, num_key_value_heads=2)
    query = torch.randn(2, 37, 4, 8, device=device, dtype=dtype)
    key = torch.randn(2, 11, 2, 8, device=device, dtype=dtype)
    value = torch.randn(2, 11, 2, 16, device=device, dtype=dtype)

    out, lse = module(query, key, value, return_lse=True)

    assert out.dtype == dtype
    assert lse.dtype == torch.float32
    query, key, value = query.float(), key.float(), value.float()
    torch.testing.assert_close(
        actual=out.float(),
        expected=reference_sdpa(query, key, value),
        rtol=2e-3,
        atol=2e-3,
    )
    torch.testing.assert_close(
        actual=lse,
        expected=reference_lse(query, key, scale=8**-0.5),
        rtol=2e-3,
        atol=2e-3,
    )

    out, lse = module(query, key[:, :0], value[:, :0], return_lse=True)
    torch.testing.assert_close(out, query.new_zeros(2, 37, 4, 16))
    torch.testing.assert_close(lse, query.new_full((2, 37, 4), -torch.inf))


@onlyCUDA
def test_sdpa_lse_large_batch() -> None:
    module = SDPA(num_query_heads=1)
    query = torch.randn(65_537, 3, 1, 8, device="cuda", dtype=torch.float16)
    key = torch.randn(65_537, 2, 1, 8, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        _, lse = module(query, key, key, return_lse=True)

    torch.testing.assert_close(
        actual=lse,
        expected=reference_lse(query.float(), key.float(), scale=8**-0.5),
        rtol=2e-3,
        atol=2e-3,
    )


@withCUDA
def test_sdpa_lse_unsupported(device: torch.device) -> None:
    module = SDPA(num_query_heads=4)
    query = torch.randn(2, 5, 4, 8, device=device, requires_grad=True)
    key = torch.randn(2, 3, 4, 8, device=device)

    with pytest.raises(RuntimeError, match="does not support this SDPA call"):
        module(query, key, key, return_lse=True)


@withCUDA
@pytest.mark.parametrize(
    "num_key_value_heads",
    [
        pytest.param(None, id="mha"),
        pytest.param(1, id="mqa"),
        pytest.param(2, id="gqa"),
    ],
)
@pytest.mark.parametrize("qassmax", [False, True])
def test_attention(
    device: torch.device,
    num_key_value_heads: int | None,
    qassmax: bool,
) -> None:
    channels = 8
    num_query_heads = 4
    module = Attention(
        channels=channels,
        num_query_heads=num_query_heads,
        num_key_value_heads=num_key_value_heads,
        query_scaling=QASSMax(
            channels // num_query_heads,
            num_query_heads,
            device=device,
        )
        if qassmax
        else None,
        device=device,
    )
    if num_key_value_heads is None:
        num_key_value_heads = num_query_heads
    head_dim = channels // num_query_heads
    expected_qkv = (num_query_heads + 2 * num_key_value_heads) * head_dim
    assert module.qkv_lin.out_features == expected_qkv

    query = torch.randn(2, 4, channels, device=device)
    key_value = torch.randn(2, 5, channels, device=device)
    attn_mask = torch.randint(
        0, 2, (2, 1, 4, 5), dtype=torch.bool, device=device
    )

    out = module(query=query, key_value=None)
    assert out.shape == query.shape
    assert out.dtype == query.dtype
    assert out.device == query.device

    out = module(
        query=query,
        key_value=key_value,
        attn_mask=attn_mask,
    )
    assert out.shape == query.shape
    assert out.dtype == query.dtype
    assert out.device == query.device

    query = torch.randn(2, 4, channels, device=device)
    out = module(query=query, key_value=query)
    assert out.shape == query.shape
    assert out.dtype == query.dtype
    assert out.device == query.device


@pytest.mark.parametrize("qassmax", [False, True])
def test_attention_kv_cache(qassmax: bool) -> None:
    channels = 8
    num_heads = 2
    module = Attention(
        channels=channels,
        num_query_heads=num_heads,
        query_scaling=QASSMax(channels // num_heads, num_heads)
        if qassmax
        else None,
    )

    with torch.no_grad():
        module.out_lin.weight.copy_(torch.eye(channels))
        module.out_lin.bias.zero_()

    query = torch.randn(2, 3, channels)
    key_value = torch.randn(2, 5, channels)
    attn_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, False, False, False],
            [True, True, True, True, True],
        ],
        dtype=torch.bool,
    ).expand(2, 1, -1, -1)

    direct_out = module(
        query=query,
        key_value=key_value,
        attn_mask=attn_mask,
    )
    cache_out, kv = module(
        query=query,
        key_value=key_value,
        attn_mask=attn_mask,
        return_key_value=True,
    )
    cached_out = module(
        query=query,
        key_value=kv,
        attn_mask=attn_mask,
    )
    replay_out, replay_kv = module(
        query=query,
        key_value=kv,
        attn_mask=attn_mask,
        return_key_value=True,
    )

    self_out, self_kv = module(query=query, return_key_value=True)
    self_cached_out = module(query=query, key_value=self_kv)

    assert kv.key.size() == (2, 5, num_heads, channels // num_heads)
    assert kv.value.size() == (2, 5, num_heads, channels // num_heads)
    torch.testing.assert_close(cache_out, direct_out)
    torch.testing.assert_close(cached_out, direct_out)
    torch.testing.assert_close(replay_out, direct_out)
    assert replay_kv is kv
    torch.testing.assert_close(self_cached_out, self_out)


class FP8QueryBackend(TorchAttentionBackend):
    r"""Rounds queries to FP8 (E4M3) using supplied scales when available."""

    kv_cache_format = Float8PerHead()
    use_query_scale = True
    query: Tensor

    def forward(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        query_scale: Tensor | None,
        **kwargs: Any,
    ) -> Tensor | tuple[Tensor, Tensor]:
        self.query = query
        fp8_query = Float8Tensor.quantize(
            tensor=query,
            dim=(-3, -1),
            scale=query_scale,
        )
        return super().forward(
            query=fp8_query.dequantize(query.dtype),
            key=key,
            value=value,
            query_scale=query_scale,
            **kwargs,
        )


@pytest.mark.parametrize("num_key_value_heads", [None, 1])
def test_attention_fp8_kv_cache_query_scale(
    num_key_value_heads: int | None,
) -> None:
    module = Attention(
        channels=8,
        num_query_heads=2,
        num_key_value_heads=num_key_value_heads,
        query_scaling=QASSMax(4, 2),
    )
    backend = FP8QueryBackend()
    module.sdpa.backend = backend

    with torch.no_grad():
        _, kv = module(
            query=torch.randn(2, 5, 8),
            return_key_value=True,
        )

    torch.testing.assert_close(
        actual=kv.query_scale,
        expected=backend.query.abs().amax(dim=(-3, -1), keepdim=True) / 448,
    )


def test_attention_fp8_kv_cache_batch_invariance() -> None:
    module = Attention(
        channels=8,
        num_query_heads=2,
        query_scaling=QASSMax(4, 2),
    )
    module.sdpa.backend = FP8QueryBackend()
    query = torch.randn(2, 4, 8)
    # The same first rows next to another row of larger magnitude:
    other_query = torch.cat([query[:, :3], 100 * query[:, 3:]], dim=1)

    with torch.no_grad():
        module.out_lin.weight.copy_(torch.eye(8))
        _, kv = module(
            query=torch.randn(2, 5, 8),
            return_key_value=True,
        )
        out = module(query=query, key_value=kv)
        other_out = module(query=other_query, key_value=kv)

    torch.testing.assert_close(actual=other_out[:, :3], expected=out[:, :3])


def test_attention_fp8_kv_cache_torch_backend() -> None:
    module = Attention(
        channels=8,
        num_query_heads=2,
        query_scaling=QASSMax(4, 2),
    )
    query = torch.randn(2, 3, 8)

    module.sdpa.backend.kv_cache_format = Float8PerHead()

    with torch.no_grad():
        module.out_lin.weight.copy_(torch.eye(8))
        _, kv = module(
            query=torch.randn(2, 5, 8),
            return_key_value=True,
        )
        out = module(query=query, key_value=kv)
        key = cast(QuantizedTensor, kv.key).dequantize(torch.float32)
        value = cast(QuantizedTensor, kv.value).dequantize(torch.float32)
        expected = module(
            query=query,
            key_value=KVCacheEntry(key=key, value=value),
        )

    assert kv.query_scale is None
    torch.testing.assert_close(actual=out, expected=expected)


def test_attention_fp8_kv_cache_broadcast() -> None:
    module = Attention(channels=8, num_query_heads=2)

    module.sdpa.backend.kv_cache_format = Float8PerHead()

    with torch.no_grad():
        _, kv = module(
            query=torch.randn(3, 4, 8),
            key_value=torch.randn(1, 5, 8),
            return_key_value=True,
        )
        out = module(query=torch.randn(2, 4, 8), key_value=kv)

    assert out.size() == (2, 4, 8)


@withCUDA
def test_sdpa_fp8_kv_cache_key_mean(device: torch.device) -> None:
    # Keys with a large mean and deviations from it that FP8 stores exactly:
    deviation = torch.randint(2, (2, 3, 2, 8), device=device) * 2.0 - 1
    key = 4 + torch.cat([deviation, -deviation], dim=1)  # [B, KV, H, C]
    value = torch.randn_like(key)
    query = torch.randn(2, 5, 2, 8, device=device)
    attn_mask = torch.rand(2, 2, 5, 6, device=device) < 0.5
    attn_mask[..., 0] = True
    entry = Float8PerHead().quantize(KVCacheEntry(key=key, value=value))
    sdpa = SDPA(num_query_heads=2)

    # Softmax attention ignores the mean that cached keys lack:
    for mask in (None, attn_mask):
        torch.testing.assert_close(
            actual=sdpa(query, entry.key, value, attn_mask=mask),
            expected=sdpa(query, key, value, attn_mask=mask),
        )


def test_empty_query_chunking_preserves_unbroadcast_shape() -> None:
    channels = 8
    module = TransformerBlock(
        channels,
        num_query_heads=2,
        mlp=torch.nn.Identity(),
    ).eval()

    query = torch.randn(1, 0, channels)
    key_value = torch.randn(3, 5, channels)

    expected = module(query=query, key_value=key_value)
    with torch.no_grad():
        actual = module(
            query=query,
            key_value=key_value,
            batch_size_limit=1,
        )

    assert actual.size() == expected.size() == query.size()
    torch.testing.assert_close(actual, expected)


def test_attention_errors() -> None:
    channels = 6
    num_heads = 3
    module = Attention(channels=channels, num_query_heads=num_heads)
    query = torch.randn(2, 4, channels)

    with pytest.raises(ValueError, match="Cannot pass both"):
        module(
            query=query,
            seqused_key_value=torch.tensor([4, 4], dtype=torch.int32),
            attn_mask=torch.randint(0, 2, (2, 1, 4, 5), dtype=torch.bool),
        )

    with pytest.raises(
        ValueError,
        match=r"`seqused_key_value` must have dtype torch\.int32",
    ):
        module(
            query=query,
            seqused_key_value=torch.tensor([4, 4], dtype=torch.int64),
        )

    with pytest.raises(ValueError, match="must be divisible"):
        Attention(channels=5, num_query_heads=2)


def test_attention_batch_size_limit_propagation() -> None:
    channels = 8
    num_heads = 2
    query = torch.randn(5, 3, channels)
    module = TransformerBlock(
        channels=channels,
        num_query_heads=num_heads,
        mlp=torch.nn.Identity(),
        query_norm=torch.nn.LayerNorm(channels),
    ).eval()

    with torch.no_grad():
        module.attn.out_lin.weight.copy_(torch.eye(channels))
        module.attn.out_lin.bias.zero_()
    expected = module(query=query)

    outer_module = module.query_norm
    assert outer_module is not None
    outer_batch_sizes: list[int] = []
    handle = outer_module.register_forward_pre_hook(
        lambda _module, args, batch_sizes=outer_batch_sizes: (
            batch_sizes.append(args[0].size(0))
        )
    )
    with (
        patch.object(
            F,
            "scaled_dot_product_attention",
            wraps=F.scaled_dot_product_attention,
        ) as sdpa,
        torch.no_grad(),
    ):
        out = module(query=query, batch_size_limit=2)
    handle.remove()

    sdpa_batch_sizes = [
        call.kwargs["query"].size(0) for call in sdpa.call_args_list
    ]
    assert outer_batch_sizes == [2, 2, 1]
    assert sdpa_batch_sizes == [2, 2, 1]
    torch.testing.assert_close(out, expected)


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize(
    ("requires_grad", "compiling"),
    [
        pytest.param(True, False, id="requires-grad"),
        pytest.param(False, True, id="compiling"),
    ],
)
def test_transformer_block_batch_size_limit(
    requires_grad: bool,
    compiling: bool,
) -> None:
    module = TransformerBlock(
        channels=8,
        num_query_heads=2,
        mlp=torch.nn.Identity(),
        query_norm=torch.nn.LayerNorm(8),
    )
    query = torch.randn(5, 3, 8)
    batch_sizes: list[int] = []
    assert module.query_norm is not None
    handle = module.query_norm.register_forward_pre_hook(
        lambda _module, args: batch_sizes.append(args[0].size(0))
    )

    if compiling:
        module = torch.compile(module, backend="eager", fullgraph=True)
    with torch.set_grad_enabled(requires_grad):
        module(query=query, batch_size_limit=2)
    handle.remove()

    assert batch_sizes == ([5] if requires_grad else [2, 2, 1])


@withCUDA
@pytest.mark.parametrize("batch_size_limit", [None, "auto"])
def test_transformer_block_batch_above_kernel_limit(
    device: torch.device,
    batch_size_limit: Literal["auto"] | None,
) -> None:
    module = TransformerBlock(
        channels=16,
        num_query_heads=2,
        mlp=torch.nn.Identity(),
        query_norm=torch.nn.LayerNorm(16, device=device),
        device=device,
    ).eval()
    torch.nn.init.normal_(module.attn.out_lin.weight)
    query = torch.randn(65_536, 2, 16, device=device)
    batch_sizes: list[int] = []
    assert module.query_norm is not None
    handle = module.query_norm.register_forward_pre_hook(
        lambda _module, args: batch_sizes.append(args[0].size(0))
    )

    with torch.no_grad():
        out = module(query=query, batch_size_limit=batch_size_limit)
    handle.remove()

    assert batch_sizes == (
        [65_535, 1]
        if batch_size_limit == "auto" and device.type != "cuda"
        else [65_536]
    )
    with torch.no_grad():
        expected = module(query=query, batch_size_limit=65_535)
    torch.testing.assert_close(out, expected)


def test_return_key_value_positional_compatibility() -> None:
    channels = 8
    query = torch.randn(2, 3, channels)
    modules = (
        Attention(channels=channels, num_query_heads=2),
        TransformerBlock(
            channels=channels,
            num_query_heads=2,
            mlp=torch.nn.Identity(),
        ),
    )

    for module in modules:
        forward = cast(Callable[..., object], module.forward)
        result = forward(query, None, None, None, return_key_value=True)
        assert isinstance(result, tuple)
        assert len(result) == 2


@withCUDA
@pytest.mark.parametrize("qassmax", [False, True])
def test_transformer_block(device: torch.device, qassmax: bool) -> None:
    batch_size = 2
    query_len = 3
    key_value_len = 5
    channels = 8
    num_heads = 2
    module = TransformerBlock(
        channels=channels,
        num_query_heads=num_heads,
        mlp=torch.nn.Sequential(
            torch.nn.Linear(channels, 16, device=device),
            torch.nn.ReLU(),
            torch.nn.Linear(16, channels, device=device),
        ),
        query_norm=torch.nn.LayerNorm(channels, device=device),
        key_value_norm=torch.nn.LayerNorm(channels, device=device),
        query_scaling=QASSMax(channels // num_heads, num_heads, device=device)
        if qassmax
        else None,
        device=device,
    )
    query = torch.randn(batch_size, query_len, channels, device=device)
    key_value = torch.randn(batch_size, key_value_len, channels, device=device)
    seqused_key_value = torch.tensor([3, 1], dtype=torch.int32, device=device)
    key_index = torch.arange(key_value_len, device=device).view(
        1, 1, key_value_len
    )
    attn_mask = key_index < seqused_key_value.view(batch_size, 1, 1, 1)
    attn_mask = attn_mask.expand(batch_size, 1, query_len, key_value_len)

    out = module(query=query)
    assert out.size() == query.size()
    assert out.dtype == query.dtype
    assert out.device == query.device

    out = module(
        query=query,
        key_value=key_value,
        seqused_key_value=seqused_key_value,
    )
    assert out.size() == query.size()
    assert out.dtype == query.dtype
    assert out.device == query.device

    with torch.no_grad():
        module.attn.out_lin.weight.copy_(torch.eye(channels))
        module.attn.out_lin.bias.zero_()

    out1 = module(
        query=query,
        key_value=key_value,
        seqused_key_value=seqused_key_value,
    )
    out2 = module(
        query=query,
        key_value=key_value,
        attn_mask=attn_mask,
    )
    with torch.no_grad():
        chunked_out = module(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            batch_size_limit=1,
        )
        buffer = torch.empty_like(out1)
        buffered_out = module(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            out=buffer,
        )
        chunked_buffer = torch.empty_like(out1)
        chunked_buffered_out = module(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            batch_size_limit=1,
            out=chunked_buffer,
        )
    # Both paths reduce to the same boolean mask and SDPA kernel, but with
    # `qassmax` the key lengths enter :class:`QASSMax` as differently-shaped
    # tensors (`[..., 1]` from `seqused_key_value` vs `[..., Q]` from the
    # mask), so its MLP GEMMs may round differently in float32.
    if qassmax:
        torch.testing.assert_close(out1, out2, atol=5e-4, rtol=5e-3)
    else:
        torch.testing.assert_close(out1, out2)
    torch.testing.assert_close(chunked_out, out1)
    assert buffered_out is buffer
    torch.testing.assert_close(buffered_out, out1)
    assert chunked_buffered_out is chunked_buffer
    torch.testing.assert_close(chunked_buffered_out, out1)

    # Test no padding leakage
    new_key_value = key_value.clone()
    new_key_value[0, 3:] = torch.randn_like(new_key_value[0, 3:]) * 1000
    new_key_value[1, 1:] = torch.randn_like(new_key_value[1, 1:]) * -1000
    out3 = module(
        query=query,
        key_value=new_key_value,
        seqused_key_value=seqused_key_value,
    )
    torch.testing.assert_close(out1, out3)


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64]
)
def test_transformer_block_chunked_noncontiguous_out(
    dtype: torch.dtype,
) -> None:
    channels = 8
    module = TransformerBlock(
        channels=channels,
        num_query_heads=2,
        mlp=torch.nn.Identity(),
    ).eval()

    base = torch.randn(2, 3, 4, channels)
    query = base.transpose(-2, -3)
    # Under autocast, outputs can differ in dtype from a preallocated buffer.
    buffer = torch.empty_like(base, dtype=dtype).transpose(-2, -3)

    assert not query.is_contiguous()
    assert not buffer.is_contiguous()

    expected = module(query=query)
    with torch.no_grad():
        actual = module(
            query=query,
            batch_size_limit=1,
            out=buffer,
        )

    assert actual is buffer
    torch.testing.assert_close(actual, expected.to(dtype))


def test_transformer_block_kv_cache() -> None:
    batch_size = 2
    query_len = 3
    key_value_len = 5
    channels = 8
    num_heads = 2
    module = TransformerBlock(
        channels=channels,
        num_query_heads=num_heads,
        mlp=torch.nn.Identity(),
    )
    with torch.no_grad():
        module.attn.out_lin.weight.copy_(torch.eye(channels))
        module.attn.out_lin.bias.zero_()

    query = torch.randn(batch_size, query_len, channels)
    key_value = torch.randn(batch_size, key_value_len, channels)
    seqused_key_value = torch.tensor([3, 1], dtype=torch.int32)

    direct_out = module(
        query=query,
        key_value=key_value,
        seqused_key_value=seqused_key_value,
    )
    cache_out, kv = module(
        query=query,
        key_value=key_value,
        seqused_key_value=seqused_key_value,
        return_key_value=True,
    )
    cached_out = module(
        query=query,
        key_value=kv,
        seqused_key_value=seqused_key_value,
    )

    torch.testing.assert_close(cache_out, direct_out)
    torch.testing.assert_close(cached_out, direct_out)

    module.attn.sdpa.backend.kv_cache_format = Float8PerHead()
    with torch.no_grad():  # Use no grad context to enable chunking
        fp8_out, fp8_kv = module(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            return_key_value=True,
            batch_size_limit=1,
        )
        fp8_cached_out = module(
            query=query,
            key_value=fp8_kv,
            seqused_key_value=seqused_key_value,
            batch_size_limit=1,
        )
    assert isinstance(fp8_kv.key, QuantizedTensor)
    torch.testing.assert_close(fp8_out, direct_out, atol=0.25, rtol=0)
    torch.testing.assert_close(fp8_cached_out, fp8_out)


@pytest.mark.parametrize(
    "kv_cache_format", [Float8PerHead(), Int8KeyFloat8Value()]
)
def test_transformer_block_chunked_quantized_cache(
    kv_cache_format: KVCacheFormat,
) -> None:
    module = TransformerBlock(channels=128, num_query_heads=2, mlp=None)
    module.attn.sdpa.backend.kv_cache_format = kv_cache_format
    query = torch.randn(3, 7, 128)
    key_value = torch.randn(3, 513, 128)

    with torch.no_grad():
        entries, outs = [], []
        for batch_size_limit in (None, 1):  # Chunked when 1
            _, kv = module(
                query=query,
                key_value=key_value,
                return_key_value=True,
                batch_size_limit=batch_size_limit,
            )
            entries.append(kv)
            outs.append(module(query=query, key_value=kv))

    # Chunked recording keeps the memory layout of values, padding included:
    whole, chunked = (cast(QuantizedTensor, kv.value).qdata for kv in entries)
    assert chunked.stride() == whole.stride()
    assert torch.equal(
        torch.empty(0, dtype=torch.uint8).set_(chunked.untyped_storage()),
        torch.empty(0, dtype=torch.uint8).set_(whole.untyped_storage()),
    )
    torch.testing.assert_close(actual=outs[1], expected=outs[0])


@onlyCUDA
def test_transformer_block_chunked_sage_cache() -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip("SageAttentionBackend does not support this GPU")
    module = TransformerBlock(
        channels=128,
        num_query_heads=2,
        mlp=None,
        device="cuda",
    )
    with torch.no_grad():
        # Project keys and values exactly, whatever the batch size:
        module.attn.qkv_lin.weight.copy_(
            torch.eye(128, device="cuda").repeat(3, 1)
        )
        module.attn.qkv_lin.bias.zero_()

    module.attn.sdpa.backend.kv_cache_format = Int8KeyFloat8Value()
    query = torch.randn(3, 7, 128, device="cuda")
    # Multiples of 1/8 sum exactly in any order, so both recordings quantize
    # the same keys and values:
    key_value = torch.randint(-8, 9, (3, 513, 128), device="cuda") / 8
    backend = SageAttentionBackend()
    options = {
        "attn_mask": None,
        "seqused_key_value": None,
        "is_causal": False,
        "dropout_p": 0.0,
        "scale": None,
        "return_lse": False,
    }

    outs = []
    with torch.no_grad():  # Use no grad context to enable chunking
        for batch_size_limit in (None, 1):  # Chunked when 1
            _, kv = module(
                query=query,
                key_value=key_value,
                return_key_value=True,
                batch_size_limit=batch_size_limit,
            )
            value = cast(QuantizedTensor, kv.value)
            # Each channel's row of values stays padded to 16-byte loads:
            assert value.qdata.stride(-1) % 16 == 0
            assert backend.supports(
                query.view(3, 7, 2, 64), kv.key, kv.value, **options
            )
            outs.append(
                backend.forward(
                    query.view(3, 7, 2, 64),
                    kv.key,
                    kv.value,
                    query_scale=None,
                    **options,
                )
            )

    torch.testing.assert_close(
        actual=outs[1],
        expected=outs[0],
        atol=0,
        rtol=0,
    )


@onlyCUDA
@pytest.mark.parametrize(
    "backend", [FP8QueryScaleAttentionBackend(), SageAttentionBackend()]
)
def test_attention_quantized_backend(backend: AttentionBackend) -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip(f"{type(backend).__name__} does not support this GPU")
    module = Attention(channels=128, num_query_heads=2, device="cuda")
    with torch.no_grad():
        module.out_lin.weight.copy_(torch.eye(128))

    query = torch.randn(2, 33, 128, device="cuda")
    key_value = torch.randn(2, 600, 128, device="cuda")
    # The same first rows next to rows of larger magnitude:
    other_query = torch.cat([query[:, :16], 100 * query[:, 16:]], dim=1)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected = module(query=query, key_value=key_value)
        module.sdpa.backend = backend
        out, cache = module(
            query=query,
            key_value=key_value,
            return_key_value=True,
        )
        cached_out = module(query=query, key_value=cache)
        other_out = module(query=other_query, key_value=cache)
        module.sdpa.backend = TorchAttentionBackend()
        dequantized_out = module(query=query, key_value=cache)

    torch.testing.assert_close(cached_out, out)
    torch.testing.assert_close(actual=other_out[:, :16], expected=out[:, :16])
    assert not torch.equal(out, dequantized_out)
    error = (out.float() - expected.float()).square().mean().sqrt()
    assert error / expected.float().square().mean().sqrt() < 0.08


@withCUDA
@pytest.mark.parametrize("batch_shape", [(2, 3), (2, 3, 2)])
@pytest.mark.parametrize("batch_size_limit", [1, 2, 4])
@pytest.mark.parametrize(
    "out_dtype", [torch.float16, torch.float32, torch.float64]
)
def test_transformer_block_partial_output(
    device: torch.device,
    batch_shape: tuple[int, ...],
    batch_size_limit: int,
    out_dtype: torch.dtype,
) -> None:
    module = TransformerBlock(
        channels=8,
        num_query_heads=2,
        mlp=torch.nn.Sequential(
            torch.nn.Linear(8, 12, device=device),
            torch.nn.ReLU(),
            torch.nn.Linear(12, 8, device=device),
        ),
        device=device,
    ).eval()
    torch.nn.init.eye_(module.attn.out_lin.weight)
    x = torch.randn(*batch_shape, 7, 8, device=device)
    original = x.clone()
    storage = torch.full_like(x, -99, dtype=out_dtype)
    out = storage[..., :3, :]

    with torch.no_grad():
        expected = module(query=x[..., :3, :], key_value=x)
        actual = module(
            query=x[..., :3, :],
            key_value=x,
            batch_size_limit=batch_size_limit,
            out=out,
        )
        assert actual is out
        torch.testing.assert_close(actual, expected, check_dtype=False)
        assert torch.equal(x, original)
        assert (storage[..., 3:, :] == -99).all()

        # The output may alias the query and a prefix of the context.
        alias = x[..., :3, :]
        actual = module(
            query=alias,
            key_value=x,
            batch_size_limit=batch_size_limit,
            out=alias,
        )
        assert actual is alias
        torch.testing.assert_close(actual, expected)
        assert torch.equal(x[..., 3:, :], original[..., 3:, :])


@withCUDA
def test_transformer_block_output_spare_batches(device: torch.device) -> None:
    module = TransformerBlock(
        channels=8,
        num_query_heads=2,
        mlp=torch.nn.Identity(),
        device=device,
    ).eval()
    torch.nn.init.eye_(module.attn.out_lin.weight)
    query = torch.randn(2, 3, 4, 8, device=device)
    storage = torch.full((3, 3, 6, 8), -99.0, device=device)
    out = storage[..., :4, :]

    with torch.no_grad():
        expected = module(query=query)
        actual = module(query=query, batch_size_limit=2, out=out)

    assert actual is out
    torch.testing.assert_close(actual[:2], expected)
    assert (storage[2] == -99).all()
    assert (storage[..., 4:, :] == -99).all()


@withCUDA
@pytest.mark.parametrize("batch_size_limit", [1, 3, 5])
def test_transformer_block_column_output(
    device: torch.device,
    batch_size_limit: int,
) -> None:
    module = TransformerBlock(
        channels=8,
        num_query_heads=2,
        mlp=torch.nn.Identity(),
        device=device,
    ).eval()
    torch.nn.init.eye_(module.attn.out_lin.weight)
    storage = torch.randn(2, 7, 6, 8, device=device)
    original = storage.clone()
    columns = storage[..., 2:, :].transpose(1, 2)
    query = columns[..., :3, :]
    with torch.no_grad():
        expected = module(query=query, key_value=columns)
        actual = module(
            query=query,
            key_value=columns,
            batch_size_limit=batch_size_limit,
            out=query,
        )
    assert actual is query
    torch.testing.assert_close(actual, expected)
    assert torch.equal(storage[..., :2, :], original[..., :2, :])
    assert torch.equal(storage[:, 3:], original[:, 3:])


@withCUDA
def test_transformer_block_tensor_subclass(device: torch.device) -> None:
    class NoStrideTensor(torch.Tensor):
        def stride(self, dim: int | None = None) -> Never:
            raise NotImplementedError("Strides are unavailable")

    module = TransformerBlock(
        channels=8,
        num_query_heads=2,
        mlp=torch.nn.Identity(),
        device=device,
    ).eval()
    query = torch.randn(2, 3, 4, 8, device=device)
    with torch.no_grad():
        expected = module(query, batch_size_limit=2)
        actual = module(query.as_subclass(NoStrideTensor), batch_size_limit=2)
    torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected)


@withCUDA
def test_transformer_block_empty_context_layout(device: torch.device) -> None:
    strides: list[tuple[int, ...]] = []

    class RecordStride(torch.nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            strides.append(x.stride())
            return x

    module = TransformerBlock(
        channels=1,
        num_query_heads=1,
        mlp=None,
        key_value_norm=RecordStride(),
        device=device,
    ).eval()
    query = torch.randn(2, 8, 4, 1, device=device)
    context = torch.empty(2, 1, 0, 8, device=device).permute(0, 3, 2, 1)
    expected = context[
        torch.tensor([0, 0], device=device),
        torch.tensor([0, 1], device=device),
    ].stride()
    with torch.no_grad():
        out = module(query, key_value=context, batch_size_limit=2)
    assert out.shape == query.shape
    assert torch.isfinite(out).all()
    assert strides == [expected] * 8


@withCUDA
@pytest.mark.parametrize("layout", ["row", "column"])
@pytest.mark.parametrize(
    "view", ["conjugate", "negative", "negative_conjugate"]
)
@pytest.mark.parametrize("batch_size_limit", [1, 4])
def test_transformer_block_lazy_output_view(
    device: torch.device,
    layout: str,
    view: str,
    batch_size_limit: int,
) -> None:
    class IdentityBlock(TransformerBlock):
        def _forward(self, query: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            return query

    module = IdentityBlock(
        channels=8,
        num_query_heads=2,
        mlp=None,
        device=device,
    ).eval()
    query = torch.tensor(
        [
            0.0,
            -0.0,
            float("nan"),
            -float("nan"),
            float("inf"),
            -float("inf"),
            1.0,
            -1.0,
        ],
        dtype=torch.float16,
        device=device,
    ).repeat(2, 3, 4, 1)
    shape = (2, 3, 6, 8) if layout == "row" else (2, 6, 3, 8)
    storage = torch.full(shape, 7.0, dtype=torch.complex64, device=device)
    expected_storage = storage.clone()

    def output_view(base: Tensor) -> Tensor:
        out = (
            base[..., :4, :]
            if layout == "row"
            else base[:, :4].transpose(1, 2)
        )
        if "conjugate" in view:
            out = out.conj()
        if "negative" in view:
            out = torch._neg_view(out)
        return out

    out, expected = output_view(storage), output_view(expected_storage)
    index = torch.arange(6, device=device)
    expected[index // 3, index % 3] = query.reshape(6, 4, 8).to(expected.dtype)
    with torch.no_grad():
        actual = module(query, batch_size_limit=batch_size_limit, out=out)
    assert actual is out
    # Compare backing bytes, including signed zeros and NaN payloads.
    assert torch.equal(
        storage.view(torch.uint8), expected_storage.view(torch.uint8)
    )


@withCUDA
@pytest.mark.parametrize("layout", ["row", "column"])
@pytest.mark.parametrize(
    "view", ["conjugate", "negative", "negative_conjugate"]
)
def test_chunk_lazy_input_view(
    device: torch.device,
    layout: str,
    view: str,
) -> None:
    values = torch.tensor(
        [
            0.0,
            -0.0,
            float("nan"),
            -float("nan"),
            float("inf"),
            -float("inf"),
            1e-40,
            -1e-40,
        ],
        dtype=torch.complex64,
        device=device,
    )
    if layout == "row":
        tensor = values.repeat(2, 3, 6, 1)[..., :4, :]
    else:
        tensor = values.repeat(2, 6, 3, 1)[:, :4].transpose(1, 2)
    if "conjugate" in view:
        tensor = tensor.conj()
    if "negative" in view:
        tensor = torch._neg_view(tensor)
    index = torch.tensor([0], device=device)
    expected = tensor[index, index]
    with torch.no_grad():
        actual = _chunk(tensor, torch.Size([2, 3]), 2, 0, 1)
    assert actual.stride() == expected.stride()
    assert actual.is_conj() == expected.is_conj()
    assert actual.is_neg() == expected.is_neg()
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@withCUDA
@pytest.mark.parametrize("layout", ["row", "column"])
def test_transformer_block_compiled_chunked_output(
    device: torch.device,
    layout: str,
) -> None:
    module = TransformerBlock(
        channels=8,
        num_query_heads=2,
        mlp=None,
        device=device,
    ).eval()
    torch.nn.init.eye_(module.attn.out_lin.weight)
    query = torch.randn(2, 3, 4, 8, device=device)
    shape = (2, 3, 6, 8) if layout == "row" else (2, 6, 3, 8)
    storage = torch.full(shape, 7.0, device=device)
    expected_storage = storage.clone()

    def output_view(base: Tensor) -> Tensor:
        return (
            base[..., :4, :]
            if layout == "row"
            else base[:, :4].transpose(1, 2)
        )

    compiled = torch.compile(
        module, backend="eager", fullgraph=True, dynamic=True
    )
    with torch.no_grad():
        module(query, batch_size_limit=2, out=output_view(expected_storage))
        compiled(query, batch_size_limit=2, out=output_view(storage))
    torch.testing.assert_close(storage, expected_storage)


@withCUDA
@pytest.mark.parametrize("layout", ["row", "column"])
def test_transformer_block_output_from_tensor_subclass(
    device: torch.device,
    layout: str,
) -> None:
    class NoCopyTensor(Tensor):
        @classmethod
        def __torch_function__(
            cls,
            func: Callable[..., Any],
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            if func is Tensor.copy_:
                raise NotImplementedError("copy_ is unavailable")
            return super().__torch_function__(func, types, args, kwargs or {})

    class IdentityBlock(TransformerBlock):
        def _forward(self, query: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            return query

    module = IdentityBlock(
        channels=8,
        num_query_heads=2,
        mlp=None,
        device=device,
    ).eval()
    query = torch.randn(2, 3, 4, 8, device=device).as_subclass(NoCopyTensor)
    shape = (2, 3, 6, 8) if layout == "row" else (2, 6, 3, 8)
    storage = torch.zeros(shape, device=device)
    out = (
        storage[..., :4, :]
        if layout == "row"
        else storage[:, :4].transpose(1, 2)
    )
    with torch.no_grad():
        actual = module(query, batch_size_limit=1, out=out)
    assert actual is out
    assert torch.equal(out, query.as_subclass(Tensor))


@withCUDA
@pytest.mark.parametrize("layout", ["row", "column"])
@pytest.mark.parametrize("kind", ["conjugate", "negative", "both"])
def test_transformer_block_lazy_result(
    device: torch.device,
    layout: str,
    kind: str,
) -> None:
    class LazyBlock(TransformerBlock):
        def _forward(self, query: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            if kind in {"conjugate", "both"}:
                query = query.conj()
            if kind in {"negative", "both"}:
                query = torch._neg_view(query)
            return query

    module = LazyBlock(
        channels=8, num_query_heads=2, mlp=None, device=device
    ).eval()
    query = torch.tensor(
        [
            0.0,
            -0.0,
            float("nan"),
            -float("nan"),
            float("inf"),
            -float("inf"),
            1e-40,
            -1e-40,
        ],
        device=device,
        dtype=torch.float32 if kind == "negative" else torch.complex64,
    ).repeat(2, 3, 4, 1)
    shape = (2, 3, 6, 8) if layout == "row" else (2, 6, 3, 8)
    output_dtype = torch.complex64 if kind == "negative" else torch.complex128
    storage = torch.full(shape, 7.0, dtype=output_dtype, device=device)
    out = (
        storage[..., :4, :]
        if layout == "row"
        else storage[:, :4].transpose(1, 2)
    )
    expected = storage.clone()
    expected_out = (
        expected[..., :4, :]
        if layout == "row"
        else expected[:, :4].transpose(1, 2)
    )
    with torch.no_grad():
        for i in range(2):
            for j in range(3):
                # Preserve the original conversion before indexed assignment.
                value = module._forward(query[i : i + 1, j]).to(out.dtype)
                expected_out[i : i + 1, j] = value
        assert module(query, batch_size_limit=1, out=out) is out
    assert torch.equal(storage.view(torch.uint8), expected.view(torch.uint8))
