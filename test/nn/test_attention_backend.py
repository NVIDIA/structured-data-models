# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from sdm.cache import Float8PerHead, QuantizedTensor
from sdm.nn import SDPA
from sdm.nn.attention_backend import (
    FlashAttention4Backend,
    FP8AttentionBackend,
    TorchAttentionBackend,
)
from sdm.testing import onlyCUDA


@pytest.mark.parametrize("num_key_value_heads", [4, 2])
@pytest.mark.parametrize("mask", [None, "seqused_key_value", "attn_mask"])
def test_torch_attention_backend(num_key_value_heads: int, mask: str) -> None:
    query = torch.randn(3, 5, 4, 8)  # [B, Q, Hq, C]
    key = torch.randn(3, 7, num_key_value_heads, 8)  # [B, KV, Hkv, C]
    value = torch.randn_like(key)
    seqused_key_value = attn_mask = expected_mask = None
    if mask == "seqused_key_value":
        seqused_key_value = torch.tensor([7, 3, 1], dtype=torch.int32)
        key_index = torch.arange(7)
        expected_mask = key_index < seqused_key_value[:, None, None, None]
    elif mask == "attn_mask":
        attn_mask = expected_mask = torch.rand(3, 4, 5, 7) > 0.5
        attn_mask[..., 0] = True

    expected = F.scaled_dot_product_attention(
        query=query.transpose(1, 2),
        key=key.transpose(1, 2),
        value=value.transpose(1, 2),
        attn_mask=expected_mask,
        scale=0.5,
        enable_gqa=True,
    ).transpose(1, 2)

    backend = TorchAttentionBackend()
    options = {
        "attn_mask": attn_mask,
        "seqused_key_value": seqused_key_value,
        "is_causal": False,
        "dropout_p": 0.0,
        "scale": 0.5,
    }
    assert backend.supports(query, key, value, **options)
    out = backend.forward(query, key, value, **options)
    torch.testing.assert_close(out, expected)


class MyAttentionBackend(TorchAttentionBackend):
    def forward(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        **kwargs: object,
    ) -> Tensor:
        return torch.zeros_like(query, dtype=cast(Tensor, value).dtype)


def test_sdpa_backend() -> None:
    query = torch.randn(2, 3, 5, 4, 8)  # [..., Q, Hq, C]
    key = torch.randn(2, 3, 7, 4, 8)  # [..., KV, Hkv, C]
    value = torch.randn_like(key)
    sdpa = SDPA(num_query_heads=4, backend="torch")
    sdpa.backend = MyAttentionBackend()
    fa3 = SDPA(num_query_heads=4, backend="fa3")
    fa4 = SDPA(num_query_heads=4, backend="fa4")

    assert sdpa(query, key, value).eq(0).all()
    with pytest.raises(RuntimeError, match="FlashAttention3Backend does not"):
        fa3(query, key, value, is_causal=True)
    with pytest.raises(RuntimeError, match="FlashAttention4Backend does not"):
        fa4(query, key, value, is_causal=True)

    # Backends that can't read quantized keys or values get them dequantized:
    torch_sdpa = SDPA(num_query_heads=4)
    fp8 = Float8PerHead()
    quantized_key = fp8.quantize(key)
    quantized_value = fp8.quantize(value)
    dequantized_key = quantized_key.dequantize(query.dtype)
    dequantized_value = quantized_value.dequantize(query.dtype)
    assert sdpa(query, quantized_key, quantized_value).eq(0).all()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = sdpa(query, quantized_key, quantized_value)

    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(
        actual=torch_sdpa(query, quantized_key, quantized_value),
        expected=torch_sdpa(query, dequantized_key, dequantized_value),
    )
    torch.testing.assert_close(
        actual=torch_sdpa(query, key, quantized_value),
        expected=torch_sdpa(query, key, dequantized_value),
    )


def skip_unless_flash_attention_4() -> None:
    pytest.importorskip("flash_attn.cute")
    if torch.cuda.get_device_capability()[0] not in {9, 10, 11}:
        pytest.skip("Requires compute capability 9.x to 11.x")


@onlyCUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mask", [None, "seqused_key_value", "is_causal"])
def test_flash_attention_4_backend(
    dtype: torch.dtype, mask: str | None
) -> None:
    skip_unless_flash_attention_4()
    context = 129 if mask == "is_causal" else 513
    inputs = [
        torch.randn(3, 129, 8, 64, device="cuda", dtype=dtype),
        torch.randn(3, context, 2, 64, device="cuda", dtype=dtype),
        torch.randn(3, context, 2, 64, device="cuda", dtype=dtype),
    ]
    options = {
        "attn_mask": None,
        "seqused_key_value": torch.tensor(
            [513, 100, 1], dtype=torch.int32, device="cuda"
        )
        if mask == "seqused_key_value"
        else None,
        "is_causal": mask == "is_causal",
        "dropout_p": 0.0,
        "scale": 0.5,
    }
    backend = FlashAttention4Backend()
    assert backend.supports(*inputs, **options)

    query, key, value = (x.detach().requires_grad_() for x in inputs)
    out = backend.forward(query, key, value, **options)
    grad = torch.randn_like(out)
    out.backward(grad)
    # Compare with FP32 attention on the same inputs:
    expected_inputs = [x.detach().float().requires_grad_() for x in inputs]
    expected = TorchAttentionBackend().forward(*expected_inputs, **options)
    expected.backward(grad.float())

    assert out.dtype == dtype
    pairs = [(out, expected)] + [
        (cast(Tensor, x.grad), cast(Tensor, y.grad))
        for x, y in zip((query, key, value), expected_inputs, strict=True)
    ]
    for actual, target in pairs:  # Relative errors:
        assert (actual.float() - target).norm() < 1e-2 * target.norm()


@onlyCUDA
def test_flash_attention_4_backend_large_batch() -> None:
    skip_unless_flash_attention_4()
    query = torch.randn(65_537, 2, 2, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(65_537, 4, 1, 64, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    options = {
        "attn_mask": None,
        "seqused_key_value": torch.randint(
            1, 5, (65_537,), dtype=torch.int32, device="cuda"
        ),
        "is_causal": False,
        "dropout_p": 0.0,
        "scale": None,
    }

    with torch.inference_mode():
        out = FlashAttention4Backend().forward(query, key, value, **options)
        expected = TorchAttentionBackend().forward(
            query=query, key=key, value=value, **options
        )

    assert (out - expected).float().norm() < 1e-2 * expected.float().norm()


@onlyCUDA
@pytest.mark.parametrize("batch_shape", [(1,), (2, 3)])
def test_flash_attention_4_backend_broadcast_lengths(
    batch_shape: tuple[int, ...],
) -> None:
    skip_unless_flash_attention_4()
    query = torch.randn(
        *batch_shape, 16, 4, 64, device="cuda", dtype=torch.bfloat16
    )
    key = torch.randn(
        *batch_shape, 32, 2, 64, device="cuda", dtype=torch.bfloat16
    )
    value = torch.randn_like(key)
    # One length broadcast over all batch elements:
    lengths = torch.tensor(20, dtype=torch.int32, device="cuda")
    fa4 = SDPA(num_query_heads=4, num_key_value_heads=2, backend="fa4")
    torch_sdpa = SDPA(num_query_heads=4, num_key_value_heads=2)

    with torch.inference_mode():
        out = fa4(query, key, value, seqused_key_value=lengths)
        expected = torch_sdpa(query, key, value, seqused_key_value=lengths)

    assert (out - expected).float().norm() < 1e-2 * expected.float().norm()


@onlyCUDA
def test_flash_attention_4_backend_declines() -> None:
    skip_unless_flash_attention_4()
    query = torch.randn(2, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(2, 32, 2, 64, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    fp8 = Float8PerHead()

    def supports(
        query: Tensor = query,
        key: Tensor | QuantizedTensor = key,
        value: Tensor | QuantizedTensor = value,
        attn_mask: Tensor | None = None,
        seqused_key_value: Tensor | None = None,
        is_causal: bool = False,
        dropout_p: float = 0.0,
    ) -> bool:
        return FlashAttention4Backend().supports(
            query=query,
            key=key,
            value=value,
            attn_mask=attn_mask,
            seqused_key_value=seqused_key_value,
            is_causal=is_causal,
            dropout_p=dropout_p,
            scale=None,
        )

    assert supports()
    assert not supports(key=fp8.quantize(key), value=fp8.quantize(value))
    assert not supports(attn_mask=torch.ones(2, 4, 16, 32, dtype=torch.bool))
    assert not supports(dropout_p=0.1)
    if torch.cuda.get_device_capability()[0] == 9:
        # FA4 4.0.0b41 gets query gradients wrong on Hopper with 40 channels:
        assert supports(query[..., :40], key[..., :40], value[..., :40])
        assert not supports(
            query=query[..., :40].detach().requires_grad_(),
            key=key[..., :40],
            value=value[..., :40],
        )
    # FA4 aligns causal masks bottom-right, SDM upper-left:
    assert supports(key=key[:, :16], value=value[:, :16], is_causal=True)
    assert not supports(is_causal=True)
    assert not supports(
        key=key[:, :16],
        value=value[:, :16],
        seqused_key_value=torch.tensor(
            [16, 8], dtype=torch.int32, device="cuda"
        ),
        is_causal=True,
    )


@onlyCUDA
@pytest.mark.parametrize(
    ("channels", "context"),
    [(32, 513), (32, 32768), (64, 513), (128, 513), (128, 32768), (256, 513)],
)
def test_fp8_attention_backend(channels: int, context: int) -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip("FP8AttentionBackend does not support this GPU")
    query = torch.randn(
        2, 129, 8, channels, device="cuda", dtype=torch.float16
    )
    key = torch.randn(
        2, context, 2, channels, device="cuda", dtype=torch.float16
    )
    value = torch.randn_like(key)
    # Give each batch element and head its own magnitude, so that a mixed-up
    # scale changes the output:
    query *= torch.linspace(0.25, 1, 16, device="cuda").view(2, 1, 8, 1)
    key *= key.new_tensor([0.5, 1, 0.25, 0.75]).view(2, 1, 2, 1)
    value *= value.new_tensor([0.01, 1, 100, 0.1]).view(2, 1, 2, 1)
    fp8 = Float8PerHead()
    quantized_key, quantized_value = fp8.quantize(key), fp8.quantize(value)
    options = {
        "attn_mask": None,
        "seqused_key_value": None,
        "is_causal": False,
        "dropout_p": 0.0,
        "scale": None,
    }
    backend = FP8AttentionBackend()
    assert not backend.supports(query, key, value, **options)
    assert not backend.supports(query, quantized_key, value, **options)
    assert not backend.supports(
        query=query,
        key=QuantizedTensor.quantize(key, dim=(0, 1, 2, 3)),
        value=quantized_value,
        **options,
    )
    assert not backend.supports(
        query=query.detach().requires_grad_(),
        key=quantized_key,
        value=quantized_value,
        **options,
    )
    assert not backend.supports(
        query=query,
        key=fp8.quantize(key.detach().requires_grad_()),
        value=quantized_value,
        **options,
    )
    supports = torch.compile(backend.supports, fullgraph=True)
    assert not supports(
        query=query,
        key=quantized_key,
        value=quantized_value,
        **options,
    )
    assert backend.supports(
        query=query,
        key=quantized_key,
        value=quantized_value,
        **options,
    )

    with torch.inference_mode():
        out = backend.forward(
            query=query,
            key=quantized_key,
            value=quantized_value,
            **options,
        )
        expected = TorchAttentionBackend().forward(
            query=query,
            key=quantized_key.dequantize(query.dtype),
            value=quantized_value.dequantize(query.dtype),
            **options,
        )

    assert out.dtype == expected.dtype
    # Relative errors per batch element and head:
    error = (out.float() - expected.float()).square().mean(dim=(1, 3)).sqrt()
    norm = expected.float().square().mean(dim=(1, 3)).sqrt()
    assert error.div(norm).max() < 0.08
