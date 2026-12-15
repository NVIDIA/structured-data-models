# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

pytest.importorskip("triton")
from sdm._kernels.triton.attn_fwd__qk_i8__pv_e4m3__scale_block import (
    attn_fwd__qk_i8__pv_e4m3__scale_block,
)

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() < (8, 9),
        reason="FP8 attention requires an Ada or newer CUDA GPU",
    ),
]


def quantize(k: Tensor, v: Tensor) -> tuple[Tensor, ...]:
    # [B, H, KV, C] -> INT8 keys shifted by their mean with one scale per 64
    # keys, FP8 values of magnitude at most 2.25 with one scale per channel
    # as [B, H, C, KV], and both dequantized.
    k = k.float() - k.float().mean(dim=-2, keepdim=True)
    n = k.size(-2)
    ks = F.pad(k, (0, 0, 0, -n % 64)).unflatten(-2, (-1, 64))
    ks = ks.abs().amax(dim=(-2, -1)).div(127).clamp_min(1e-12)
    k8 = (k / ks.repeat_interleave(64, dim=-1)[..., :n, None]).round()
    k8 = k8.to(torch.int8)
    vs = v.float().abs().amax(dim=-2).div(2.25).clamp_min(1e-12)
    v8 = (v.float() / vs[..., None, :]).to(torch.float8_e4m3fn)
    return (
        k8,
        ks,
        v8.transpose(-1, -2).contiguous(),
        vs,
        k8.float() * ks.repeat_interleave(64, dim=-1)[..., :n, None],
        v8.float() * vs[..., None, :],
    )


def attention(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    # The kernel's output and fp32 attention on its dequantized inputs.
    k8, ks, v8, vs, k_float, v_float = quantize(k, v)
    actual = attn_fwd__qk_i8__pv_e4m3__scale_block(
        q=q, k=k8, v=v8, ks=ks, vs=vs, dtype=q.dtype
    )
    expected = F.scaled_dot_product_attention(
        q.float(), k_float, v_float, enable_gqa=True
    )
    return actual, expected


def relative_rms(actual: Tensor, expected: Tensor) -> float:
    error = (actual.float() - expected).square().mean().sqrt()
    return (error / expected.square().mean().sqrt()).item()


@pytest.mark.parametrize(
    ("batch", "kv_heads", "queries", "context"),
    [
        (2, 8, 129, 513),
        (1, 8, 1, 4097),
        (1, 8, 16, 4097),
        (1, 8, 129, 4097),
        (1, 2, 129, 513),
        (2, 8, 129, 40),
        (3, 2, 3, 2560),
    ],
)
@pytest.mark.parametrize("channels", [64, 256])
def test_attention(
    batch: int, kv_heads: int, queries: int, context: int, channels: int
) -> None:
    with torch.inference_mode():
        q = torch.randn(
            batch, 8, queries, channels, device="cuda", dtype=torch.float16
        )
        k = torch.randn(
            batch,
            kv_heads,
            context,
            channels,
            device="cuda",
            dtype=torch.float16,
        )
        v = torch.randn_like(k)
        actual, expected = attention(q=q, k=k, v=v)

    assert actual.dtype == q.dtype
    assert actual.isfinite().all()
    assert relative_rms(actual, expected) < 0.05


def test_long_context_accumulation() -> None:
    # Uniform attention over many values with a shared offset sums large
    # weighted values; each one must still count.
    with torch.inference_mode():
        q = torch.zeros(1, 1, 128, 64, device="cuda", dtype=torch.float16)
        k = torch.randn(1, 1, 32_768, 64, device="cuda", dtype=torch.float16)
        v = 1 + 0.1 * torch.randn_like(k)
        actual, expected = attention(q=q, k=k, v=v)

    torch.testing.assert_close(
        actual=actual.float(),
        expected=expected,
        atol=0.01,
        rtol=0.01,
    )


def test_few_rows_do_not_depend_on_their_call() -> None:
    # A call with few query rows splits the context over programs; each row
    # must get the same output whatever else is in such a call.
    with torch.inference_mode():
        q = torch.randn(1, 8, 20, 64, device="cuda", dtype=torch.float16)
        k = torch.randn(1, 2, 30_001, 64, device="cuda", dtype=torch.float16)
        k8, ks, v8, vs, _, _ = quantize(k=k, v=torch.randn_like(k))

        def attend(q: Tensor) -> Tensor:
            return attn_fwd__qk_i8__pv_e4m3__scale_block(
                q=q, k=k8, v=v8, ks=ks, vs=vs, dtype=q.dtype
            )

        out = attend(q)
        others = torch.randn_like(q[:, :, :16])
        for row in (0, 19):
            for rows in (
                q[:, :, row : row + 1],
                torch.cat([others, q[:, :, row : row + 1]], 2),
            ):
                torch.testing.assert_close(
                    actual=attend(rows.contiguous())[:, :, -1:],
                    expected=out[:, :, row : row + 1],
                    rtol=0,
                    atol=0,
                )


def test_group_larger_than_split_tile() -> None:
    with torch.inference_mode():
        q = torch.randn(1, 256, 16, 64, device="cuda", dtype=torch.float16)
        k = torch.randn(1, 1, 4097, 64, device="cuda", dtype=torch.float16)
        v = torch.randn_like(k)
        actual, expected = attention(q=q, k=k, v=v)

    assert actual.isfinite().all()
    assert relative_rms(actual, expected) < 0.05
