# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest
import torch
from torch import Tensor

from sdm.cache import Float8Tensor

pytest.importorskip("triton")
from sdm._kernels.triton.attn_fwd__qk_e4m3__pv_e4m3__scale_head import (
    attn_fwd__qk_e4m3__pv_e4m3__scale_head,
)

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() < (8, 9),
        reason="FP8 attention requires an Ada or newer CUDA GPU",
    ),
]


def quantize(x: Tensor) -> tuple[Tensor, Tensor]:
    # [B, H, S, D] -> FP8 [B, H, S, D] and FP32 per-head scales [B, H, 1, 1].
    x = x.transpose(1, 2)
    quantized = Float8Tensor.quantize(x, dim=(-3, -1))
    return (
        quantized.qdata.transpose(1, 2).contiguous(),
        quantized.scale.transpose(1, 2).contiguous(),
    )


def relative_rms(actual: Tensor, expected: Tensor) -> float:
    error = (actual.float() - expected.float()).square().mean().sqrt()
    return (error / expected.float().square().mean().sqrt()).item()


@pytest.mark.parametrize(
    ("batch", "queries", "context"), [(2, 129, 513), (1, 129, 8192)]
)
def test_fp8_partial_tiles(batch: int, queries: int, context: int) -> None:
    with torch.inference_mode():
        q = torch.randn(
            batch, 8, queries, 64, device="cuda", dtype=torch.float16
        )
        k = torch.randn(
            batch, 8, context, 64, device="cuda", dtype=torch.float16
        )
        v = torch.randn_like(k)
        q8, qs = quantize(q)
        k8, ks = quantize(k)
        v8, vs = quantize(v)
        actual = attn_fwd__qk_e4m3__pv_e4m3__scale_head(
            q8,
            k8,
            v8.transpose(-1, -2).contiguous(),
            qs,
            ks,
            vs,
            q.dtype,
            128,
        )
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        assert actual.isfinite().all()
        relative_rms = (
            actual.float() - expected.float()
        ).square().mean().sqrt() / expected.float().square().mean().sqrt()
        assert relative_rms < 0.08


@pytest.mark.parametrize("scale", [None, 1.0])
@pytest.mark.parametrize("context_tile", [64, 128])
def test_grouped_query_attention_and_model_scale(
    scale: float | None, context_tile: int
) -> None:
    with torch.inference_mode():
        q = (
            torch.randn(2, 8, 129, 64, device="cuda", dtype=torch.float16)
            * 0.3
        )
        k = (
            torch.randn(2, 2, 8192, 64, device="cuda", dtype=torch.float16)
            * 0.3
        )
        v = torch.randn_like(k)
        q8, qs = quantize(q)
        k8, ks = quantize(k)
        v8, vs = quantize(v)
        actual = attn_fwd__qk_e4m3__pv_e4m3__scale_head(
            q8,
            k8,
            v8.transpose(-1, -2).contiguous(),
            qs,
            ks,
            vs,
            q.dtype,
            128,
            scale,
            context_tile=context_tile,
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, enable_gqa=True, scale=scale
        )
        assert actual.isfinite().all()
        relative_rms = (
            actual.float() - expected.float()
        ).square().mean().sqrt() / expected.float().square().mean().sqrt()
        assert relative_rms < 0.08


def test_shared_cache_preserves_context_split() -> None:
    heads, key_heads, context = 32, 8, 8193
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if sms < heads:
        pytest.skip("A single query batch must be eligible to split context")
    batches = sms // heads + 1
    rng = torch.Generator(device="cuda").manual_seed(47020)

    with torch.inference_mode():
        q, qs = quantize(
            torch.randn(
                batches,
                heads,
                128,
                64,
                device="cuda",
                dtype=torch.bfloat16,
                generator=rng,
            )
        )
        key_value_shape = (1, key_heads, context, 64)
        k, ks = quantize(
            torch.randn(
                key_value_shape,
                device="cuda",
                dtype=torch.bfloat16,
                generator=rng,
            )
        )
        v, vs = quantize(
            torch.randn(
                key_value_shape,
                device="cuda",
                dtype=torch.bfloat16,
                generator=rng,
            )
        )
        v = v.transpose(-1, -2).contiguous()

        def attend(query: Tensor, scale: Tensor) -> Tensor:
            return attn_fwd__qk_e4m3__pv_e4m3__scale_head(
                query, k, v, scale, ks, vs, torch.bfloat16, 128
            )

        expected = torch.cat(
            [
                attend(query, scale)
                for query, scale in zip(q.split(1), qs.split(1), strict=True)
            ]
        )
        assert torch.equal(attend(q, qs), expected)


@pytest.mark.parametrize("accumulation_chunk", [0, 16])
@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("context_tile", [64, 128])
@pytest.mark.parametrize("context", [8193, 65536])
def test_periodic_attention_matches_cached_query_slice(
    context: int, context_tile: int, optimized: bool, accumulation_chunk: int
) -> None:
    with torch.inference_mode():
        q = torch.randn(1, 1, context, 64, device="cuda", dtype=torch.float16)
        k, v = torch.randn_like(q), torch.randn_like(q)
        q8, qs = quantize(q)
        k8, ks = quantize(k)
        v8, vs = quantize(v)
        v8 = v8.transpose(-1, -2).contiguous()
        opts: dict[str, Any] = {
            "accumulation_chunk": accumulation_chunk,
            "context_tile": context_tile,
            "scale_weights_in_exp": optimized,
            "fuse_score_scale": optimized,
        }
        full = attn_fwd__qk_e4m3__pv_e4m3__scale_head(
            q8, k8, v8, qs, ks, vs, q.dtype, 128, **opts
        )
        cached = attn_fwd__qk_e4m3__pv_e4m3__scale_head(
            q8[:, :, -129:].contiguous(),
            k8,
            v8,
            qs,
            ks,
            vs,
            q.dtype,
            128,
            **opts,
        )
        reference = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, -129:], k, v
        )

    # The cached slice may split the context and round weights differently.
    assert relative_rms(cached, full[:, :, -129:]) < 0.05
    assert relative_rms(cached, reference) < 0.08
    assert cached.isfinite().all()


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("context", [513, 8193])
def test_padded_values_get_no_weight(context: int, optimized: bool) -> None:
    with torch.inference_mode():
        q = torch.randn(1, 8, 129, 64, device="cuda", dtype=torch.float16)
        k = torch.randn(1, 2, context, 64, device="cuda", dtype=torch.float16)
        q8, qs = quantize(q)
        k8, ks = quantize(k)
        v8, vs = quantize(torch.randn_like(k))
        v8 = v8.transpose(-1, -2)
        # Pad V rows with the largest FP8 value, so weight on them shows.
        padded = torch.full(
            size=(*v8.shape[:-1], context + 16 - context % 16),
            fill_value=448.0,
            device="cuda",
        ).to(torch.float8_e4m3fn)
        padded[..., :context] = v8
        opts: dict[str, Any] = {
            "qs": qs,
            "ks": ks,
            "vs": vs,
            "dtype": q.dtype,
            "query_tile": 128,
            "accumulation_chunk": 0 if optimized else 16,
            "scale_weights_in_exp": optimized,
            "fuse_score_scale": optimized,
        }
        torch.testing.assert_close(
            actual=attn_fwd__qk_e4m3__pv_e4m3__scale_head(
                q=q8, k=k8, v=padded, **opts
            ),
            expected=attn_fwd__qk_e4m3__pv_e4m3__scale_head(
                q=q8, k=k8, v=v8.contiguous(), **opts
            ),
            rtol=1e-3,
            atol=2e-5,
        )


def test_launch_over_grid_limit() -> None:
    # 8,193 batch elements x 8 heads exceed the 65,535 programs CUDA allows
    # along the batch-head grid axis, so the last 2 run in a second launch.
    with torch.inference_mode():
        q = torch.randn(8193, 8, 1, 64, device="cuda", dtype=torch.float16)
        k = torch.randn(8193, 8, 16, 64, device="cuda", dtype=torch.float16)
        q8, qs = quantize(q)
        k8, ks = quantize(k)
        v8, vs = quantize(torch.randn_like(k))
        v8 = v8.transpose(-1, -2).contiguous()
        out = attn_fwd__qk_e4m3__pv_e4m3__scale_head(
            q=q8,
            k=k8,
            v=v8,
            qs=qs,
            ks=ks,
            vs=vs,
            dtype=q.dtype,
            query_tile=128,
        )
        # The last 3 cover both launches and the boundary between them.
        torch.testing.assert_close(
            actual=out[-3:],
            expected=attn_fwd__qk_e4m3__pv_e4m3__scale_head(
                q=q8[-3:],
                k=k8[-3:],
                v=v8[-3:],
                qs=qs[-3:],
                ks=ks[-3:],
                vs=vs[-3:],
                dtype=q.dtype,
                query_tile=128,
            ),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize(("query_heads", "kv_heads"), [(3, 2), (1, 2), (2, 0)])
def test_invalid_attention_launch(query_heads: int, kv_heads: int) -> None:
    q = torch.empty(
        1, query_heads, 1, 64, device="cuda", dtype=torch.float8_e4m3fn
    )
    k = q.new_empty(1, kv_heads, 1, 64)
    qs = torch.ones(1, query_heads, 1, 1, device="cuda")
    ks = qs.new_ones(1, kv_heads, 1, 1)
    with pytest.raises(ValueError, match="K/V heads"):
        attn_fwd__qk_e4m3__pv_e4m3__scale_head(
            q,
            k,
            k.transpose(-1, -2).contiguous(),
            qs,
            ks,
            ks,
            dtype=torch.float16,
            query_tile=64,
        )


@pytest.mark.parametrize(
    ("query_heads", "kv_heads", "channels"),
    [(16, 2, 64), (8, 8, 128), (8, 1, 256)],
)
def test_few_rows_match_many_rows(
    query_heads: int, kv_heads: int, channels: int
) -> None:
    # A call with few query rows splits the context over programs; its rows
    # must match the same rows of a call with many rows up to FP8 rounding.
    with torch.inference_mode():
        # Heads of different magnitudes catch scales read for the wrong head.
        q = torch.randn(2, query_heads, 8192, channels, device="cuda")
        q = (
            q
            * torch.linspace(0.2, 1, query_heads, device="cuda")[:, None, None]
        ).half()
        k = torch.randn(2, kv_heads, 30001, channels, device="cuda").half()
        v = torch.randn(k.shape, device="cuda")
        v = (
            v * torch.arange(1, kv_heads + 1, device="cuda")[:, None, None]
        ).half()
        q8, qs = quantize(q)
        k8, ks = quantize(k)
        v8, vs = quantize(v)

        def attend(q8: Tensor) -> Tensor:
            return attn_fwd__qk_e4m3__pv_e4m3__scale_head(
                q=q8,
                k=k8,
                v=v8.transpose(-1, -2).contiguous(),
                qs=qs,
                ks=ks,
                vs=vs,
                dtype=q.dtype,
                query_tile=128,
            )

        out = attend(q8)
        actual = attend(q8[:, :, -20:].contiguous())
        expected = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, -20:].float(), k.float(), v.float(), enable_gqa=True
        )

    assert actual.isfinite().all()
    assert relative_rms(actual, out[:, :, -20:]) < 0.08
    assert relative_rms(actual, expected) < 0.08


def test_group_larger_than_split_tile() -> None:
    with torch.inference_mode():
        q = torch.randn(1, 256, 16, 64, device="cuda", dtype=torch.float16)
        k = torch.randn(1, 1, 4097, 64, device="cuda", dtype=torch.float16)
        v = torch.randn_like(k)
        q8, qs = quantize(q)
        k8, ks = quantize(k)
        v8, vs = quantize(v)
        actual = attn_fwd__qk_e4m3__pv_e4m3__scale_head(
            q=q8,
            k=k8,
            v=v8.transpose(-1, -2).contiguous(),
            qs=qs,
            ks=ks,
            vs=vs,
            dtype=q.dtype,
            query_tile=128,
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, enable_gqa=True
        )

    assert actual.isfinite().all()
    assert relative_rms(actual, expected) < 0.08
