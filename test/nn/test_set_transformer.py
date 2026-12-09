# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import pytest
import torch
from torch import Tensor

from sdm.cache import KVCacheEntry, KVCacheFormat, QuantizedTensor
from sdm.nn import (
    AttentionState,
    GatedLogScale,
    InducedTransformerBlock,
    LogScale,
    QASSMax,
    QueryScaling,
    RMSNorm,
    TransformerBlock,
)
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize("num_key_value_heads", [None, 1])
def test_induced_transformer_block(
    device: torch.device,
    num_key_value_heads: int | None,
) -> None:
    batch_size = 2
    set_size = 6
    channels = 8
    module = InducedTransformerBlock(
        channels=channels,
        num_inducing_points=4,
        inducing_block=TransformerBlock(
            channels=channels,
            num_query_heads=2,
            num_key_value_heads=num_key_value_heads,
            mlp=torch.nn.Identity(),
            device=device,
        ),
        output_block=TransformerBlock(
            channels=channels,
            num_query_heads=2,
            num_key_value_heads=num_key_value_heads,
            mlp=torch.nn.Identity(),
            device=device,
        ),
        device=device,
    )
    query = torch.randn(batch_size, set_size, channels, device=device)

    # Self-attention: `key_value` defaults to `query`.
    out = module(query)
    assert out.shape == query.shape
    assert out.dtype == query.dtype
    assert out.device == query.device

    # Cross-attention against a separate key/value context.
    context_size = 4
    key_value = torch.randn(batch_size, context_size, channels, device=device)
    out_cross = module(query, key_value=key_value)
    assert out_cross.shape == query.shape

    # Passing `key_value=query` explicitly matches the self-attention default.
    out_explicit = module(query, key_value=query)
    torch.testing.assert_close(out_explicit, out)

    # Per-batch valid context lengths restrict the attended key/value range.
    seqused = torch.full(
        (batch_size,), context_size, dtype=torch.int32, device=device
    )
    out_seqused = module(query, key_value=key_value, seqused_key_value=seqused)
    torch.testing.assert_close(out_seqused, out_cross)


def test_induced_transformer_block_kv_cache() -> None:
    batch_size = 2
    set_size = 6
    context_size = 5
    channels = 8
    num_heads = 2
    num_inducing_points = 4
    module = InducedTransformerBlock(
        channels=channels,
        num_inducing_points=num_inducing_points,
        inducing_block=TransformerBlock(
            channels=channels,
            num_query_heads=num_heads,
            mlp=torch.nn.Identity(),
        ),
        output_block=TransformerBlock(
            channels=channels,
            num_query_heads=num_heads,
            mlp=torch.nn.Identity(),
        ),
    )

    query = torch.randn(batch_size, set_size, channels)
    key_value = torch.randn(batch_size, context_size, channels)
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
    cached_out = module(query=query, key_value=kv)
    with torch.no_grad():
        chunked_out = module(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            batch_size_limit=1,
        )
        chunked_cache_out, chunked_kv = module(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            return_key_value=True,
            batch_size_limit=1,
        )
        chunked_cached_out = module(
            query=query,
            key_value=chunked_kv,
            batch_size_limit=1,
        )
    assert kv.key.size() == (
        batch_size,
        num_inducing_points,
        num_heads,
        channels // num_heads,
    )
    assert kv.value.size() == kv.key.size()
    torch.testing.assert_close(cache_out, direct_out)
    torch.testing.assert_close(cached_out, direct_out)
    torch.testing.assert_close(chunked_out, direct_out)
    torch.testing.assert_close(chunked_cache_out, direct_out)
    torch.testing.assert_close(chunked_cached_out, direct_out)
    torch.testing.assert_close(chunked_kv.key, kv.key)
    torch.testing.assert_close(chunked_kv.value, kv.value)

    # The cache encodes only the context, so an unrelated query reuses it and
    # matches a full forward of that query over the same context.
    other_query = torch.randn(batch_size, set_size, channels)
    other_direct_out = module(
        query=other_query,
        key_value=key_value,
        seqused_key_value=seqused_key_value,
    )
    other_cached_out = module(query=other_query, key_value=kv)
    torch.testing.assert_close(other_cached_out, other_direct_out)

    # Self-attention reuses the same cached key/value path.
    self_out = module(query=query)
    self_cache_out, self_kv = module(query=query, return_key_value=True)
    self_cached_out = module(query=query, key_value=self_kv)
    assert self_kv.key.size() == (
        batch_size,
        num_inducing_points,
        num_heads,
        channels // num_heads,
    )
    assert self_kv.value.size() == self_kv.key.size()
    torch.testing.assert_close(self_cache_out, self_out)
    torch.testing.assert_close(self_cached_out, self_out)


def _induced_block(
    device: torch.device,
    num_key_value_heads: int | None = None,
    query_scaling: Literal["log", "gated_log", "qassmax"] | None = None,
    gate: bool = False,
    post_attn_norm: bool = False,
) -> InducedTransformerBlock:
    channels = 32
    num_query_heads = 4
    head_channels = channels // num_query_heads

    def transformer_block() -> TransformerBlock:
        scaling: QueryScaling | None = None
        if query_scaling == "log":
            scaling = LogScale(num_query_heads, device=device)
        elif query_scaling == "gated_log":
            scaling = GatedLogScale(
                channels=head_channels,
                num_heads=num_query_heads,
                hidden_channels=4,
                device=device,
            )
        elif query_scaling == "qassmax":
            scaling = QASSMax(
                channels=head_channels,
                num_heads=num_query_heads,
                hidden_channels=4,
                device=device,
            )
        return TransformerBlock(
            channels=channels,
            num_query_heads=num_query_heads,
            mlp=torch.nn.Linear(channels, channels, device=device),
            num_key_value_heads=num_key_value_heads,
            query_norm=RMSNorm(channels, device=device),
            key_value_norm=RMSNorm(channels, device=device),
            post_attn_norm=RMSNorm(channels, device=device)
            if post_attn_norm
            else None,
            key_transform=RMSNorm(head_channels, device=device),
            query_scaling=scaling,
            gate=torch.nn.Sequential(
                torch.nn.Linear(channels, channels, device=device),
                torch.nn.Sigmoid(),
            )
            if gate
            else None,
            device=device,
        )

    module = InducedTransformerBlock(
        channels=channels,
        num_inducing_points=3,
        inducing_block=transformer_block(),
        output_block=transformer_block(),
        device=device,
    )
    # Randomize zero-initialized output projections so attention contributes.
    for param in module.parameters():
        torch.nn.init.normal_(param, std=0.5)
    return module


def _induce(
    module: InducedTransformerBlock,
    key_value: Tensor,  # [..., KV, C]
    kv_cache_format: KVCacheFormat | None = None,
) -> KVCacheEntry:
    # The key/value entry of the output block over the whole context.
    _, entry = module(
        query=key_value[..., :0, :],
        key_value=key_value,
        return_key_value=True,
        kv_cache_format=kv_cache_format,
    )
    return entry


def _induce_chunks(
    module: InducedTransformerBlock,
    key_value: Tensor,  # [..., KV, C]
    split_sizes: list[int],
    key_len: int | Tensor | None = None,
    kv_cache_format: KVCacheFormat | None = None,
    batch_size_limit: int | Literal["auto"] | None = None,
) -> KVCacheEntry:
    state: AttentionState | None = None
    for chunk in key_value.split(split_sizes, dim=-2):
        state = module.partial_induce(
            key_value=chunk,
            state=state,
            key_len=key_value.size(-2) if key_len is None else key_len,
            batch_size_limit=batch_size_limit,
        )
    assert state is not None
    return module.finish_induce(state, kv_cache_format=kv_cache_format)


@withCUDA
@pytest.mark.parametrize(
    "query_scaling", [None, "log", "gated_log", "qassmax"]
)
@pytest.mark.parametrize("num_key_value_heads", [None, 2])
@torch.no_grad()
def test_induced_transformer_block_partial_induce(
    device: torch.device,
    query_scaling: Literal["log", "gated_log", "qassmax"] | None,
    num_key_value_heads: int | None,
) -> None:
    module = _induced_block(
        device=device,
        num_key_value_heads=num_key_value_heads,
        query_scaling=query_scaling,
        gate=True,
        post_attn_norm=True,
    )
    key_value = torch.randn(2, 3, 10, 32, device=device)
    expected = _induce(module, key_value)

    # Any chunking of the context, including empty chunks and chunks of one
    # row, and of its batch gives the keys and values of the whole context:
    for split_sizes in ([10], [0, 3, 1, 6], [4, 4, 0, 2], [1] * 10):
        for batch_size_limit in (None, 1, 4, "auto"):
            entry = _induce_chunks(
                module,
                key_value,
                split_sizes,
                batch_size_limit=batch_size_limit,
            )
            torch.testing.assert_close(entry, expected, rtol=1e-4, atol=1e-4)

    # A context without batch dimensions:
    torch.testing.assert_close(
        actual=_induce_chunks(module, key_value[0, 0], [6, 4]),
        expected=_induce(module, key_value[0, 0]),
        rtol=1e-4,
        atol=1e-4,
    )

    # The block applies the entry like the one of the whole context:
    query = torch.randn(2, 3, 5, 32, device=device)
    torch.testing.assert_close(
        actual=module(
            query, key_value=_induce_chunks(module, key_value, [7, 3])
        ),
        expected=module(query, key_value=key_value),
        rtol=1e-4,
        atol=1e-4,
    )


@withCUDA
@torch.no_grad()
def test_induced_transformer_block_partial_induce_key_len(
    device: torch.device,
) -> None:
    module = _induced_block(device=device, query_scaling="log")
    key_value = torch.randn(2, 10, 32, device=device)
    expected = _induce(module, key_value)

    # Query scaling uses the number of keys over all chunks:
    entry = _induce_chunks(module, key_value, [5, 5], key_len=5)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(entry, expected, rtol=1e-4, atol=1e-4)
    key_len = torch.full((2, 1), 10, device=device)
    for batch_size_limit in (None, 1):
        entry = _induce_chunks(
            module,
            key_value,
            [5, 5],
            key_len=key_len,
            batch_size_limit=batch_size_limit,
        )
        torch.testing.assert_close(entry, expected, rtol=1e-4, atol=1e-4)


@withCUDA
@torch.no_grad()
def test_induced_transformer_block_partial_induce_empty_context(
    device: torch.device,
) -> None:
    module = _induced_block(device=device, query_scaling="log", gate=True)
    key_value = torch.randn(2, 0, 32, device=device)

    torch.testing.assert_close(
        actual=_induce_chunks(module, key_value, [0]),
        expected=_induce(module, key_value),
        rtol=0,
        atol=0,
    )


@withCUDA
@pytest.mark.parametrize("name", ["fp8_per_head", "int8_key_fp8_value"])
@torch.no_grad()
def test_induced_transformer_block_finish_induce_kv_cache_format(
    device: torch.device,
    name: str,
) -> None:
    module = _induced_block(device=device, query_scaling="log")
    key_value = torch.randn(2, 10, 32, device=device)
    kv_cache_format = KVCacheFormat.from_registry(name)

    expected = _induce(module, key_value, kv_cache_format=kv_cache_format)
    entry = _induce_chunks(
        module, key_value, [4, 6], kv_cache_format=kv_cache_format
    )

    for actual, stored in [
        (entry.key, expected.key),
        (entry.value, expected.value),
    ]:
        assert isinstance(actual, QuantizedTensor)
        assert isinstance(stored, QuantizedTensor)
        torch.testing.assert_close(
            actual=actual.dequantize(torch.float32),
            expected=stored.dequantize(torch.float32),
            rtol=1e-4,
            atol=1e-4,
        )


@withCUDA
@torch.no_grad()
def test_induced_transformer_block_partial_induce_autocast(
    device: torch.device,
) -> None:
    module = _induced_block(device=device, query_scaling="log", gate=True)
    key_value = torch.randn(2, 9, 32, device=device)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    with torch.autocast(device.type, dtype=dtype):
        expected = _induce(module, key_value)
        entry = _induce_chunks(module, key_value, [4, 5])

    for actual, stored in [
        (entry.key, expected.key),
        (entry.value, expected.value),
    ]:
        assert isinstance(actual, Tensor)
        assert isinstance(stored, Tensor)
        assert actual.dtype == stored.dtype == dtype
        torch.testing.assert_close(actual, stored, rtol=5e-2, atol=5e-2)


@withCUDA
def test_induced_transformer_block_partial_induce_gradients(
    device: torch.device,
) -> None:
    module = _induced_block(device=device)
    key_value = torch.randn(2, 9, 32, device=device)

    with pytest.raises(RuntimeError, match="log-sum-exp"):
        module.partial_induce(key_value, key_len=9)
