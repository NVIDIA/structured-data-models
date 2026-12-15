# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch

from sdm.cache import (
    Cache,
    Float8PerHead,
    Float8Tensor,
    Int8KeyFloat8Value,
    Int8Tensor,
    KVCacheEntry,
    QuantizedTensor,
)
from sdm.models.kumo.tabular.icl import ICLBlock
from sdm.nn.attention_backend import TorchAttentionBackend
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize(
    ("num_classes", "out_channels"),
    [(3, 4), (0, 5)],
)
@pytest.mark.parametrize(
    "num_key_value_heads_for_query",
    [
        pytest.param(None, id="mha"),
        pytest.param(1, id="mqa"),
    ],
)
def test_icl_block(
    device: torch.device,
    num_classes: int,
    out_channels: int,
    num_key_value_heads_for_query: int | None,
) -> None:
    block = ICLBlock(
        num_classes=num_classes,
        out_channels=out_channels,
        channels=8,
        num_layers=3,
        num_heads=2,
        device=device,
        num_key_value_heads_for_query=num_key_value_heads_for_query,
    )
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    x = torch.randn(2, 5, 8, device=device)
    if num_classes == 0:
        y = torch.tensor(
            [[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]],
            device=device,
        )
    else:
        y = torch.randint(num_classes, (2, 3), device=device)

    with torch.no_grad():
        out = block(x.clone(), y)

    assert out.size() == (2, 2, out_channels)
    assert out.dtype == x.dtype
    assert out.device == device

    if num_key_value_heads_for_query is not None:
        mha = ICLBlock(
            num_classes=num_classes,
            out_channels=out_channels,
            channels=8,
            num_layers=3,
            num_heads=2,
            device=device,
        )
        mha.load_state_dict(block.state_dict())
        with torch.no_grad():
            assert not torch.allclose(mha(x.clone(), y), out)

    cache = Cache()
    with torch.no_grad():
        fit_out = block(x[..., :3, :].clone(), y, cache=cache)
        replayed = block(
            x[..., 3:, :].clone(),
            y[..., :0],
            cache=cache.freeze(),
        )

    assert fit_out.size() == (2, 0, out_channels)
    assert cache.size() > 0
    torch.testing.assert_close(replayed, out, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("train_size", [None, [3, 5]])
def test_icl_block_fp8_query_scales(train_size: list[int] | None) -> None:
    backend = TorchAttentionBackend()
    backend.kv_cache_format = Float8PerHead()
    backend.use_query_scale = True
    blocks = [
        ICLBlock(
            num_classes=3,
            out_channels=4,
            channels=8,
            num_layers=num_layers,
            num_heads=2,
            num_key_value_heads_for_query=1,
            attention_backend=backend,
        )
        for num_layers in (2, 3)
    ]
    for parameter in blocks[0].parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    blocks[1].load_state_dict(blocks[0].state_dict(), strict=False)
    x = torch.randn(2, 8, 8)
    y = torch.randint(3, (2, 8))
    caches = [Cache() for _ in blocks]
    with torch.no_grad():
        for block, cache in zip(blocks, caches, strict=True):
            block(
                x.clone(),
                y,
                cache=cache,
                train_size=None
                if train_size is None
                else torch.tensor(train_size, dtype=torch.int32),
            )

    # The last layer stores the scale it stores as a middle layer.
    assert len(caches[0]) == 2
    for key, entry in caches[0].items():
        query_scale = cast(KVCacheEntry, entry).query_scale
        assert query_scale is not None
        torch.testing.assert_close(
            actual=query_scale,
            expected=cast(KVCacheEntry, caches[1][key]).query_scale,
        )


@pytest.mark.parametrize(
    ("attention_backend", "key_type", "stored"),
    [
        ("fp8_query_scale", Float8Tensor, True),
        ("fp8", Float8Tensor, False),
        ("sage", Int8Tensor, False),
    ],
)
def test_icl_block_fp8_attention_backend_query_scales(
    attention_backend: str,
    key_type: type[QuantizedTensor],
    stored: bool,
) -> None:
    # At fit, a single layer has no queries, so no FP8 kernel runs.
    block = ICLBlock(
        num_classes=3,
        out_channels=4,
        channels=8,
        num_layers=1,
        num_heads=2,
        attention_backend=attention_backend,
    )
    cache = Cache()
    with torch.no_grad():
        block(x=torch.randn(2, 3, 8), y=torch.randint(3, (2, 3)), cache=cache)

    entry = cast(KVCacheEntry, cache["icl_block.layer0"])
    assert isinstance(entry.key, key_type)
    assert isinstance(entry.value, Float8Tensor)
    assert (entry.query_scale is not None) == stored


def test_icl_block_int8_key_fp8_value_cache_layout() -> None:
    # The cache keeps fewer key/value heads than fit attends with.
    backend = TorchAttentionBackend()
    backend.kv_cache_format = Int8KeyFloat8Value()
    block = ICLBlock(
        num_classes=3,
        out_channels=4,
        channels=8,
        num_layers=1,
        num_heads=2,
        num_key_value_heads_for_query=1,
        attention_backend=backend,
    )
    cache = Cache()
    with torch.no_grad():
        block(
            x=torch.randn(2, 70, 8), y=torch.randint(3, (2, 70)), cache=cache
        )

    entry = cast(KVCacheEntry, cache["icl_block.layer0"])
    key = cast(QuantizedTensor, entry.key)
    value = cast(QuantizedTensor, entry.value)
    assert key.size(-2) == value.size(-2) == 1
    # Keys stay `[..., H, KV, C]` and values `[..., H, C, KV]` in memory:
    assert key.qdata.transpose(-3, -2).is_contiguous()
    assert value.qdata.stride(-3) == 1
