# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm._attention.backends import (
    AttentionBackend,
    FlashAttention3Backend,
    FP8AttentionBackend,
    FP8QueryScaleAttentionBackend,
    SageAttentionBackend,
)


@pytest.mark.parametrize(
    "backend",
    [
        FlashAttention3Backend(),
        FP8AttentionBackend(),
        FP8QueryScaleAttentionBackend(),
        SageAttentionBackend(),
    ],
)
def test_attention_backend_declines_lse(backend: AttentionBackend) -> None:
    query = torch.randn(2, 5, 4, 8)
    key = torch.randn(2, 3, 4, 8)
    assert not backend.supports(
        query=query,
        key=key,
        value=key,
        attn_mask=None,
        seqused_key_value=None,
        is_causal=False,
        dropout_p=0.0,
        scale=None,
        return_lse=True,
    )


def test_attention_backend_list_registry() -> None:
    names = AttentionBackend.list_registry()
    assert {"torch", "fa3", "fp8", "fp8_query_scale", "sage"} <= set(names)
    assert "fp8_dynamic" not in names
    dynamic = AttentionBackend.from_registry("fp8")
    calibrated = AttentionBackend.from_registry("fp8_query_scale")
    assert type(dynamic) is FP8AttentionBackend
    assert type(calibrated) is FP8QueryScaleAttentionBackend
    assert not dynamic.use_query_scale
    assert calibrated.use_query_scale
