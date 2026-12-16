# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm.nn import SDPA
from sdm.testing import onlyCUDA


@onlyCUDA
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("kv_heads", [2, 4])
def test_fa3_cross_attention(padded: bool, kv_heads: int) -> None:
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("FlashAttention-3 requires Hopper")
    pytest.importorskip("flash_attn_interface")
    # The inducing queries are shared across columns. K/V share a projection.
    query = torch.randn(
        32, 4, 64, device="cuda", dtype=torch.float16, requires_grad=True
    )
    kv = torch.randn(
        3,
        2049,
        2,
        kv_heads,
        64,
        device="cuda",
        dtype=torch.float16,
        requires_grad=True,
    )
    key, value = kv.unbind(2)
    lengths = None
    if padded:
        lengths = torch.tensor(
            [2049, 1536, 511], device="cuda", dtype=torch.int32
        )
    reference = SDPA(
        num_query_heads=4, num_key_value_heads=kv_heads, scale=0.1
    )
    attention = SDPA(
        num_query_heads=4,
        num_key_value_heads=kv_heads,
        scale=0.1,
        attention_backend="fa3",
    )
    expected = reference(query, key, value, seqused_key_value=lengths)
    actual = attention(query, key, value, seqused_key_value=lengths)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=0.02)

    grad = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, (query, kv), grad)
    actual_grads = torch.autograd.grad(actual, (query, kv), grad)
    torch.testing.assert_close(
        actual_grads, expected_grads, atol=3e-3, rtol=0.02
    )
