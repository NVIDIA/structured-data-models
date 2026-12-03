# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm._kernels import rms_norm_cast
from sdm.testing import onlyCUDA


@onlyCUDA
@pytest.mark.parametrize("query_tokens", [4, 13])
def test_rms_norm_pair(query_tokens: int) -> None:
    kernel = pytest.importorskip("sdm._kernels.triton.rms_norm_pair")
    x = torch.randn(3, 13, 256, device="cuda", dtype=torch.bfloat16)
    query_weight = torch.randn(256, device=x.device)
    kv_weight = torch.randn_like(query_weight)
    eps = float(torch.finfo(torch.float32).eps)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected_query = rms_norm_cast(x[:, :query_tokens], query_weight, eps)
        expected_kv = rms_norm_cast(x, kv_weight, eps)
        query, kv = kernel.rms_norm_pair(
            x, query_weight, kv_weight, query_tokens, eps
        )

    torch.testing.assert_close(query, expected_query, rtol=0, atol=0)
    torch.testing.assert_close(kv, expected_kv, rtol=0, atol=0)
