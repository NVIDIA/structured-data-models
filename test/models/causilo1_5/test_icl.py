# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm.cache import Cache
from sdm.models.causilo1_5.icl import ICLBlock
from sdm.testing import onlyCUDA, withCUDA


@withCUDA
def test_icl_block(device: torch.device) -> None:
    block = ICLBlock(
        num_classes=3,
        out_channels=3,
        channels=8,
        num_layers=2,
        num_heads=2,
        device=device,
    )
    x = torch.randn(2, 5, 8, device=device)
    y = torch.randint(3, (2, 3), device=device)

    with torch.no_grad():
        out = block(x.clone(), y)
    torch.testing.assert_close(block(x.clone(), y), out, atol=1e-4, rtol=1e-4)

    assert out.size() == (2, 2, 3)
    assert out.dtype == x.dtype
    assert out.device == device

    cache = Cache()
    with torch.no_grad():
        fit_out = block(x[..., :3, :].clone(), y, cache=cache)
        replayed = block(
            x[..., 3:, :].clone(),
            y[..., :0],
            cache=cache.freeze(),
        )

    assert fit_out.size() == (2, 0, 3)
    assert cache.size() > 0
    torch.testing.assert_close(replayed, out, atol=1e-4, rtol=1e-4)


@onlyCUDA
def test_icl_head_autocast() -> None:
    block = ICLBlock(
        num_classes=3,
        out_channels=3,
        channels=8,
        num_layers=2,
        num_heads=2,
        device="cuda",
    )
    x = torch.randn(2, 5, 8, device="cuda")
    y = torch.randint(3, (2, 3), device="cuda")

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = block(x, y)

    assert out.dtype == torch.float32
