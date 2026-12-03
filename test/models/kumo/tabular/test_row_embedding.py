# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch

from sdm.cache import Cache
from sdm.models.kumo.tabular.row_embedding import (
    RowEmbedding,
    _RowGatedLogScale,
)
from sdm.nn import GatedLogScale
from sdm.testing import onlyCUDA, withCUDA


@onlyCUDA
def test_compiled_row_gate_preserves_bias() -> None:
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Fused row gate requires CUDA compute capability 12.0")
    pytest.importorskip("triton")
    gate = _RowGatedLogScale(
        channels=64, num_heads=4, hidden_channels=64, device="cuda"
    )
    reference = GatedLogScale(
        channels=64, num_heads=4, hidden_channels=64, device="cuda"
    )
    up = cast(torch.nn.Linear, gate.gate[0])
    down = cast(torch.nn.Linear, gate.gate[2])
    with torch.no_grad():
        # These MMA terms cancel across separate K tiles. Starting the MMA
        # accumulator with the bias would lose it at the intermediate scale.
        gate.head_scale.fill_(1)
        up.weight.zero_()
        up.weight[0, 0] = 256
        up.weight[0, 32] = -256
        up_bias = cast(torch.Tensor, up.bias)
        up_bias.zero_()
        up_bias[0] = 2**-10
        down.weight[0, 0] = 1024
        reference.load_state_dict(gate.state_dict())
        query = torch.zeros(
            (2, 57, 4, 64), device="cuda", dtype=torch.bfloat16
        )
        query[..., 0] = 256
        query[..., 32] = 256

    stock = torch.compile(reference, fullgraph=True)
    compiled = torch.compile(gate, fullgraph=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = stock(query, key_len=57)
        actual = compiled(query, key_len=57)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@withCUDA
def test_row_embedding(device: torch.device) -> None:
    encoder = RowEmbedding(
        num_classes=0,
        channels=16,
        num_layers=4,
        num_heads=2,
        group_size=3,
        num_frequencies=32,
        num_inducing_points=4,
        num_readout_tokens=2,
        device=device,
    )
    x = torch.randn(2, 5, 3, device=device)
    x[0, 0, 0] = torch.nan
    x[0, 4, 1] = torch.nan
    x[1, 1, 2] = torch.nan
    x[1, 3, 0] = torch.nan
    y = torch.randn(2, 3, device=device)
    categorical_mask = torch.zeros(2, 3, device=device, dtype=torch.bool)

    with torch.no_grad():
        expected = encoder(x, y, categorical_mask)
    assert expected.size() == (2, 5, 32)
    assert expected.device == device

    cache = Cache()
    with torch.no_grad():
        encoder(x[:, :3], y, categorical_mask, cache=cache)
        out = encoder(
            x[:, 3:],
            y[:, :0],
            categorical_mask,
            cache=cache.freeze(),
        )
    assert out.size() == (2, 2, 32)
    assert out.device == device
    torch.testing.assert_close(out, expected[:, 3:], atol=1e-5, rtol=1e-5)
