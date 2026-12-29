# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm.nn import SwiGLU
from sdm.testing import withCUDA


@withCUDA
def test_swiglu(device: torch.device) -> None:
    module = SwiGLU(channels=4, hidden_channels=7, device=device)
    x = torch.randn(2, 3, 4, device=device, requires_grad=True)

    out = module(x)
    assert out.size() == (2, 3, 4)
    assert out.device == device
    out.sum().backward()

    with torch.no_grad():
        torch.testing.assert_close(module(x), out, rtol=0, atol=0)
    with torch.inference_mode():
        torch.testing.assert_close(module(x), out, rtol=0, atol=0)
