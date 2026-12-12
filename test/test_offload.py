# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm.offload import HostWorkspace, _OffloadedTensor
from sdm.testing import onlyCUDA


@onlyCUDA
def test_offloaded_tensor_delayed_compute() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    values = torch.randint(-100, 100, (50, 8), device=device).float()
    out = torch.empty_like(values)

    with (
        HostWorkspace(device) as workspace,
        _OffloadedTensor(
            rows=50,
            row_shape=(8,),
            dtype=torch.float32,
            device=device,
            workspace=workspace,
            rows_per_chunk=2,
        ) as offloaded,
    ):
        sync_debug_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for rows, chunk in offloaded.chunks(load=False):
                torch.cuda._sleep(1_000_000)
                chunk.copy_(values[rows])
            for _ in range(3):
                for _, chunk in offloaded.chunks():
                    torch.cuda._sleep(1_000_000)
                    chunk.add_(1)
            for rows, chunk in offloaded.chunks(store=False):
                torch.cuda._sleep(1_000_000)
                out[rows] = 2 * chunk
                chunk.zero_()
        finally:
            torch.cuda.set_sync_debug_mode(sync_debug_mode)

    assert torch.equal(out, 2 * (values + 3))
