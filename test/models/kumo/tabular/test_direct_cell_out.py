# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write cell projections to strided output buffers."""

from unittest.mock import MagicMock

import torch

import sdm.models.tabfm.cell_embedding as native_cell
from sdm.cache import Cache
from sdm.models._token_buffer import TokenBuffer
from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.models.kumo.tabular.parallel import _ContextParallelKumoTabular


def test_direct_out_has_no_full_cell_allocation_after_budget(monkeypatch):
    core = _KumoTabular(
        num_classes=0,
        num_quantiles=1,
        cell_channels=8,
        num_embedding_layers=1,
        num_embedding_heads=2,
        num_inducing_points=3,
        group_size=3,
        num_frequencies=3,
        num_readout_tokens=2,
        icl_channels=16,
        num_icl_layers=1,
        num_icl_heads=2,
    )
    model = _ContextParallelKumoTabular(core, MagicMock())
    x = torch.arange(35).reshape(1, 7, 5).float().sin()
    x[..., 0, 0] = torch.nan
    mask = torch.zeros(1, 5, dtype=torch.bool)
    cache = Cache(cell_impute_mean=x.nanmean(-2, keepdim=True))
    buffer = TokenBuffer(
        (1, 7, 7, 8), dtype=torch.float32, device=torch.device("cpu")
    )
    buffer.tensor.fill_(7)
    tokens = buffer.tensor.transpose(-2, -3)
    destination = tokens[..., 2:, :]
    events = []

    def budget(device):
        events.append("budget")
        return 1  # Forces one-row chunks without requiring CUDA.

    original = torch.Tensor.new_empty

    def allocate(tensor, size, *args, **kwargs):
        if tuple(size) == (1, 7, 5, 8):
            events.append("full-cell-output")
        return original(tensor, size, *args, **kwargs)

    # CPU tensors only: select the native CUDA-budget branch to observe order.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    monkeypatch.setattr(native_cell, "chunk_memory_limit", budget)
    monkeypatch.setattr(torch.Tensor, "new_empty", allocate)
    with torch.inference_mode():
        separate = model._embed_cells(x, mask, cache)
        assert events == ["budget", "full-cell-output"]
        events.clear()
        direct = model._embed_cells(x, mask, cache, out=destination)
    assert events == ["budget"]
    assert direct is destination
    torch.testing.assert_close(direct, separate)
    assert torch.equal(
        tokens[..., :2, :], torch.full_like(tokens[..., :2, :], 7)
    )
