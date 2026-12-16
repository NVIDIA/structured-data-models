# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-query ICL fitting preserves sharded caches and prediction replay."""

from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from sdm.cache import Cache, KVCacheEntry
from sdm.distributed.layout import TableMesh
from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.models.kumo.tabular.parallel import _ContextParallelKumoTabular
from test.distributed._kumo import TINY_MODEL_KWARGS, initialize_parameters
from test.distributed._runtime import distributed_session, spawn_workers


def _check_fit_and_replay(
    model: _ContextParallelKumoTabular, rows: int
) -> None:
    """Check kernel inputs and the values retained for prediction."""
    core, mesh = model.model, model.mesh
    x = torch.arange(rows * 16).reshape(1, rows, 16).float().sin()
    y = torch.arange(rows).reshape(1, rows).float().cos()
    start, end = mesh.context(rows)
    native_cache, cache = Cache(), Cache()
    options = dict(model.attention_options)
    calls = []
    sdpa = F.scaled_dot_product_attention

    def observe(query, key, value, **kwargs):
        # These are actual SDPA operands, not requested chunk-size settings.
        calls.append((query.size(-2), key.size(-2)))
        assert torch.backends.cuda.math_sdp_enabled()
        assert not torch.backends.cuda.mem_efficient_sdp_enabled()
        return sdpa(query, key, value, **kwargs)

    with torch.inference_mode():
        with sdpa_kernel(SDPBackend.MATH):
            core.icl_block(x.clone(), y, cache=native_cache)
        # Invoke fit outside the reference's policy scope so the observation
        # also checks that production fitting selects the MATH backend.
        with patch.object(F, "scaled_dot_product_attention", observe):
            model._icl(x[:, start:end].clone(), y[:, start:end], rows, cache)

        # Two layers attend; the final layer only records K/V. A single key
        # needs no softmax kernel, and an empty owner has no queries.
        expected_calls = [(end - start, rows)] * 2
        assert calls == (expected_calls if rows > 1 and end > start else [])
        assert model.attention_options == options
        for name, item in cache.items():
            entry = cast(KVCacheEntry, item)
            reference = cast(KVCacheEntry, native_cache[name])
            for actual, expected in zip(
                entry._tensors(), reference._tensors()
            ):
                # Temporary global K/V must never replace the local cache.
                assert actual.size(-3) == end - start
                torch.testing.assert_close(
                    actual, expected[:, start:end], atol=1e-6, rtol=1e-5
                )

        native_cache.freeze()
        cache.freeze()
        query = torch.arange(48).reshape(1, 3, 16).float().cos()
        with sdpa_kernel(SDPBackend.MATH):
            expected = core.icl_block(
                query.clone(), y[:, :0], cache=native_cache
            )
        entries = dict(cache)
        saved = {
            name: tuple(
                t.clone() for t in cast(KVCacheEntry, entry)._tensors()
            )
            for name, entry in entries.items()
        }
        for _ in range(2):
            actual = model._icl(query.clone(), y[:, :0], rows, cache)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        assert all(cache[name] is entry for name, entry in entries.items())
        for name, entry in entries.items():
            for actual, expected in zip(
                cast(KVCacheEntry, entry)._tensors(), saved[name]
            ):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _worker(rank: int, world: int, rendezvous: str) -> None:
    with distributed_session(rank, world, rendezvous) as device:
        core = _KumoTabular(
            num_classes=0,
            num_quantiles=1,
            device=device,
            dtype=torch.float32,
            **TINY_MODEL_KWARGS,
        ).eval()
        initialize_parameters(core, device)
        model = _ContextParallelKumoTabular(
            core,
            TableMesh(layout="mesh", mesh_shape=(world, 1)),
            attention_options={
                "query_chunk_size": 2,
                "key_chunk_size": 3,
                "batch_chunk_size": 1,
            },
        )
        # Refit with empty, uneven and equal owners. Both large contexts
        # exceed the old 512-row tile and 520 uses the direct K/V gather.
        for rows in (1, 7, 519, 520):
            _check_fit_and_replay(model, rows)


@pytest.mark.parametrize("world", [1, 2])
def test_full_query_icl(world: int) -> None:
    """Full-query recording preserves native first/repeat ICL replay."""
    spawn_workers(_worker, world)
