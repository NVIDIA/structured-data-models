# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native replay and complete-context imputation."""

import pytest
import torch

from sdm.cache import Cache, KVCacheEntry
from sdm.distributed.layout import RowPartition
from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.models.kumo.tabular.parallel import _ContextParallelKumoTabular
from test.distributed._kumo import initialize_parameters
from test.distributed._runtime import distributed_session, spawn_workers
from test.distributed.test_column_pipeline import (
    _column_schedule,
    _small_embedding_model,
)


def worker(rank, world, path, rows, features):
    with distributed_session(rank, world, path):
        core = _small_embedding_model().eval()
        initialize_parameters(core, torch.device("cpu"))
        partition = RowPartition()
        model = _column_schedule(core, partition)
        context = (
            torch.arange(rows * features)
            .reshape(1, rows, features)
            .float()
            .sin()
        )
        context[..., 0, :] = torch.nan
        context[..., :, -1] = torch.nan
        query = (
            torch.arange(3 * features).reshape(1, 3, features).float().cos()
        )
        query[..., 0, 0] = torch.nan
        targets = torch.arange(rows).reshape(1, rows).float().sin()
        mask = (torch.arange(features) % 2 == 0).unsqueeze(0)
        native_cache, cache = Cache(), Cache()
        with torch.inference_mode():
            core(context, targets, mask, cache=native_cache)
            # Use global imputation means before slicing context rows.
            model(context, targets, mask, cache=cache)
            native_cache.freeze()
            cache.freeze()
            expected = core(query, targets[..., :0], mask, cache=native_cache)
            saved = {
                k: tuple(t.clone() for t in v._tensors())
                for k, v in cache.items()
                if isinstance(v, KVCacheEntry)
            }
            for _ in range(2):
                actual = model(query, targets[..., :0], mask, cache=cache)
                torch.testing.assert_close(
                    actual, expected, atol=1e-6, rtol=1e-5
                )
            for k, tensors in saved.items():
                entry = cache[k]
                assert isinstance(entry, KVCacheEntry)
                for a, b in zip(entry._tensors(), tensors, strict=True):
                    assert torch.equal(a, b)
            torch.testing.assert_close(
                cache["cell_impute_mean"],
                native_cache["cell_impute_mean"],
                atol=0,
                rtol=0,
            )


@pytest.mark.parametrize(
    ("world", "rows", "features"),
    [(1, 7, 1), (2, 7, 3), (4, 2, 5), (2, 7, 130)],
)
def test_native_true_replay(world, rows, features):
    spawn_workers(worker, world, rows, features)


def autocast_worker(rank, world, path, rows):
    with distributed_session(rank, world, path):
        core = _small_embedding_model().eval()
        initialize_parameters(core, torch.device("cpu"))
        model = _ContextParallelKumoTabular(core, RowPartition())
        context = torch.arange(rows * 5).reshape(1, rows, 5).float().sin()
        y = torch.arange(rows).reshape(1, rows).float()
        mask = torch.zeros(1, 5, dtype=torch.bool)
        q = torch.arange(15).reshape(1, 3, 5).float().cos()
        c, nc = Cache(), Cache()
        with (
            torch.inference_mode(),
            torch.autocast("cpu", dtype=torch.bfloat16),
        ):
            core(context, y, mask, cache=nc)
            model(context, y, mask, cache=c)
            expected = core(q, y[..., :0], mask, cache=nc.freeze())
            actual = model(q, y[..., :0], mask, cache=c.freeze())
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(("world", "rows"), [(1, 7), (2, 7), (4, 2)])
def test_native_autocast_fallback(world, rows):
    spawn_workers(autocast_worker, world, rows)


def classification_worker(rank, world, path, rows):

    with distributed_session(rank, world, path):
        core = _KumoTabular(
            num_classes=3,
            num_quantiles=1,
            cell_channels=8,
            num_embedding_layers=2,
            num_embedding_heads=2,
            num_inducing_points=3,
            group_size=3,
            num_frequencies=3,
            num_readout_tokens=2,
            icl_channels=16,
            num_icl_layers=2,
            num_icl_heads=2,
        ).eval()
        initialize_parameters(core, torch.device("cpu"))
        parallel = _ContextParallelKumoTabular(core, RowPartition())
        x = torch.arange(rows * 5).reshape(1, rows, 5).float().sin()
        x[..., 0, 0] = torch.nan
        y = torch.arange(rows).reshape(1, rows) % 3
        q = torch.arange(15).reshape(1, 3, 5).float().cos()
        mask = (torch.arange(5) % 2 == 0).unsqueeze(0)
        actual_cache, expected_cache = Cache(), Cache()
        with torch.inference_mode():
            core(x, y, mask, cache=expected_cache)
            parallel(x, y, mask, cache=actual_cache)
            expected = core(q, y[..., :0], mask, cache=expected_cache.freeze())
            for _ in range(2):
                actual = parallel(
                    q, y[..., :0], mask, cache=actual_cache.freeze()
                )
                torch.testing.assert_close(
                    actual, expected, atol=1e-6, rtol=1e-5
                )


@pytest.mark.parametrize(("world", "rows"), [(1, 7), (2, 7), (4, 2)])
def test_classification_native_replay(world, rows):
    spawn_workers(classification_worker, world, rows)
