# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native cache dimensions survive distributed offload."""

from unittest.mock import patch

import torch

from sdm.models.kumo.tabular.sharded_offload import ShardedColumnOffload
from test.distributed._runtime import spawn_workers
from test.distributed.test_sharded_offload import model_worker


def worker(rank, world, path):
    expected = []
    old_offload = ShardedColumnOffload.offload
    old_restore = ShardedColumnOffload.restore

    def marks(cache):
        result = []

        def record(tensor, dim):
            result.append((tuple(tensor.shape), tensor.dtype, dim))

        with patch.object(torch._dynamo, "maybe_mark_dynamic", record):
            cache._mark_dynamic({-3, -2, -1})
        return result

    def offload(owner, cache, member):
        expected[:] = marks(cache)
        assert expected, "native ICL records dynamic dimensions"
        return old_offload(owner, cache, member)

    def restore(owner, cache, member, device):
        result = old_restore(owner, cache, member, device)
        assert marks(result) == expected
        return result

    with (
        patch.object(ShardedColumnOffload, "offload", offload),
        patch.object(ShardedColumnOffload, "restore", restore),
    ):
        model_worker(rank, world, path, rows=7)


def test_native_loop_offload_preserves_dynamic_marks():
    spawn_workers(worker, 2)
