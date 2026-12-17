# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public default, and subgroup ownership."""

from typing import Any

import pytest
import torch
import torch.distributed as dist

from sdm.models import ContextParallelKumoTabular, KumoTabular
from test.distributed._kumo import initialize_parameters, tiny_model_config
from test.distributed._runtime import distributed_session, spawn_workers


def _worker(rank, world, rendezvous):
    with (
        distributed_session(rank, world, rendezvous) as device,
        tiny_model_config(),
    ):
        kw: dict[str, Any] = {
            "task": "regression",
            "size": "small",
            "pretrained": False,
            "device": device,
        }
        native = KumoTabular(**kw)
        initialize_parameters(native, device)
        model = ContextParallelKumoTabular(**kw)
        assert model.distributed_layout["embedding_row_parts"] == world
        model.load_state_dict(native.state_dict())
        x = torch.arange(17 * 5).view(17, 5).float().sin()
        y = torch.arange(17).view(-1, 1).float().cos()
        query = x[:3]
        native.fit(
            x, y, num_estimators=1, generator=torch.Generator().manual_seed(37)
        )
        model.fit(
            x if rank == 0 else None,
            y if rank == 0 else None,
            num_estimators=1,
            generator=torch.Generator().manual_seed(37),
        )
        expected = native.predict(query).numerical
        actual = model.predict(query if rank == 0 else None).numerical
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
        model.clear()
        if world == 4:
            group = dist.new_group(ranks=[1, 3])
            if rank in (1, 3):
                assert isinstance(group, dist.ProcessGroup)
                subgroup = ContextParallelKumoTabular(
                    **kw, process_group=group
                )
                assert subgroup.distributed_layout["embedding_row_parts"] == 2
                assert subgroup.distributed_layout["source_input_rank"] == 1
                subgroup.fit(
                    x if rank == 1 else None,
                    y if rank == 1 else None,
                    num_estimators=1,
                    generator=torch.Generator().manual_seed(37),
                )
                result = subgroup.predict(
                    query if rank == 1 else None
                ).numerical
                assert torch.isfinite(result).all()
            dist.barrier()


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_public_default(world):
    spawn_workers(_worker, world)
