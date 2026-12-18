# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native task ownership, state keys and unmodified native compilation."""

import pytest
import torch

from sdm.models import ContextParallelKumoTabular, KumoTabular
from sdm.models.kumo.tabular.model import _KumoTabular
from test.distributed._kumo import initialize_parameters, tiny_model_config
from test.distributed._runtime import distributed_session, spawn_workers


def _worker(rank: int, world: int, rendezvous: str) -> None:
    with (
        distributed_session(rank, world, rendezvous) as device,
        tiny_model_config(),
    ):
        native = KumoTabular(task="regression", size="small", pretrained=False)
        initialize_parameters(native, device)
        model = ContextParallelKumoTabular(
            task="regression",
            size="small",
            pretrained=False,
            sharded_column_offload=True,
        )
        assert set(model.state_dict()) == set(native.state_dict())
        assert all(
            type(core) is _KumoTabular for core in model.models.values()
        )
        owners = {id(p) for p in model.parameters()}
        assert len(owners) == len(tuple(native.parameters()))
        for task, execution in model._execution.items():
            assert execution.model is model.models[task]
            assert {id(p) for p in execution.parameters()} <= owners
        model.load_state_dict(native.state_dict())
        model.to(dtype=torch.float64)
        assert (
            next(model.models["regression"].parameters()).dtype
            == torch.float64
        )
        model.to(dtype=torch.float32)
        x = torch.arange(17 * 5).view(17, 5).float().sin()
        x[2, 0] = torch.nan
        y = torch.arange(17).view(-1, 1).float().cos()
        query = x[:3].nan_to_num()
        # Sampling must agree to isolate execution and cache ownership.
        native.fit(
            x,
            y,
            num_estimators=2,
            generator=torch.Generator().manual_seed(37),
        )
        model.fit(
            x if rank == 0 else None,
            y if rank == 0 else None,
            num_estimators=2,
            generator=torch.Generator().manual_seed(37),
        )
        expected = native.predict(query)
        actual = model.predict(query if rank == 0 else None)
        torch.testing.assert_close(
            actual.numerical, expected.numerical, atol=2e-5, rtol=2e-4
        )
        native.compile(backend="eager")
        compiled = native.predict(query)
        torch.testing.assert_close(
            compiled.numerical, expected.numerical, atol=1e-6, rtol=1e-5
        )
        with pytest.raises(RuntimeError, match="compilation is unsupported"):
            model.compile(backend="eager")
        repeat = model.predict(query if rank == 0 else None)
        torch.testing.assert_close(
            repeat.numerical, actual.numerical, atol=0, rtol=0
        )
        # A replaced core could otherwise publish one set of weights
        # while replay silently uses a different set.
        replacement = KumoTabular(
            task="regression", size="small", pretrained=False
        )
        model.models["regression"] = replacement.models["regression"]
        with pytest.raises(RuntimeError, match="Task module was replaced"):
            model.predict(query if rank == 0 else None)
        ready = torch.ones((), dtype=torch.int)
        torch.distributed.all_reduce(ready)
        assert ready.item() == world
        model.clear()
        assert model._cache is None
        assert set(model.state_dict()) == set(native.state_dict())


def test_native_task_ownership() -> None:
    spawn_workers(_worker, 2)
