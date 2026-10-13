# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from pathlib import Path
from typing import Any

import pytest
import torch

import sdm.processing as sp
from sdm import Recipe, RelatedTables, Stype, TableTensor, Task
from sdm.cache import Cache
from sdm.models import ICLModel, KumoTabular
from sdm.prior import RandomPrior
from train.data import ICLBatch, sample_batch
from train.engine import train_step
from train.kumo.tabular.objective import loss
from train.kumo.tabular.train import main


@pytest.mark.parametrize("task", list(Task))
@pytest.mark.parametrize("counts", [(2, 2), (2, 0), (0, 2)])
def test_public_kumo_update(task: Task, counts: tuple[int, int]) -> None:
    batch = sample_batch(
        prior=RandomPrior(
            task=task,
            num_numerical=counts[0],
            num_categorical=counts[1],
        ),
        context_size=16,
        query_size=8,
    )
    model = KumoTabular(task=task, size="small", pretrained=False).train()
    recipe = Recipe(features=[sp.ToNumerical(), sp.Standardize()])
    loss_fn = partial(loss, recipe=recipe)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    before = loss_fn(model, batch).detach()

    value = train_step(model, batch, loss_fn, optimizer)

    assert torch.isfinite(value)
    assert not value.requires_grad
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(gradient.count_nonzero() for gradient in gradients)
    after = loss_fn(model, batch).detach()
    assert not torch.equal(before, after)


class ZeroQuantiles(ICLModel):
    supported_feature_stypes = frozenset({Stype.numerical})
    supported_target_stypes = frozenset({Stype.numerical})
    supports_multi_target = False
    supports_related_tables = False

    @classmethod
    def default_recipe(cls) -> Recipe:
        return Recipe()

    def _forward(
        self,
        x_context: TableTensor | None,
        y_context: TableTensor | None,
        x_query: TableTensor | None,
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        **kwargs: Any,
    ) -> TableTensor:
        assert x_query is not None
        return TableTensor.from_tensor(
            x_query.numerical.new_zeros(x_query.size(0), 999)
        )


def test_regression_loss_normalizes_from_context_only() -> None:
    x = TableTensor.from_tensor(torch.arange(4).float().view(4, 1))
    y = TableTensor.from_tensor(torch.tensor([[1.0], [3.0], [12.0], [22.0]]))
    batch = ICLBatch(x[:2], y[:2], x[2:], y[2:])
    model = ZeroQuantiles().train()

    # Context mean=2, std=1; query targets become 10 and 20. The mean
    # pinball loss of zero quantiles is (10 + 20) / 2 * 0.5.
    actual = loss(model, batch, recipe=Recipe())
    torch.testing.assert_close(actual, torch.tensor(7.5))
    shifted = batch._replace(
        y_context=TableTensor.from_tensor(2 * y[:2].numerical + 50),
        y_query=TableTensor.from_tensor(2 * y[2:].numerical + 50),
    )
    torch.testing.assert_close(loss(model, shifted, recipe=Recipe()), actual)
    torch.testing.assert_close(batch.y_context.numerical, y[:2].numerical)


@pytest.mark.parametrize("task", list(Task))
def test_cli_artifact_loads_in_public_model(
    tmp_path: Path, task: Task
) -> None:
    output = tmp_path / str(task)
    main(
        [
            "--task",
            str(task),
            "--steps",
            "1",
            "--context-size",
            "16",
            "--query-size",
            "8",
            "--device",
            "cpu",
            "--output",
            str(output),
        ]
    )
    checkpoint = torch.load(
        output / "model.pt", map_location="cpu", weights_only=True
    )
    assert checkpoint["step"] == 1
    assert checkpoint["config"]["task"] == task
    model = KumoTabular(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model"])
    batch = sample_batch(RandomPrior(task=task), 16, 8)
    out = model(
        x_context=batch.x_context,
        y_context=batch.y_context,
        x_query=batch.x_query,
        recipe=Recipe(features=[sp.ToNumerical(), sp.Standardize()]),
        num_estimators=1,
    )
    assert out.shape == (1, 8, 2 if task == Task.classification else 999)
    assert torch.isfinite(out.numerical).all()
