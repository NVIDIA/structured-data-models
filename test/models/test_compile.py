# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import functools
from collections.abc import Callable
from typing import Literal

import pandas as pd
import pytest
import torch

from sdm import CategoricalTensor, RelatedTables, TableTensor
from sdm.models import (
    CompilationConfig,
    KumoRelational,
    KumoTabular,
    TabFM,
    TabICLv2,
)
from sdm.models.base import ICLModel
from sdm.models.tabfm import model as tabfm_module
from sdm.testing import onlyCUDA, onlyFullTest


def _related_tables(
    prefix: str, rows: tuple[int, ...], columns: int
) -> RelatedTables[TableTensor]:
    # A chain of tables, each linking to random rows of the one before.
    tables = {}
    for i, size in enumerate(rows):
        df = pd.DataFrame(torch.randn(size, columns).numpy())
        df = df.add_prefix(prefix).assign(id=range(size))
        if i > 0:
            df["parent_id"] = torch.randint(rows[i - 1], (size,)).numpy()
        tables[f"{prefix}{i}"] = TableTensor.from_pandas(
            df,
            stypes={c: "id" if c.endswith("id") else "numerical" for c in df},
        )
    return RelatedTables(
        tables=tables,
        relationships=[
            {
                "left_table": f"{prefix}{i}",
                "left_column": "parent_id",
                "right_table": f"{prefix}{i - 1}",
                "right_column": "id",
            }
            for i in range(1, len(rows))
        ],
        task_links=[
            {"task_column": "id", "table": f"{prefix}0", "table_column": "id"}
        ],
    )


# Fits on other rows, columns and estimators per batch, or, for
# KumoRelational, other schemas, rows of the tables, columns and hops:
# (rows, columns, keyword arguments of `fit`).
_TABULAR_FITS = (
    (48, 4, {"num_estimators": 4, "estimator_batch_size": 2}),
    (300, 9, {"num_estimators": 6, "estimator_batch_size": 3}),
    (1000, 30, {"num_estimators": 4, "estimator_batch_size": 4}),
)
_RELATIONAL_FITS = (
    ((40, 120, 15), 2, {"num_hops": 2}),
    ((300, 900), 3, {"num_hops": 1}),
    ((64, 80, 200), 2, {"num_hops": 3}),
)


@onlyCUDA
@onlyFullTest
@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize(
    ("cls", "fits", "graphs"),
    [
        pytest.param(KumoTabular, _TABULAR_FITS, 1, id="KumoTabular"),
        pytest.param(TabICLv2, _TABULAR_FITS, 1, id="TabICLv2"),
        pytest.param(TabFM, _TABULAR_FITS, 1, id="TabFM"),
        pytest.param(KumoRelational, _RELATIONAL_FITS, 3, id="KumoRelational"),
    ],
)
def test_compile_predict_inductor(
    cls: Callable[..., ICLModel],
    fits: tuple,
    graphs: int,
    task: Literal["classification", "regression"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The per-model tests trace compiled predictions on the CPU. This one
    # generates code with the default backend, on CUDA under autocast.
    monkeypatch.setattr(
        tabfm_module,
        "_TabFM",
        functools.partial(
            tabfm_module._TabFM,
            channels=32,
            num_embedding_layers=1,
            num_inducing_points=8,
            num_readout_tokens=2,
            num_icl_layers=2,
        ),
    )
    # Chunks of 256 KiB make KumoRelational embed rows in several chunks.
    monkeypatch.setattr("sdm._memory.chunk_memory_limit", lambda _: 2**18)

    torch.manual_seed(0)
    kwargs = {"size": "small"} if cls is KumoTabular else {}
    model = cls(
        task=task,
        pretrained=False,
        compilation_config=CompilationConfig(),
        **kwargs,
    ).cuda()
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)

    start = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    for prefix, (rows, columns, fit_kwargs) in zip("abc", fits, strict=True):
        related_tables = None
        if cls is KumoRelational:
            related_tables = _related_tables(prefix, rows, columns).cuda()
            rows = rows[0]
            x = TableTensor.from_columns({"id": range(rows)}, {"id": "id"})
        else:
            x = TableTensor(
                numerical=torch.randn(rows, columns),
                categorical=CategoricalTensor.from_tensor(
                    torch.randint(5, (rows, 1))
                ),
            )
        y = TableTensor.from_tensor(
            torch.arange(rows).remainder(3).unsqueeze(-1)
            if task == "classification"
            else torch.randn(rows, 1)
        )
        x, y, context = x.cuda(), y.cuda(), rows - rows // 8

        with torch.autocast("cuda", torch.bfloat16):
            model.fit(x[:context], y[:context], related_tables, **fit_kwargs)
            # Copies predict uncompiled.
            reference = copy.deepcopy(model)
            for query in (x[context:], x[context : context + 1]):
                torch.testing.assert_close(
                    actual=model.predict(query, related_tables).numerical,
                    expected=reference.predict(
                        query, related_tables
                    ).numerical,
                    atol=1e-2,
                    rtol=1e-2,
                )
        # Later fits reuse the graphs of the first.
        unique_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        assert unique_graphs - start == graphs
