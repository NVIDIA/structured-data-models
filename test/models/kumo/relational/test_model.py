# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from typing import Literal, cast

import pandas as pd
import pytest
import torch
from torch._dynamo.testing import CompileCounter

import sdm
from sdm import (
    CategoricalTensor,
    ColumnarTensor,
    EnsembleTable,
    RelatedTables,
    RelationalData,
    Stype,
    TableTensor,
)
from sdm.cache import Cache
from sdm.models import KumoRelational
from sdm.models.kumo.relational.graph import HomogeneousGraph
from sdm.models.kumo.relational.invariant_gnn import InvariantGNN
from sdm.models.kumo.relational.model import (
    _KumoRelational,
)
from sdm.testing import withCUDA


@withCUDA
def test_invariant_gnn(
    relational_data: RelationalData,
    device: torch.device,
) -> None:
    related_tables = RelatedTables(
        tables={
            "users": relational_data.tables["users"],
            "orders": relational_data.tables["orders"],
        },
        relationships=relational_data.relationships[:1],
        task_links=[],
    )

    graph = HomogeneousGraph.from_tables(
        tables=related_tables.tables,
        relationships=related_tables.relationships,
    )
    assert graph.col.equal(
        torch.tensor([0, 0, 1, 3, 3, 3, 4, 5, 6, 7, 8, 9], device=device)
    )
    assert graph.colptr.equal(
        torch.tensor([0, 2, 3, 3, 6, 7, 8, 9, 10, 11, 12], device=device)
    )
    # Make `row` deterministic within local neighborhoods:
    row, perm = graph.row.sort()
    row = row[graph.col[perm].argsort(stable=True)]
    assert row.equal(
        torch.tensor([4, 5, 6, 7, 8, 9, 0, 0, 1, 3, 3, 3], device=device)
    )
    assert graph.edge_type.equal(
        torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], device=device)
    )
    assert graph.num_edge_types == 2
    assert graph.start_node_offsets == {"users": 0, "orders": 4}
    assert graph.end_node_offsets == {"users": 4, "orders": 10}

    model = InvariantGNN(channels=8, device=device)
    out = model(
        x=torch.randn(10, 8, device=device),
        graph=graph,
        readout_table="users",
        readout_index=torch.arange(4, device=device),
        num_hops=2,
    )
    assert out.size() == (4, 8)
    assert out.device == device
    assert not out.isnan().any()


@withCUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_invariant_gnn_autocast(
    relational_data: RelationalData,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    # Float32 parameters under autocast, as in the RelBench example.
    related_tables = RelatedTables(
        tables={
            "users": relational_data.tables["users"],
            "orders": relational_data.tables["orders"],
        },
        relationships=relational_data.relationships[:1],
        task_links=[],
    )
    graph = HomogeneousGraph.from_tables(
        tables=related_tables.tables,
        relationships=related_tables.relationships,
    )
    model = InvariantGNN(channels=8, device=device)

    with torch.inference_mode(), torch.autocast(device.type, dtype):
        out = model(
            x=torch.randn(10, 8, device=device),
            graph=graph,
            readout_table="users",
            readout_index=torch.arange(4, device=device),
            num_hops=2,
        )

    assert out.size() == (4, 8)
    assert out.device == device
    assert not out.isnan().any()


@withCUDA
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.float32, torch.float64],
)
def test_invariant_gnn_cache(
    relational_data: RelationalData,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    related_tables = RelatedTables(
        tables={
            "users": relational_data.tables["users"],
            "orders": relational_data.tables["orders"],
        },
        relationships=relational_data.relationships[:1],
        task_links=[],
    )
    graph = HomogeneousGraph.from_tables(
        tables=related_tables.tables,
        relationships=related_tables.relationships,
    )
    model = InvariantGNN(channels=8, device=device, dtype=dtype)
    x = torch.randn(10, 8, device=device, dtype=dtype)
    readout_index = torch.arange(4, device=device)

    with torch.inference_mode():
        expected = model(
            x=x,
            graph=graph,
            readout_table="users",
            readout_index=readout_index,
            num_hops=2,
            generator=torch.Generator(device=device).manual_seed(0),
        )
        cache = Cache()
        recorded = model(
            x=x,
            graph=graph,
            readout_table="users",
            readout_index=readout_index,
            num_hops=2,
            cache=cache,
            generator=torch.Generator(device=device).manual_seed(0),
        )
        replayed = model(
            x=x,
            graph=graph,
            readout_table="users",
            readout_index=readout_index,
            num_hops=2,
            cache=cache.freeze(),
        )

    torch.testing.assert_close(recorded, expected)
    torch.testing.assert_close(replayed, expected)


@withCUDA
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_forward(
    relational_data: RelationalData,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    model = KumoRelational(pretrained=False, device=device)
    if device.type == "cpu":
        assert repr(model) == "KumoRelational()"
    else:
        assert repr(model) == "KumoRelational(device=cuda:0)"

    related_tables = RelatedTables(
        tables=relational_data.tables,
        relationships=relational_data.relationships,
        task_links=[
            {
                "task_column": "user_id",
                "table": "users",
                "table_column": "user_id",
            }
        ],
    )

    x = TableTensor.from_pandas(
        df=pd.DataFrame(
            {
                "user_id": [0, 1, 2, 3],
                "timestamp": pd.to_datetime(
                    ["2024-01-03", "2024-01-04", None, "2024-01-06"]
                ),
            }
        ),
        stypes={"user_id": "id", "timestamp": "datetime"},
        device=device,
    )

    if dtype.is_floating_point:
        y = TableTensor(
            numerical=torch.randn(4, 1, device=device),
        )
    else:
        y = TableTensor(
            categorical=CategoricalTensor(
                code=torch.randint(0, 2, size=(4, 1), device=device),
                categories=(torch.tensor([False, True], device=device),),
            ),
        )

    torch.manual_seed(1)
    out = model(
        x_context=x,
        y_context=y,
        x_query=x,
        related_context_tables=related_tables,
        related_query_tables=related_tables,
        num_hops=2,
    )

    assert out.size(-2) == 4
    assert out.dtype == x.dtype
    assert out.device == x.device
    assert torch.is_inference(out)
    if dtype.is_floating_point:
        assert (out.numerical.diff(dim=-1) >= 0).all()

    assert (
        model(
            x_context=x,
            y_context=y,
            x_query=x,
            related_context_tables=related_tables,
            related_query_tables=related_tables,
            num_hops=0,
        ).size()
        == out.size()
    )

    torch.manual_seed(1)
    model.fit(x, y, related_tables)
    assert model.predict(
        x=x,
        related_tables=RelatedTables(
            tables=dict(reversed(list(related_tables.tables.items()))),
            relationships=related_tables.relationships[::-1],
            task_links=related_tables.task_links[::-1],
        ),
    ).allclose(out, atol=1e-4, rtol=1e-4)
    model.clear()


@withCUDA
def test_many_classes_forward_and_cache(
    relational_data: RelationalData,
    device: torch.device,
) -> None:
    num_classes = 3
    ids = torch.arange(4, device=device)
    classes = torch.arange(num_classes, device=device)
    task = TableTensor(
        columns={Stype.id: ("user_id",)},
        id=ColumnarTensor((ids,)),
    )
    target = TableTensor(
        categorical=CategoricalTensor(
            code=ids.remainder(num_classes).to(torch.int32).unsqueeze(-1),
            categories=(classes,),
        ),
    )
    related_tables = RelatedTables(
        tables=relational_data.tables,
        relationships=relational_data.relationships,
        task_links=[
            {
                "task_column": "user_id",
                "table": "users",
                "table_column": "user_id",
            }
        ],
    )
    model = _KumoRelational(
        num_classes=2,
        num_quantiles=0,
        channels=4,
        num_embedding_layers=1,
        num_embedding_heads=2,
        num_inducing_points=2,
        group_size=2,
        num_readout_tokens=2,
        num_icl_layers=1,
        num_icl_heads=2,
        norm_bias=True,
        device=device,
    )

    expected = model(
        x_context=task,
        y_context=target,
        x_query=task[:2],
        related_context_tables=related_tables,
        related_query_tables=related_tables,
        num_hops=0,
    )
    assert expected.size() == (2, num_classes)
    probabilities = expected.div(0.9).exp()
    torch.testing.assert_close(
        probabilities.sum(dim=-1),
        expected.new_ones(2),
    )

    cache = Cache(classes=classes)
    recorded = model(
        x_context=task,
        y_context=target,
        x_query=None,
        related_context_tables=related_tables,
        related_query_tables=None,
        cache=cache,
        num_hops=0,
    )
    assert recorded.size() == (0, num_classes)

    predicted = model(
        x_context=None,
        y_context=None,
        x_query=task[:2],
        related_context_tables=None,
        related_query_tables=related_tables,
        cache=cache.freeze(),
    )
    torch.testing.assert_close(predicted, expected)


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


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_compile_predict(
    task: Literal["classification", "regression"],
) -> None:
    torch.manual_seed(0)
    counter = CompileCounter()
    model = KumoRelational(task=task, pretrained=False)
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    model = sdm.compile(model, backend=counter, fullgraph=True)

    # Fits on other schemas, rows (including a 1-row table), columns and hops
    # share the 3 compiled steps; more than 10 classes run uncompiled.
    fits = (
        # (prefix, rows of the tables, columns, hops, query rows, classes)
        ("a", (40, 120, 1), 2, 2, 2, 3),
        ("b", (55, 160), 3, 1, 1, 3),
        ("c", (36, 80), 2, 3, 1, 12),
    )
    for prefix, rows, columns, hops, query, classes in fits:
        related_tables = _related_tables(prefix, rows, columns)
        x = TableTensor.from_columns({"id": range(rows[0])}, {"id": "id"})
        y = TableTensor.from_tensor(
            torch.arange(rows[0]).remainder(classes).unsqueeze(-1)
            if task == "classification"
            else torch.randn(rows[0], 1)
        )
        context = rows[0] - query
        model.fit(x[:context], y[:context], related_tables, num_hops=hops)
        # Copies predict uncompiled.
        reference = copy.deepcopy(model)
        torch.testing.assert_close(
            actual=model.predict(x[context:], related_tables).numerical,
            expected=reference.predict(x[context:], related_tables).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
        assert reference._compiled_models is None
    assert counter.frame_count == 3


@pytest.mark.usefixtures("compilation")
def test_compile_predict_mark_dynamic(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force multi-chunk `row_embedding` on CPU to exercise chunking, 1-row
    # chunk tails (101 -> 50 + 50 + 1), and 1-row tables.
    monkeypatch.setattr(
        "sdm.models.kumo.relational.model.split_size",
        lambda num_items, item_bytes, device: min(num_items, 50),
    )
    counter = CompileCounter()
    model = KumoRelational(task="regression", pretrained=False)
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    model = sdm.compile(model, dynamic=False, backend=counter, fullgraph=True)

    for prefix, rows, columns, hops, query in (
        ("a", (40, 121, 1), 2, 2, 3),
        ("b", (55, 101, 15), 3, 1, 1),
    ):
        base_related = _related_tables(prefix, rows, columns)
        first_name, first_table = next(iter(base_related.tables.items()))
        group = cast(TableTensor, first_table.unsqueeze(0))
        # Make the `EnsembleTable` group the sole source of `"columns"`,
        # `x_context.id` the sole source of context `"rows"`, and `x_query` the
        # sole source of query `"rows"`.
        torch._dynamo.mark_dynamic(group, 2)
        related_tables = RelatedTables(
            tables={
                **base_related.tables,
                first_name: EnsembleTable(
                    groups=(group,),
                    locations=((0, 0),),
                ),
            },
            relationships=base_related.relationships,
            task_links=base_related.task_links,
        )
        x = TableTensor.from_columns({"id": range(rows[0])}, {"id": "id"})
        y = TableTensor.from_tensor(torch.randn(rows[0], 1))
        context = rows[0] - query
        x_context, x_query = x[:context], x[context:]
        torch._dynamo.mark_dynamic(x_context.id._columns[0], 0)
        model.fit(x_context, y[:context], related_tables, num_hops=hops)

        torch._dynamo.mark_dynamic(x_query, 0)
        reference = copy.deepcopy(model)
        torch.testing.assert_close(
            actual=model.predict(x_query, related_tables).numerical,
            expected=reference.predict(x_query, related_tables).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert counter.frame_count == 3

    # Under `dynamic=False`, a schema with a different number of relationships
    # compiles a new static edge-type `hop` graph, and a 1-row memory limit
    # skips single-row padding without breaking parity.
    monkeypatch.setattr(
        "sdm.models.kumo.relational.model.split_size",
        lambda num_items, item_bytes, device: 1,
    )
    small_related = _related_tables("c", (12, 8), 2)
    for table in small_related.tables.values():
        torch._dynamo.mark_dynamic(table, 0)
        torch._dynamo.mark_dynamic(table, 1)
    x = TableTensor.from_columns({"id": range(12)}, {"id": "id"})
    y = TableTensor.from_tensor(torch.randn(12, 1))
    x_context, x_query = x[:10], x[10:]
    torch._dynamo.mark_dynamic(x_context, 0)
    torch._dynamo.mark_dynamic(x_context, 1)
    model.fit(x_context, y[:10], small_related, num_hops=1)
    torch._dynamo.mark_dynamic(x_query, 0)
    reference = copy.deepcopy(model)
    torch.testing.assert_close(
        actual=model.predict(x_query, small_related).numerical,
        expected=reference.predict(x_query, small_related).numerical,
        atol=1e-4,
        rtol=1e-4,
    )
    # One new `row_embedding` (unpadded 1-row chunks) + one new `hop` (2 edge
    # types instead of 4); `icl_block` reuses its graph.
    assert counter.frame_count == 5
