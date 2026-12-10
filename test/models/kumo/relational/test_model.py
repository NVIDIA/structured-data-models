# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Literal

import pandas as pd
import pytest
import torch
from torch._dynamo.testing import CompileCounter
from torch._subclasses.schema_check_mode import SchemaCheckMode
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from sdm import (
    CategoricalTensor,
    ColumnarTensor,
    RelatedTables,
    RelationalData,
    Stype,
    TableTensor,
)
from sdm.cache import Cache
from sdm.models import CompilationConfig, ICLModel, KumoRelational
from sdm.models.kumo.relational.graph import HomogeneousGraph
from sdm.models.kumo.relational.invariant_gnn import InvariantGNN
from sdm.models.kumo.relational.model import (
    _KumoRelational,
)
from sdm.models.kumo.relational.task import (
    TaskGraph,
    _call_graphs,
    _GraphReuse,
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
    assert graph.row.equal(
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
def test_graph_edge_order_is_independent_of_join_order(
    relational_data: RelationalData,
    monkeypatch: pytest.MonkeyPatch,
    device: torch.device,
) -> None:
    users = relational_data.tables["users"]
    orders = relational_data.tables["orders"]
    relationship = relational_data.relationships[0]
    left = torch.tensor([2, 0, 3, 2, 0], device=device)
    right = torch.tensor([0, 0, 0, 1, 1], device=device)
    tables = {"users": users, "orders": orders}

    def graph(permutation: torch.Tensor) -> HomogeneousGraph:
        monkeypatch.setattr(
            "sdm.models.kumo.relational.graph.join_index",
            lambda **kwargs: (left[permutation], right[permutation]),
        )
        return HomogeneousGraph.from_tables(
            tables, [relationship, relationship]
        )

    first = graph(torch.arange(left.numel(), device=device))
    second = graph(torch.tensor([4, 2, 3, 0, 1], device=device))
    assert torch.equal(first.row, second.row)
    assert torch.equal(first.col, second.col)
    assert torch.equal(first.colptr, second.colptr)
    assert torch.equal(first.edge_type, second.edge_type)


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
    model = KumoRelational(
        task=task,
        pretrained=False,
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
    )
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)

    # Fits on other schemas, rows, columns and hops share the 3 compiled
    # steps; more than 10 classes run uncompiled.
    fits = (
        # (prefix, rows of the tables, columns, hops, query rows, classes)
        ("a", (40, 120, 15), 2, 2, 2, 3),
        ("b", (55, 160), 3, 1, 11, 3),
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


def test_cpu_graph_observes_shared_key_updates() -> None:
    ids = torch.tensor([4, 8])
    query_ids = ids.clone()
    context_keys = ColumnarTensor((ids,))
    query = TableTensor(
        columns={"id": ("id",)}, id=ColumnarTensor((query_ids,))
    )

    def related(feature: float) -> RelatedTables[TableTensor]:
        return RelatedTables(
            tables={
                "entity": TableTensor(
                    columns={"id": ("id",), "numerical": ("feature",)},
                    id=context_keys,
                    numerical=torch.full((2, 1), feature),
                )
            },
            relationships=[],
            task_links=[
                {"task_column": "id", "table": "entity", "table_column": "id"}
            ],
        )

    token = _call_graphs.set(_GraphReuse())
    try:
        first = TaskGraph._for_input(query, related(1.0), 0)
        second = TaskGraph._for_input(query, related(2.0), 0)
        assert first.graph is not second.graph
        assert torch.equal(
            second.related_tables.tables["entity"].numerical,
            torch.full((2, 1), 2.0),
        )

        ids.copy_(ids.flip(0))
        third = TaskGraph._for_input(query, related(3.0), 0)
        assert torch.equal(third.readout_index, torch.tensor([1, 0]))

        ids.numpy()[:] = [4, 8]
        fourth = TaskGraph._for_input(query, related(4.0), 0)
        assert torch.equal(fourth.readout_index, torch.tensor([0, 1]))

        # A lazy negative view has the same device, pointer and version.
        negative_query = TableTensor(
            columns={"id": ("id",)},
            id=ColumnarTensor((query_ids._neg_view(),)),
        )
        with pytest.raises(RuntimeError, match="negative bit"):
            TaskGraph._for_input(negative_query, related(3.0), 0)
    finally:
        _call_graphs.reset(token)


class _PreDispatchMode(SchemaCheckMode):
    def __init__(self) -> None:
        super().__init__()
        self._dispatch_key = torch._C.DispatchKey.PreDispatch


@pytest.mark.parametrize(
    "kind",
    ["module", "global", "pre", "dispatch", "pre_dispatch", "torch_function"],
)
def test_relational_fit_and_predict_do_not_reuse_graphs_with_callbacks(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = KumoRelational(task="classification", pretrained=False)
    model._cache = Cache(num_batches=2)
    table = TableTensor.from_tensor(torch.ones(2, 1))
    states = []

    def fit(*args: object, **kwargs: object) -> None:
        states.append(_call_graphs.get())

    def predict(*args: object, **kwargs: object) -> TableTensor:
        states.append(_call_graphs.get())
        return table

    monkeypatch.setattr(ICLModel, "fit", fit)
    monkeypatch.setattr(ICLModel, "predict", predict)
    first_child = next(iter(model.models.values()))
    if kind == "module":
        scope = first_child.register_forward_hook(lambda *_: None)
    elif kind == "pre":
        scope = first_child.register_forward_pre_hook(lambda *_: None)
    elif kind == "dispatch":
        scope = TorchDispatchMode()
    elif kind == "pre_dispatch":
        scope = _PreDispatchMode()
    elif kind == "torch_function":
        scope = TorchFunctionMode()
    else:
        scope = torch.nn.modules.module.register_module_forward_hook(
            lambda *_: None
        )
    with scope:
        model.fit(table, table, num_estimators=2)
        model.predict(table)
        assert states == [None, None]
    model.fit(table, table, num_estimators=2)
    model.predict(table)
    assert all(isinstance(state, _GraphReuse) for state in states[2:])
    assert _call_graphs.get() is None


def test_relational_pre_dispatch_guard_is_thread_local() -> None:
    model = KumoRelational(task="classification", pretrained=False)
    tracing = Event()
    checked = Event()

    def trace() -> bool:
        with _PreDispatchMode():
            tracing.set()
            assert checked.wait(timeout=15)
            return model._can_reuse_graphs()

    with ThreadPoolExecutor(max_workers=1) as pool:
        tracer = pool.submit(trace)
        try:
            assert tracing.wait(timeout=15)
            assert model._can_reuse_graphs()
        finally:
            checked.set()
        assert not tracer.result(timeout=15)


@withCUDA
@pytest.mark.parametrize("custom", ["subclass", "forward", "gnn"])
def test_relational_custom_model_keeps_updated_graph_keys(
    custom: str, device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    class CustomRelational(KumoRelational):
        pass

    ids = torch.tensor([0, 1], device=device)
    x = TableTensor(columns={"id": ("id",)}, id=ColumnarTensor((ids.clone(),)))
    tables = RelatedTables(
        tables={
            "entity": TableTensor(
                columns={"id": ("id",)}, id=ColumnarTensor((ids,))
            ),
        },
        relationships=[],
        task_links=[
            {"task_column": "id", "table": "entity", "table_column": "id"}
        ],
    )

    def update_keys() -> None:
        # A custom model can update the keys through another storage view.
        ids.data.copy_(ids.flip(0))

    model_class = CustomRelational if custom == "subclass" else KumoRelational
    model = model_class(task="classification", pretrained=False)
    model._cache = Cache(num_batches=2)
    child = next(iter(model.models.values()))

    class CustomGNN(torch.nn.Module):
        def forward(self, readout_index: torch.Tensor) -> None:
            readout_index.copy_(readout_index.flip(0))

    custom_gnn = CustomGNN()
    if custom == "forward":
        monkeypatch.setattr(child, "forward", update_keys)
    elif custom == "gnn":
        monkeypatch.setattr(child, "gnn", custom_gnn)

    def predict(*args: object, **kwargs: object) -> TableTensor:
        first = TaskGraph._for_input(x, tables, 0)
        assert first.readout_index.tolist() == [0, 1]
        if custom == "forward":
            child()
        elif custom == "gnn":
            custom_gnn(first.readout_index)
        else:
            update_keys()
        second = TaskGraph._for_input(x, tables, 0)
        assert second.readout_index.tolist() == (
            [0, 1] if custom == "gnn" else [1, 0]
        )
        return x

    monkeypatch.setattr(ICLModel, "predict", predict)
    model.predict(x, tables)


@withCUDA
def test_relational_custom_hop_receives_fresh_topology(
    device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = list(range(8))
    x = TableTensor.from_columns({"id": ids}, {"id": "id"}).to(device)
    users = TableTensor.from_columns(
        {"id": ids, "value": ids}, {"id": "id", "value": "numerical"}
    )
    events = TableTensor.from_columns(
        {"user_id": ids, "value": ids},
        {"user_id": "id", "value": "numerical"},
    )
    tables = RelatedTables(
        tables={"users": users, "events": events},
        relationships=[
            {
                "left_table": "events",
                "left_column": "user_id",
                "right_table": "users",
                "right_column": "id",
            }
        ],
        task_links=[
            {"task_column": "id", "table": "users", "table_column": "id"}
        ],
    ).to(device)
    y = TableTensor.from_tensor(
        torch.arange(4, device=device).remainder(2).unsqueeze(-1)
    )
    model = KumoRelational(
        task="classification", pretrained=False, device=device
    )
    model.fit(x[:4], y, tables, num_estimators=2, num_hops=1)
    expected = model.predict(x[4:], tables).numerical
    inner = next(iter(model.models.values()))
    assert isinstance(inner, _KumoRelational)
    original_hop = inner.gnn.hop
    rows: list[torch.Tensor] = []

    def hop(
        x: torch.Tensor,
        row: torch.Tensor,
        colptr: torch.Tensor,
        edge_type: torch.Tensor,
        edge_type_emb: torch.Tensor,
    ) -> torch.Tensor:
        rows.append(row.clone())
        output = original_hop(x, row, colptr, edge_type, edge_type_emb)
        row.copy_(row.roll(1))
        return output

    monkeypatch.setattr(inner.gnn, "hop", hop)
    actual = model.predict(x[4:], tables).numerical
    assert len(rows) == 2
    assert torch.equal(rows[0], rows[1])
    assert torch.equal(actual, expected)


@withCUDA
def test_graph_reuse_skips_overlapping_task_rows(
    device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = TaskGraph._has_disjoint_task_rows
    checks = 0

    def count_checks(graph: TaskGraph) -> bool:
        nonlocal checks
        checks += 1
        return original(graph)

    monkeypatch.setattr(TaskGraph, "_has_disjoint_task_rows", count_checks)
    query_ids = torch.tensor([0, 1], device=device)
    query = TableTensor(
        columns={"id": ("id",)}, id=ColumnarTensor((query_ids,))
    )
    parents = torch.tensor([3, 3], device=device)
    entity = TableTensor(
        columns={"id": ("id", "parent")},
        id=ColumnarTensor((query_ids.clone(), parents)),
    )
    shared = TableTensor(
        columns={"id": ("id",)},
        id=ColumnarTensor((torch.tensor([3, 4], device=device),)),
    )
    tables = RelatedTables(
        tables={"entity": entity, "shared": shared},
        relationships=[
            {
                "left_table": "entity",
                "left_columns": "parent",
                "right_table": "shared",
                "right_columns": "id",
            }
        ],
        task_links=[
            {"task_column": "id", "table": "entity", "table_column": "id"}
        ],
    )
    token = _call_graphs.set(_GraphReuse())
    try:
        first = TaskGraph._for_input(query, tables, 1)
        second = TaskGraph._for_input(query, tables, 1)
        assert not original(first)
        assert first.graph is not second.graph
        assert checks == int(device.type == "cuda")

        parents[1] = 4
        third = TaskGraph._for_input(query, tables, 1)
        fourth = TaskGraph._for_input(query, tables, 1)
        assert original(third)
        assert (third.graph is fourth.graph) == (device.type == "cuda")
        assert checks == 2 * int(device.type == "cuda")
    finally:
        _call_graphs.reset(token)
