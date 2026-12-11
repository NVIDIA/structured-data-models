# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Self

import torch
from torch import Tensor

from sdm import NullableTensor, RelatedTables, Stype, TableTensor
from sdm.models.kumo.relational.graph import HomogeneousGraph
from sdm.relational.join import join_index


@dataclass(frozen=True)
class TaskGraph:  # noqa: D101
    x: TableTensor
    related_tables: RelatedTables[TableTensor]
    graph: HomogeneousGraph
    readout_table: str
    readout_index: Tensor  # Entity-table rows ordered by task row.
    task_row_by_table: dict[str, Tensor]  # Per table task-row assignment.
    num_hops: int

    @classmethod
    def _for_input(
        cls,
        x: TableTensor,
        related_tables: RelatedTables[TableTensor],
        num_hops: int | None,
    ) -> "TaskGraph":
        cache = _call_graphs.get()
        # CPU tensors can share writable storage with NumPy or Arrow.
        if cache is None or not x.is_cuda:
            return cls.from_input(x, related_tables, num_hops)
        signature = _graph_signature(x, related_tables, num_hops)
        if signature is None:
            cache.entry = None
            return cls.from_input(x, related_tables, num_hops)
        if cache.entry is not None and cache.entry[0] == signature:
            if graph := cache.entry[1]:
                return replace(graph, x=x, related_tables=related_tables)
            return cls.from_input(x, related_tables, num_hops)
        cache.entry = None
        result = cls.from_input(x, related_tables, num_hops)
        # Rebuild overlapping graphs but remember the eligibility decision.
        cache.entry = (
            signature,
            result if result._has_disjoint_task_rows() else None,
        )
        return result

    def _has_disjoint_task_rows(self) -> bool:
        if self.num_hops <= 0 or self.readout_index.numel() < 2:
            return True
        # Graphs with overlapping neighborhoods can assign a node to multiple
        # task rows. Keep rebuilding those assignments as in the uncached path.
        task_row = torch.cat(tuple(self.task_row_by_table.values()))
        src = task_row[self.graph.row]
        dst = task_row[self.graph.col]
        return not bool(((src >= 0) & (dst >= 0) & (src != dst)).any())

    @classmethod
    def from_input(  # noqa: D102
        cls,
        x: TableTensor,
        related_tables: RelatedTables[TableTensor],
        num_hops: int | None = None,
    ) -> Self:

        if x.dim() != 2:
            raise ValueError("Tables need to be two-dimensional")

        for table in related_tables.tables.values():
            if table.dim() != 2:
                raise ValueError("Tables need to be two-dimensional")

        if len(related_tables.task_links) != 1:
            raise ValueError(
                f"'KumoRelational' expects exactly one task link to an "
                f"entity table "
                f"(got {len(related_tables.task_links)})"
            )

        graph = HomogeneousGraph.from_tables(
            tables=related_tables.tables,
            relationships=related_tables.relationships,
        )
        readout_table = related_tables.task_links[0].table
        readout_offset = graph.start_node_offsets[readout_table]

        # Map each task row to exactly one entity-table row:
        task_index, readout_index = join_index(
            left_table=x,
            right_table=related_tables.tables[readout_table],
            left_keys=related_tables.task_links[0].task_columns,
            right_keys=related_tables.task_links[0].table_columns,
            how="inner",
        )
        task_index, perm = task_index.sort()
        readout_index = readout_index[perm]
        global_readout_index = readout_index + readout_offset

        arange = torch.arange(
            x.size(-2),
            dtype=task_index.dtype,
            device=task_index.device,
        )
        if (
            not task_index.equal(arange)
            or readout_index.unique().numel() != readout_index.numel()
        ):
            raise ValueError(
                f"Expected each task row to match exactly one distinct row in "
                f"{readout_table!r}"
            )

        task_row = readout_index.new_full((graph.num_nodes,), fill_value=-1)
        task_row[global_readout_index] = task_index
        frontier = torch.zeros_like(task_row, dtype=torch.bool)
        frontier[global_readout_index] = True

        # Propagate task assignment along graph edges.
        # NOTE This assumes neighborhoods do not overlap.
        propagated_hops = 0
        while True:
            if num_hops is not None and propagated_hops >= num_hops:
                break
            mask = frontier[graph.row] & (task_row[graph.col] < 0)
            row = graph.row[mask]
            if row.numel() == 0:
                break
            col = graph.col[mask]

            task_row[col] = task_row[row]
            frontier.fill_(False)
            frontier[col] = True
            propagated_hops += 1

        return cls(
            x=x,
            related_tables=related_tables,
            graph=graph,
            readout_table=readout_table,
            readout_index=readout_index,
            task_row_by_table={
                table_name: task_row[graph.node_slice(table_name)]
                for table_name in related_tables.tables
            },
            num_hops=propagated_hops if num_hops is None else num_hops,
        )


@dataclass
class _GraphReuse:
    entry: tuple[tuple[object, ...], TaskGraph | None] | None = None


_call_graphs: ContextVar[_GraphReuse | None] = ContextVar(
    "kumo_relational_call_graphs", default=None
)


def _graph_signature(
    x: TableTensor,
    related_tables: RelatedTables[TableTensor],
    num_hops: int | None,
) -> tuple[object, ...] | None:
    tables = related_tables.tables
    needed = {name: set() for name in tables}
    for rel in related_tables.relationships:
        if rel.left_table in tables and rel.right_table in tables:
            needed[rel.left_table].update(rel.left_columns)
            needed[rel.right_table].update(rel.right_columns)
    if len(related_tables.task_links) != 1:
        return None
    (link,) = related_tables.task_links
    if link.table not in tables:
        return None
    needed[link.table].update(link.table_columns)
    signature: list[object] = [
        num_hops,
        related_tables.relationships,
        related_tables.task_links,
    ]
    for table, keys in [
        (x, link.task_columns),
        *((table, sorted(needed[name])) for name, table in tables.items()),
    ]:
        if table.dim() != 2:
            return None
        signature.append((table.device, table.size(0)))
        id_columns = dict(
            zip(
                table.columns.get(Stype.id, ()), table.id._columns, strict=True
            )
        )
        for name in keys:
            column = id_columns.get(name)
            if column is None:
                return None
            parts = (
                (column.data, column.valid)
                if isinstance(column, NullableTensor)
                else (column,)
            )
            for part in parts:
                if (
                    type(part) is not Tensor
                    or part.is_inference()
                    or part.is_conj()
                    or part.is_neg()
                    # External storage can change without a version bump.
                    or not part.untyped_storage().resizable()
                ):
                    return None
                # The cached TaskGraph keeps its inputs alive until the call
                # returns, so another allocation cannot reuse these addresses.
                signature.append(
                    (
                        part.dtype,
                        part.data_ptr(),
                        part.stride(),
                        part._version,
                    )
                )
    signature.append(tuple(tables))
    return tuple(signature)
