# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import Tensor

from sdm import EnsembleTable, Stype, TableTensor
from sdm.processing.execution import _to_ensemble_table

if TYPE_CHECKING:
    from sdm.models.kumo.tabular.prepared import PreparedInputs


def split_inputs(
    prepared: PreparedInputs,
    x: Tensor | TableTensor | None,
    num_estimators: int | None,
    *,
    fitting: bool,
) -> EnsembleTable:
    """Scatter complete source-host columns to preprocessing workers."""

    def split_source() -> list[EnsembleTable]:
        assert isinstance(x, (Tensor, TableTensor))
        if x.device.type != "cpu":
            raise ValueError(
                "Raw distributed inputs must be on the source host"
            )
        table = x if isinstance(x, TableTensor) else TableTensor.from_tensor(x)
        if table.active_stypes - {Stype.numerical, Stype.categorical}:
            raise ValueError(
                "Sharded preprocessing supports numerical "
                "and categorical features"
            )
        if fitting:
            prepared.raw_schema = table.schema
            prepared.raw_columns = dict(table.columns)
        elif table.schema != prepared.raw_schema:
            raise ValueError(
                "Expected context and query features to share the same schema"
            )
        ensemble = _to_ensemble_table(table, num_estimators)
        parts = []
        for rank in range(prepared.partition.world_size):
            names = []
            for stype in (Stype.numerical, Stype.categorical):
                columns = table.columns[stype]
                start, end = prepared.partition.bounds(
                    len(columns), rank, prepared.partition.world_size
                )
                names.extend(columns[start:end])
            parts.append(
                ensemble.replace_groups(
                    [
                        cast(TableTensor, group.select_columns(names).clone())
                        for group in ensemble._iter_groups()
                    ]
                )
            )
        return parts

    parts = prepared.source_result(split_source)
    return cast(EnsembleTable, prepared.scatter(parts))
