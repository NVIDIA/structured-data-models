# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import torch

from sdm import EnsembleTable, Stype
from sdm.processing import EnsembleProcessor


class DropHighCardinalityColumns(EnsembleProcessor):
    """Drop categorical columns with at least ``threshold`` distinct values.

    Args:
        threshold: The minimum distinct-value count for dropping a column.
    """

    handles_stypes = (Stype.categorical,)
    requires_fit = True

    def __init__(self, threshold: int) -> None:
        super().__init__()
        self.threshold = threshold
        self._columns: tuple[tuple[tuple[str, ...], ...], ...] = ()

    def get_extra_state(self) -> tuple[tuple[tuple[str, ...], ...], ...]:
        r""":meta private:"""  # noqa: D415
        return self._columns

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        self._columns = cast(tuple[tuple[tuple[str, ...], ...], ...], state)

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        columns = []
        for group in ensemble_table._iter_groups():
            assert group.dim() == 3 or not group.categorical_columns
            code, _ = group.categorical.code.sort(dim=-2)
            mask = (code.diff(dim=-2) != 0) & (code[..., 1:, :] >= 0)
            count = mask.sum(dim=-2) + (code[..., 0, :] >= 0)
            names = tuple(
                tuple(
                    name
                    for i, name in enumerate(group.categorical_columns)
                    if mask[i]
                )
                for mask in (count >= self.threshold).tolist()
            )
            columns.append(names)
        self._columns = tuple(columns)

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        tables = []
        offsets = []
        for group, grouped_columns in zip(
            ensemble_table._iter_groups(),
            self._columns,
        ):
            offsets.append(len(tables))
            for i, columns in enumerate(grouped_columns):
                tables.append(group[i].drop_columns(columns))

        return ensemble_table.replace_tables(
            tables=tables,
            member_table_ids=[
                offsets[group_id] + pos
                for group_id, pos in ensemble_table._locations
            ],
        )

    def __repr__(self, *, indent: int = 0) -> str:
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"threshold={self.threshold})"
        )
