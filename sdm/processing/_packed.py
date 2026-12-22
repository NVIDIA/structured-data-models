# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay the fitted feature tree on [member, row, column] tensors."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch
from torch import Tensor

from sdm import EnsembleTable, TableTensor
from sdm.processing import EnsembleProcessor


def _run_features(
    features: EnsembleProcessor, x: Tensor, state: Any
) -> Tensor:
    return features._transform_values(x, state)


Transform = Callable[[EnsembleProcessor, Tensor, Any], Tensor]


def compile_query(**kwargs: Any) -> Transform:
    kwargs.update(dynamic=True, fullgraph=False)
    return torch.compile(_run_features, **kwargs)


class PackedQuery(NamedTuple):
    columns: tuple[str, ...]
    members: int
    state: Any

    @classmethod
    def from_fit(
        cls,
        features: EnsembleProcessor,
        inputs: EnsembleTable,
        outputs: EnsembleTable,
    ) -> PackedQuery | None:
        if inputs._locations != ((0, 0),) * len(inputs):
            return None
        table = inputs[0]
        if (
            table.dim() != 2
            or not table.size(-1)
            or table.size(-1) != table.numerical.size(-1)
        ):
            return None
        if (
            len(
                {
                    (group.size(-1), group.numerical.dtype)
                    for group in outputs._iter_groups()
                }
            )
            != 1
        ):
            return None
        state = features._pack_query(table.device)
        if state is None:
            return None
        return cls(table.numerical_columns, len(inputs), state)

    def accepts(self, table: TableTensor) -> bool:
        return (
            table.size(-1) == len(self.columns)
            and table.numerical_columns == self.columns
        )

    def transform(
        self,
        features: EnsembleProcessor,
        table: TableTensor,
        run: Transform | None,
    ) -> Tensor:
        x = table.numerical.unsqueeze(0)
        if run is not None and x.size(1) > 1:
            # Avoid tying row count to an initially equal feature width.
            torch._dynamo.mark_dynamic(x, 1)
        values = (run or _run_features)(features, x, self.state)
        return values.expand(self.members, -1, -1)
