# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest
import torch

from sdm import Recipe, RelatedTables, Stype, TableTensor
from sdm.cache import Cache
from sdm.explain import SaliencyExplainer
from sdm.models import ICLModel


class _LinearModel(ICLModel):
    supported_feature_stypes = frozenset({Stype.numerical})
    supported_target_stypes = frozenset({Stype.numerical})
    supports_multi_target = False
    supports_context_only_columns = False
    supports_related_tables = True

    def __init__(self) -> None:
        super().__init__(task=None)
        self.eval()

    def _forward(
        self,
        x_context: TableTensor | None,
        y_context: TableTensor | None,
        x_query: TableTensor | None,
        x_context_only: TableTensor | None,
        related_context_tables: RelatedTables | None,
        related_query_tables: RelatedTables | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        **kwargs: Any,
    ) -> TableTensor:
        table = x_context if x_query is None else x_query
        assert table is not None
        numerical = 2.0 * table.numerical
        if related_query_tables is not None:
            numerical = (
                numerical
                + 3.0 * related_query_tables.tables["related"].numerical
            )
        return table.replace_blocks(numerical=numerical)

    def default_recipe(self) -> Recipe:
        return Recipe()


@pytest.mark.parametrize("signed", [False, True])
def test_saliency_explainer(signed: bool) -> None:
    model = _LinearModel()
    x_context = torch.zeros(1, 2)
    y_context = torch.zeros(1, 1)
    x_query = torch.ones(1, 2)
    related_tables = RelatedTables(
        tables={
            "related": TableTensor(numerical=torch.ones(1, 2)),
            "unused": TableTensor(numerical=torch.ones(1, 2)),
        },
        relationships=(
            {
                "left_table": "related",
                "left_column": "0",
                "right_table": "unused",
                "right_column": "0",
            },
        ),
        task_links=(
            {"task_column": "0", "table": "related", "table_column": "0"},
        ),
    )
    model.fit(x_context, y_context, related_tables)

    explainer = SaliencyExplainer(signed)
    x_attributions, related_attributions = explainer.explain(
        model, x_query, related_tables, output="0"
    )

    torch.testing.assert_close(
        x_attributions.numerical, torch.tensor([[2.0, 0.0]])
    )
    assert related_attributions is not None
    torch.testing.assert_close(
        related_attributions.tables["related"].numerical,
        torch.tensor([[3.0, 0.0]]),
    )
    torch.testing.assert_close(
        related_attributions.tables["unused"].numerical,
        torch.zeros(1, 2),
    )


def test_repr() -> None:
    assert (
        repr(SaliencyExplainer(signed=True))
        == "SaliencyExplainer(signed=True)"
    )
