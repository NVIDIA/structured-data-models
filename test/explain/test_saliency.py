# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Literal

import pytest
import torch

import sdm.processing as sp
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
@pytest.mark.parametrize("clipping", [None, "hard", "saturate"])
def test_saliency_explainer(
    signed: bool,
    clipping: Literal["hard", "saturate"] | None,
) -> None:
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
    recipe = Recipe(
        target=sp.Standardize().with_state(mean=10.0, scale=5.0),
        output=None
        if clipping is None
        else sp.Clip(-1.0, 1.0, method=clipping),
    )
    model.fit(x_context, y_context, related_tables, recipe=recipe)
    prediction = model.predict(x_query, related_tables).numerical.clone()

    explainer = SaliencyExplainer(signed)
    assert repr(explainer) == f"SaliencyExplainer(signed={signed})"

    x_attributions, related_attributions = explainer(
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
    torch.testing.assert_close(
        model.predict(x_query, related_tables).numerical, prediction
    )
