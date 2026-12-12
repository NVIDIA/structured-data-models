# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import RelationalData
from sdm.testing import withCUDA


def test_repr(relational_data: RelationalData) -> None:
    description = repr(relational_data)
    assert "RelationalData" in description
    assert "orders.user_id <> users.user_id" in description
    assert "orders.item_id <> items.item_id" in description


@withCUDA
def test_edge_indices(
    relational_data: RelationalData,
    device: torch.device,
) -> None:
    edge_indices = relational_data.edge_indices()

    assert len(edge_indices) == 2
    assert edge_indices[0].equal(
        torch.tensor(
            [[0, 1, 2, 3, 4, 5], [0, 0, 1, 3, 3, 3]],
            device=device,
        )
    )
    assert edge_indices[1].equal(
        torch.tensor(
            [[0, 1, 2, 3, 4, 5], [0, 1, 2, 0, 1, 0]],
            device=device,
        )
    )
