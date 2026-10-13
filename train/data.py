# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import NamedTuple, cast

import torch

from sdm import TableTensor
from sdm.prior import Prior


class ICLBatch(NamedTuple):
    """One supervised in-context prediction task.

    Args:
        x_context: Context features of shape ``[R_context, C]``.
        y_context: Context targets of shape ``[R_context, 1]``.
        x_query: Query features of shape ``[R_query, C]``.
        y_query: Query targets of shape ``[R_query, 1]`` used only for loss.
    """

    x_context: TableTensor
    y_context: TableTensor
    x_query: TableTensor
    y_query: TableTensor

    def to(self, device: torch.device | str) -> "ICLBatch":
        """Move the batch's tables to a device.

        Args:
            device: Destination device.
        """
        return ICLBatch(
            *(cast(TableTensor, table.to(device=device)) for table in self)
        )


def sample_batch(
    prior: Prior,
    context_size: int,
    query_size: int,
    *,
    generator: torch.Generator | None = None,
    max_attempts: int = 10,
) -> ICLBatch:
    """Sample and split a task with scorable query targets.

    Classification requires at least two context classes and no missing
    targets or query classes absent from context. Expected rejected draws
    are retried; exhaustion raises ``RuntimeError``.

    Args:
        prior: Constructed prior returning CPU feature and target tables.
        context_size: Number of context rows.
        query_size: Number of query rows.
        generator: CPU pseudorandom generator used for sampling.
        max_attempts: Maximum number of draws before failing.
    """
    if context_size < 1 or query_size < 1:
        raise ValueError("Context and query sizes must be positive")

    for _ in range(max_attempts):
        sample = prior.sample(
            num_rows=context_size + query_size,
            generator=generator,
        )
        if sample is None:
            continue
        x, y = sample
        batch = ICLBatch(
            x_context=x[:context_size],
            y_context=y[:context_size],
            x_query=x[context_size:],
            y_query=y[context_size:],
        )
        if y.categorical.size(-1) > 0:
            classes = batch.y_context.categorical.code.unique()
            if (
                y.categorical.isnan().any()
                or classes.numel() < 2
                or not torch.isin(
                    batch.y_query.categorical.code, classes
                ).all()
            ):
                continue
        return batch

    raise RuntimeError(f"No valid task after {max_attempts} attempts")
