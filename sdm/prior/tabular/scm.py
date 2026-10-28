# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import TableTensor
from sdm.prior import Prior
from sdm.prior.tabular import DAGSampler, SchemaSampler


class SCMPrior(Prior):
    """Sample synthetic tables from structural causal models.

    Sample feature and target schemas and latent graphs, propagate random
    mechanisms, and decode numerical and categorical columns. Generation runs
    on CPU before context/query splitting. Numerical features and regression
    targets are clipped and standardized; classification labels are shuffled.
    Nonfinite draws return ``None``. Disconnected graphs are retained.

    Args:
        schema_sampler: Feature and target schema sampler.
        dag_sampler: Latent DAG sampler.
    """

    def __init__(
        self,
        schema_sampler: SchemaSampler,
        dag_sampler: DAGSampler,
    ) -> None:
        self.schema_sampler = schema_sampler
        self.dag_sampler = dag_sampler

    @torch.no_grad()
    def sample(  # noqa: D102
        self,
        num_rows: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[TableTensor, TableTensor] | None:
        schema = self.schema_sampler.sample(generator=generator)
        dag = self.dag_sampler.sample(generator=generator)
        dag = dag.with_columns(schema, generator=generator)

        # TODO: Add propagation and feature/target table conversion.
        raise NotImplementedError(
            "SCMPrior propagation and postprocessing are not available yet."
        )
