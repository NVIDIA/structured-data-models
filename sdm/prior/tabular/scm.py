# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import TableTensor
from sdm.prior.tabular import DAGSampler, SchemaSampler


class SCMPrior:
    """Sample synthetic tables from structural causal models.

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
    def sample(
        self,
        num_rows: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[TableTensor, TableTensor] | None:
        """Sample a synthetic dataset.

        Args:
            num_rows: Number of rows in the dataset.
            generator: Pseudorandom generator.

        Returns:
            Features of shape ``[R, C]`` and targets of shape ``[R, 1]``,
            where ``R`` is the row count and ``C`` is the feature count.
            Classification targets are categorical; regression targets are
            numerical. Return ``None`` for an expected rejected draw.
        """
        schema = self.schema_sampler.sample(generator=generator)
        dag = self.dag_sampler.sample(generator=generator)
        dag = dag.with_columns(schema, generator=generator)

        # TODO: Add propagation and feature/target table conversion.
        raise NotImplementedError(
            "SCMPrior propagation and postprocessing are not available yet."
        )
