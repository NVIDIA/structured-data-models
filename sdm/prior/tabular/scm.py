# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import TableTensor
from sdm.prior import Prior
from sdm.prior.tabular import DAGSampler, SchemaSampler


class SCMPrior(Prior):
    r"""Distribution over synthetic ``(x, y)`` datasets.

    Chains schema sampling, DAG sampling, propagation, and postprocessing.
    Generation runs on CPU before context/query splitting. Numerical columns
    are clipped and standardized; categorical columns retain integer codes.
    Nonfinite draws and optionally disconnected graphs return ``None``.

    Args:
        schema_sampler: Feature and target schema sampler.
        dag_sampler: Latent DAG sampler.
        drop_disconnected_graphs: Reject graphs whose target is disconnected
            from all input columns.
    """

    def __init__(
        self,
        schema_sampler: SchemaSampler,
        dag_sampler: DAGSampler,
        drop_disconnected_graphs: bool = False,
    ) -> None:
        self.schema_sampler = schema_sampler
        self.dag_sampler = dag_sampler
        self.drop_disconnected_graphs = drop_disconnected_graphs

    @torch.no_grad()
    def sample(  # noqa: D102
        self,
        num_rows: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[TableTensor, TableTensor] | None:
        if device is not None and torch.device(device).type != "cpu":
            raise ValueError("SCMPrior samples on CPU.")

        schema = self.schema_sampler.sample(generator=generator)
        dag = self.dag_sampler.sample(generator=generator)
        dag = dag.with_columns(schema, generator=generator)
        if self.drop_disconnected_graphs and not dag.is_valid():
            return None

        # TODO: Add propagation and feature/target table conversion.
        raise NotImplementedError(
            "SCMPrior propagation and postprocessing are not available yet."
        )
