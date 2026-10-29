# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import torch
from torch import Tensor

from sdm import CategoricalTensor, TableTensor, Task
from sdm.prior import HP, Correlated, CorrelatedContext, LogUniform
from sdm.prior.tabular import DAGSampler, SchemaSampler
from sdm.prior.tabular.converter import (
    CategoricalConverter,
    NumericalConverter,
)
from sdm.prior.tabular.functions import ParentMerger, RandomFunction
from sdm.prior.tabular.root import RootSampler
from sdm.prior.tabular.util import random_importance


class SCMPrior:
    """Sample synthetic tables from structural causal models.

    Args:
        schema_sampler: Feature and target schema sampler.
        dag_sampler: Latent DAG sampler.
        latent_channels: Fixed or sampled number of channels per node that
            no column reads.
        root_sampler: Sampler for root values.
        random_fn: Random function computing node values from root or parent
            values.
        parent_merger: Merger computing node values from two or more parents.
        numerical_converter: Converter from column slices to numerical column
            values.
        categorical_converter: Converter from column slices to category
            indices.
    """

    def __init__(
        self,
        schema_sampler: SchemaSampler,
        dag_sampler: DAGSampler,
        latent_channels: HP[int] | int,
        root_sampler: RootSampler,
        random_fn: RandomFunction,
        parent_merger: ParentMerger,
        numerical_converter: NumericalConverter,
        categorical_converter: CategoricalConverter,
    ) -> None:
        self.schema_sampler = schema_sampler
        self.dag_sampler = dag_sampler
        self.latent_channels = HP.from_value(latent_channels)
        self.root_sampler = root_sampler
        self.random_fn = random_fn
        self.parent_merger = parent_merger
        self.numerical_converter = numerical_converter
        self.categorical_converter = categorical_converter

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

        # Propagate node values through the DAG.
        with CorrelatedContext(generator=generator):
            # Sample the latent channel count for each node.
            node_channels = self.latent_channels.sample_batch(
                size=dag.num_nodes,
                generator=generator,
            ).tolist()

            column_nodes = [
                cast(int, dag.target_node),
                *cast(Tensor, dag.input_nodes).tolist(),
            ]
            column_dims = [schema.target_dim, *schema.column_dims]

            numerical_columns = [
                i for i, dim in enumerate(column_dims) if dim == 1
            ]
            feature_dims = column_dims.copy()
            if numerical_columns:
                sampled_dims = self.numerical_converter.sample_num_channels(
                    num_columns=len(numerical_columns),
                    generator=generator,
                ).tolist()
                for column, dim in zip(numerical_columns, sampled_dims):
                    feature_dims[column] = dim

            column_offset: list[int] = []
            for i, dim in zip(column_nodes, feature_dims):
                column_offset.append(node_channels[i])
                node_channels[i] += dim

            # Group column indices by node:
            columns_per_node: list[list[int]] = [
                [] for _ in range(dag.num_nodes)
            ]
            for i, node in enumerate(column_nodes):
                columns_per_node[node].append(i)

            node_values: list[Tensor | None] = [None] * dag.num_nodes
            column_values: list[Tensor | None] = [None] * len(column_nodes)
            node_scale = Correlated(LogUniform(0.1, 10.0))

            for i in dag.pruned_topological_order.tolist():
                parents = dag.parents(i).tolist()
                if len(parents) == 0:
                    x = self.root_sampler.sample(
                        num_rows=num_rows,
                        channels=node_channels[i],
                        generator=generator,
                    )
                    x = self.random_fn.forward(
                        x=x,
                        out_channels=node_channels[i],
                        generator=generator,
                    )
                elif len(parents) == 1:
                    x = self.random_fn.forward(
                        x=node_values[parents[0]],
                        out_channels=node_channels[i],
                        generator=generator,
                    )
                else:
                    x = self.parent_merger.forward(
                        parent_values=[node_values[j] for j in parents],
                        random_fn=self.random_fn,
                        out_channels=node_channels[i],
                        generator=generator,
                    )

                # Standardize channels and sample their importance.
                std, mean = torch.std_mean(
                    x, dim=-2, keepdim=True, correction=0
                )
                x = (x - mean) / (std + 1e-4)
                weights = random_importance(
                    size=(x.size(-1),),
                    dtype=x.dtype,
                    generator=generator,
                )
                x = x * weights

                # Normalize by the RMS row norm to control scale.
                rms_norm = (
                    x.square()
                    .sum(dim=-1, keepdim=True)
                    .mean(dim=-2, keepdim=True)
                )
                x = x / (rms_norm.sqrt() + 1e-8)

                num_cols = [
                    c for c in columns_per_node[i] if column_dims[c] == 1
                ]
                cat_cols = [
                    c for c in columns_per_node[i] if column_dims[c] > 1
                ]

                for columns, converter in (
                    (num_cols, self.numerical_converter),
                    (cat_cols, self.categorical_converter),
                ):
                    if not columns:
                        continue

                    slices = [
                        x[
                            ...,
                            column_offset[c] : column_offset[c]
                            + feature_dims[c],
                        ].T.unsqueeze(1)
                        for c in columns
                    ]  # each: [channels, 1, num_rows]
                    values, child_slices = converter.forward(
                        slices=torch.nested.as_nested_tensor(
                            slices, layout=torch.jagged
                        ),
                        generator=generator,
                    )

                    # Store columns and update slices read by child nodes.
                    for c, value, column in zip(
                        columns, values, child_slices.unbind()
                    ):
                        column_values[c] = value.squeeze(0)
                        start = column_offset[c]
                        x[..., start : start + feature_dims[c]] = (
                            column.squeeze(1).T
                        )

                scale = node_scale.sample(generator=generator)
                node_values[i] = x * scale

            x = torch.stack(
                tensors=[
                    c.to(torch.get_default_dtype())
                    for c in column_values[1:]
                    if c is not None
                ],
                dim=-1,
            )  # [num_rows, num_columns]

            y = column_values[0]
            assert y is not None

        # TODO: Apply column postprocessing before table construction.
        y = y.unsqueeze(-1)
        if not (x.isfinite().all() & y.isfinite().all()):
            return None

        numerical = [i for i, dim in enumerate(schema.column_dims) if dim == 1]
        categorical = [
            i for i, dim in enumerate(schema.column_dims) if dim > 1
        ]
        features = TableTensor(
            columns={
                "numerical": tuple(f"x_{i}" for i in numerical),
                "categorical": tuple(f"x_{i}" for i in categorical),
            },
            numerical=x[:, numerical],
            categorical=CategoricalTensor(
                code=x[:, categorical].long(),
                categories=tuple(
                    torch.arange(schema.column_dims[i], device="cpu")
                    for i in categorical
                ),
            ),
        )
        if schema.task_type == Task.regression:
            target = TableTensor(
                columns={"numerical": ("target",)}, numerical=y
            )
        else:
            target = TableTensor(
                columns={"categorical": ("target",)},
                categorical=CategoricalTensor(
                    code=y,
                    categories=(
                        torch.arange(schema.target_dim, device="cpu"),
                    ),
                ),
            )
        return features, target
