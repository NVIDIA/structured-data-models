# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sdm import Task
from sdm.prior import (
    Correlated,
    LogUniform,
    LogUniformInt,
    Uniform,
    UniformInt,
)
from sdm.prior.tabular import RandomCauchyDAGSampler, SchemaSampler, SCMPrior
from sdm.prior.tabular.converter import (
    DistributionalMixtureConverter,
    MixtureConverter,
    NearestNeighborConverter,
    SoftmaxCategoricalConverter,
)
from sdm.prior.tabular.functions import (
    ConcatParentMerger,
    MixtureFunction,
    RandomDiscretization,
    RandomLinear,
    RandomNN,
    RandomQuadratic,
)
from sdm.prior.tabular.root import NormalRootSampler


def make_prior(task_type: Task) -> SCMPrior:
    """Build the Kumo tabular training prior.

    Args:
        task_type: Classification or regression task.
    """
    schema_sampler = SchemaSampler(
        task_type=task_type,
        num_columns=UniformInt(2, 100),
        cat_ratio=Uniform(-0.5, 1.2),
        max_cardinality=LogUniformInt(2, 200),
        num_classes=UniformInt(2, 10)
        if task_type == Task.classification
        else None,
        independent_cat_ratio=Uniform(-0.1, 1.1),
        max_correlated_cardinality=9,
    )
    dag_sampler = RandomCauchyDAGSampler(num_nodes=LogUniformInt(2, 32))
    latent_channels = Correlated(LogUniformInt(1, 32))
    root_sampler = NormalRootSampler()
    random_fn = MixtureFunction(
        fns=[
            RandomLinear(),
            RandomNN(
                num_layers=Correlated(LogUniformInt(1, 3)),
                hidden_channels=Correlated(LogUniformInt(1, 127)),
            ),
            RandomQuadratic(),
            RandomDiscretization(
                num_centers=Correlated(LogUniformInt(2, 255)),
                p=Correlated(LogUniform(0.5, 4.0)),
            ),
        ],
    )
    parent_merger = ConcatParentMerger()
    numerical_converter = DistributionalMixtureConverter()
    categorical_converter = MixtureConverter(
        converters=[
            NearestNeighborConverter(
                p=Correlated(
                    LogUniform(0.5, 4.0), key="NeighborDiscretizer.p"
                ),
                output_mode="identity",
            ),
            NearestNeighborConverter(
                p=Correlated(
                    LogUniform(0.5, 4.0), key="NeighborDiscretizer.p"
                ),
                output_mode="index",
            ),
            NearestNeighborConverter(
                p=Correlated(
                    LogUniform(0.5, 4.0), key="NeighborDiscretizer.p"
                ),
                output_mode="center",
            ),
            NearestNeighborConverter(
                p=Correlated(
                    LogUniform(0.5, 4.0), key="NeighborDiscretizer.p"
                ),
                output_mode="function",
                random_fn=random_fn,
            ),
            SoftmaxCategoricalConverter(
                output_mode="identity",
                sample_categories=True,
                argmax_prob=0.15,
            ),
            SoftmaxCategoricalConverter(
                output_mode="index",
                sample_categories=True,
                argmax_prob=0.15,
            ),
            SoftmaxCategoricalConverter(
                output_mode="embedding",
                sample_categories=True,
                argmax_prob=0.15,
                root_sampler=root_sampler,
                random_fn=random_fn,
            ),
        ],
        key="CategoricalConverter.mode",
    )
    return SCMPrior(
        schema_sampler=schema_sampler,
        dag_sampler=dag_sampler,
        latent_channels=latent_channels,
        root_sampler=root_sampler,
        random_fn=random_fn,
        parent_merger=parent_merger,
        numerical_converter=numerical_converter,
        categorical_converter=categorical_converter,
    )
