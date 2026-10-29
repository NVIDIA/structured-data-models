# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sdm import Task
from sdm.prior import LogUniformInt, Uniform, UniformInt
from sdm.prior.tabular import RandomCauchyDAGSampler, SchemaSampler, SCMPrior


def make_prior(task_type: Task) -> SCMPrior:
    _schema_sampler = SchemaSampler(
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
    _dag_sampler = RandomCauchyDAGSampler(num_nodes=LogUniformInt(2, 32))

    # TODO: Add propagation components and construct SCMPrior.
    raise NotImplementedError(
        "Kumo prior propagation components are not available yet."
    )
