# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import CategoricalTensor, TableTensor, Task, TaskLike
from sdm.prior import Prior


class RandomPrior(Prior):
    """Sample independent random features and targets.

    Numerical values are standard normal. Categorical values and
    classification targets are uniform over their category vocabularies.
    Targets are independent of the features.

    Args:
        task: Prediction task to sample.
        num_numerical: Number of numerical feature columns.
        num_categorical: Number of categorical feature columns.
        cardinality: Number of categories per categorical feature.
        num_classes: Number of target classes for classification.
    """

    def __init__(
        self,
        task: TaskLike,
        *,
        num_numerical: int = 2,
        num_categorical: int = 2,
        cardinality: int = 4,
        num_classes: int = 2,
    ) -> None:
        self.task = Task(task)
        self.num_numerical = num_numerical
        self.num_categorical = num_categorical
        self.cardinality = cardinality
        self.num_classes = num_classes

    @torch.no_grad()
    def sample(  # noqa: D102
        self,
        num_rows: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[TableTensor, TableTensor]:
        device = torch.device("cpu" if device is None else device)
        x = TableTensor(
            numerical=torch.randn(
                size=(num_rows, self.num_numerical),
                generator=generator,
                device=device,
            ),
            categorical=CategoricalTensor(
                code=torch.randint(
                    high=self.cardinality,
                    size=(num_rows, self.num_categorical),
                    generator=generator,
                    device=device,
                ),
                categories=tuple(
                    torch.arange(self.cardinality, device=device)
                    for _ in range(self.num_categorical)
                ),
            ),
        )
        if self.task == Task.classification:
            y = TableTensor(
                columns={self.task.stype: ("target",)},
                categorical=CategoricalTensor(
                    code=torch.randint(
                        high=self.num_classes,
                        size=(num_rows, 1),
                        generator=generator,
                        device=device,
                    ),
                    categories=(
                        torch.arange(self.num_classes, device=device),
                    ),
                ),
            )
            return x, y

        assert self.task == Task.regression
        y = TableTensor(
            columns={self.task.stype: ("target",)},
            numerical=torch.randn(
                size=(num_rows, 1),
                generator=generator,
                device=device,
            ),
        )
        return x, y
