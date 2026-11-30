# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from __future__ import annotations

from typing import overload

import torch
from torch import Tensor

from sdm import RelatedTables, TableTensor
from sdm.models import Callback, ICLModel


class SaliencyExplainer:
    r"""Compute gradients with respect to preprocessed feature cells from the
    `"Deep Inside Convolutional Networks: Visualising Image Classification
    Models and Saliency Maps" <https://arxiv.org/abs/1312.6034>`_ paper.

    Args:
        signed: Whether to return signed gradients.
    """

    def __init__(self, signed: bool = False) -> None:
        self.signed = signed

    @overload
    def __call__(
        self,
        model: ICLModel,
        x: Tensor | TableTensor,
        *,
        output: str,
    ) -> TableTensor: ...

    @overload
    def __call__(
        self,
        model: ICLModel,
        x: Tensor | TableTensor,
        related_tables: RelatedTables[TableTensor],
        *,
        output: str,
    ) -> tuple[TableTensor, RelatedTables[TableTensor]]: ...

    def __call__(
        self,
        model: ICLModel,
        x: Tensor | TableTensor,
        related_tables: RelatedTables[TableTensor] | None = None,
        *,
        output: str,
    ) -> TableTensor | tuple[TableTensor, RelatedTables[TableTensor]]:
        r"""Explain the attributions of preprocessed feature cells.

        Args:
            model: The fitted model.
            x: The feature tensor of query examples with shape ``[..., R, D]``
                with ``R`` rows and ``D`` columns.
            related_tables: Optional related context in case the model
                :attr:`~sdm.models.ICLModel.supports_related_tables`.
            output: The name of the predicted column to explain.

        Returns:
            The gradients of shape ``[..., R, D]``.
        """
        callback = TrackInputGradients()
        out = model.predict(
            x=x,
            related_tables=related_tables,
            callbacks=[callback],
        )
        if len(callback.inputs) != 1:
            raise RuntimeError(
                f"{self.__class__.__name__!r} requires exactly one estimator"
            )

        x, related_tables = callback.inputs[0]
        x_grad, *related_tables_grad = torch.autograd.grad(
            outputs=out[output].numerical.sum(),
            inputs=[x.numerical]
            + (
                [table.numerical for table in related_tables.tables.values()]
                if related_tables is not None
                else []
            ),
            allow_unused=True,
        )

        if x_grad is not None and not self.signed:
            x_grad = x_grad.abs()

        x = x.replace_blocks(
            numerical=torch.zeros_like(x.numerical)
            if x_grad is None
            else x_grad
        )
        if related_tables is None:
            return x

        if not self.signed:
            related_tables_grad = [
                table_grad.abs() if table_grad is not None else None
                for table_grad in related_tables_grad
            ]

        related_tables = related_tables.replace_tables(
            tables={
                name: table.replace_blocks(
                    numerical=torch.zeros_like(table.numerical)
                    if table_grad is None
                    else table_grad
                )
                for (name, table), table_grad in zip(
                    related_tables.tables.items(),
                    related_tables_grad,
                )
            }
        )
        return x, related_tables

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(signed={self.signed})"


class TrackInputGradients(Callback):  # noqa: D101
    requires_grad = True

    def __init__(self) -> None:
        self.inputs: list[
            tuple[TableTensor, RelatedTables[TableTensor] | None]
        ] = []

    def on_query_preprocessing_end(  # noqa: D102
        self,
        model: torch.nn.Module,
        x: TableTensor,
        related_tables: RelatedTables[TableTensor] | None,
    ) -> tuple[TableTensor, RelatedTables[TableTensor] | None]:
        x = x.replace_blocks(
            numerical=x.numerical.detach().requires_grad_(True)
        )
        if related_tables is not None:
            related_tables = related_tables.replace_tables(
                {
                    name: table.replace_blocks(
                        numerical=table.numerical.detach().requires_grad_(True)
                    )
                    for name, table in related_tables.tables.items()
                }
            )
        self.inputs.append((x, related_tables))
        return x, related_tables
