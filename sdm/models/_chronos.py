# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, ClassVar, cast

import torch
from torch import Tensor

from sdm import RelatedTables, Stype, TableTensor
from sdm.cache import Cache
from sdm.models.base import ICLModel
from sdm.tensor.table import TableSchema


class _ChronosModel(torch.nn.Module):
    context_length: int


class _Chronos(ICLModel):
    model: _ChronosModel
    quantile_names: ClassVar[tuple[str, ...]]

    supported_feature_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical}
    )
    supported_target_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical}
    )
    supports_multi_target: ClassVar[bool] = True
    supports_context_only_columns: ClassVar[bool] = True
    supports_related_tables: ClassVar[bool] = False

    def forward(
        self,
        x_context: Tensor | TableTensor,
        y_context: Tensor | TableTensor,
        *args: Any,
        cross_learning: bool = False,
        **kwargs: Any,
    ) -> TableTensor:
        r""":meta private:"""  # noqa: D415
        if cross_learning:  # Keep estimator groups separate:
            kwargs["estimator_batch_size"] = 1
        return super().forward(
            x_context[..., -self.model.context_length :, :],
            y_context[..., -self.model.context_length :, :],
            *args,
            cross_learning=cross_learning,
            **kwargs,
        )

    def fit(
        self,
        x: Tensor | TableTensor,
        y: Tensor | TableTensor,
        *args: Any,
        cross_learning: bool = False,
        **kwargs: Any,
    ) -> None:
        r""":meta private:"""  # noqa: D415
        if cross_learning:  # Keep estimator groups separate:
            kwargs["estimator_batch_size"] = 1
        super().fit(
            x[..., -self.model.context_length :, :],
            y[..., -self.model.context_length :, :],
            *args,
            cross_learning=cross_learning,
            **kwargs,
        )

    def _forward(
        self,
        x_context: TableTensor | None,  # [..., R_context, D]
        y_context: TableTensor | None,  # [..., R_context, Y]
        x_query: TableTensor | None,  # [..., R_query, D]
        x_context_only: TableTensor | None,  # [..., R_context, D_only]
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        cross_learning: bool = False,
        **kwargs: Any,
    ) -> TableTensor:  # [..., R_query, Y * Q]

        if cache is None or cache.is_recording:
            assert x_context is not None
            x_context: Tensor = x_context.numerical
            assert y_context is not None
            y = y_context.numerical
            if x_context_only is not None:
                x_context_only: Tensor = x_context_only.numerical
            else:
                x_context_only: Tensor = y.new_empty((*y.size()[:-1], 0))
            y_schema = y_context.schema
        else:
            x_context: Tensor = cast(Tensor, cache["x_context"])
            y = cast(Tensor, cache["y"])
            x_context_only: Tensor = cast(Tensor, cache["x_context_only"])
            y_schema = cast(TableSchema, cache["y_schema"])

        if cache is not None and cache.is_recording:
            cache["x_context"] = x_context
            cache["x_context_only"] = x_context_only
            cache["y"] = y
            cache["y_schema"] = y_schema

        if x_query is None or x_query.size(-2) == 0:
            out = y.new_empty(
                (*y.size()[:-2], 0, y.size(-1) * len(self.quantile_names))
            )
        else:
            context = torch.cat([y, x_context_only, x_context], dim=-1)
            context = context.transpose(-2, -1)
            query = context.new_full(
                (*context.shape[:-1], x_query.size(-2)), torch.nan
            )
            query[..., y.size(-1) + x_context_only.size(-1) :, :] = (
                x_query.numerical.transpose(-2, -1)
            )
            shape = context.size()[:-1]
            if cross_learning:
                context = context.flatten(0, -2)
                query = query.flatten(0, -2)
            out = self.model(context, query)
            if cross_learning:
                out = out.unflatten(-3, shape)
            out = out[..., : y.size(-1), :, :].movedim(-1, -3).flatten(-2)

        return TableTensor(
            columns={
                Stype.numerical: [
                    f"{name}__{quantile}"
                    for name in y_schema.columns[Stype.numerical]
                    for quantile in self.quantile_names
                ],
            },
            numerical=out,
        )
