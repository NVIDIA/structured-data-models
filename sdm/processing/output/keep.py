# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm import EnsembleTable, Stype, TableTensor
from sdm.processing import TargetAwareEnsembleProcessor


class KeepFirstEstimatorAtZeroMinimum(TargetAwareEnsembleProcessor):
    r"""Replace estimators with the first where observed minimum is zero."""

    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        if self._target is None:
            raise RuntimeError(
                f"{self.__class__.__name__!r} has no context targets; "
                "use it in a 'Recipe' through model execution"
            )

        if len(ensemble_table) == 1:
            return ensemble_table

        keep_first = _keep_first(self._target)  # [..., Y]
        num_targets = keep_first.size(-1)
        keep_first = keep_first[..., None, :, None]  # [..., 1, Y, 1]

        first = ensemble_table[0].numerical.unflatten(
            -1, (num_targets, -1)
        )  # [..., R_query, Y, Q]
        groups = []
        for group in ensemble_table._iter_groups():
            # [B, ..., R_query, Y * Q] -> [B, ..., R_query, Y, Q]
            numerical = group.numerical.unflatten(-1, (num_targets, -1))
            numerical = torch.where(keep_first, first, numerical)
            groups.append(
                group.replace_blocks(numerical=numerical.flatten(-2))
            )
        return ensemble_table.replace_groups(groups)

    def _transform(self, table: TableTensor) -> TableTensor:
        if table.dim() < 3:
            raise ValueError(
                f"Expected a leading ensemble dimension (got {table.dim()}D)"
            )

        ensemble_table = EnsembleTable(
            groups=(table,),
            locations=tuple((0, i) for i in range(table.size(0))),
        )
        return self._transform_ensemble(ensemble_table).expanded_group(0)


def _keep_first(target: EnsembleTable) -> Tensor:  # [..., Y]
    r"""Whether the observed minimum of each target is zero."""
    zeros, negatives = [], []
    for group in target._iter_groups():
        numerical = group.numerical  # [B, ..., R_context, Y]
        zeros.append((numerical == 0).any(dim=(0, -2)))
        negatives.append((numerical < 0).any(dim=(0, -2)))

    keep_first = torch.stack(zeros).any(dim=0)
    keep_first &= ~torch.stack(negatives).any(dim=0)
    return keep_first
