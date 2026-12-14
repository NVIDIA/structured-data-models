# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import EnsembleTable, Stype
from sdm.processing import TargetAwareEnsembleProcessor


class KeepFirstEstimatorAtZeroMinimum(TargetAwareEnsembleProcessor):
    r"""Keep the first estimator's outputs for targets with minimum zero.

    For targets whose observed context minimum is exactly zero, the outputs of
    all estimators are set to those of the first. Inputs must be stacked
    estimator outputs with shape ``[E, ..., R, O]``.
    """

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

        floored = []
        for target in self._target._iter_groups():
            numerical = target.numerical  # [B, ..., R_context, Y]
            minimum = numerical.nan_to_num(nan=torch.inf).amin(dim=-2)
            floored.append((minimum == 0).any(dim=0))

        should_keep = torch.stack(floored).any(dim=0)  # [..., Y]
        num_targets = should_keep.size(-1)
        should_keep = should_keep[..., None, :, None]  # [..., 1, Y, 1]

        groups = []
        for group in ensemble_table._iter_groups():
            # [B, E, ..., R_query, Y * Q] -> [B, E, ..., R_query, Y, Q]
            numerical = group.numerical.unflatten(-1, (num_targets, -1))
            numerical = numerical[:, :1].where(should_keep, numerical)
            groups.append(
                group.replace_blocks(numerical=numerical.flatten(-2))
            )
        return ensemble_table.replace_groups(groups)
