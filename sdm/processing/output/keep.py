# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import EnsembleTable, Stype
from sdm.processing import TargetAwareEnsembleProcessor


class KeepFirstAtZeroMinimum(TargetAwareEnsembleProcessor):
    r"""Keep only the first estimator for targets with observed minimum zero.

    The outputs of all estimators are replaced by those of the first estimator
    for targets whose observed minimum is exactly zero.

    Inputs must be a numerical output table with shape ``[E, ...]``, where
    ``E`` is the leading ensemble dimension.

    With estimators that negate the inputs, *e.g.*, via
    :class:`~sdm.processing.numerical.FlipSign`, the subsequent
    :class:`~sdm.processing.AverageEstimators` then averages only targets that
    are not floored at zero, such as counts or sales.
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
            minimum = target.numerical.nan_to_num(nan=torch.inf).amin(dim=-2)
            floored.append((minimum == 0).any(dim=0))
        mask = torch.stack(floored).any(dim=0).unsqueeze(-2).unsqueeze(-1)

        groups = []
        for group in ensemble_table._iter_groups():
            # [B, E, ..., R_query, Y, Q]
            numerical = group.numerical.unflatten(-1, (mask.size(-2), -1))
            numerical = numerical[:, :1].where(mask, numerical)
            groups.append(
                group.replace_blocks(numerical=numerical.flatten(-2))
            )
        return ensemble_table.replace_groups(groups)
