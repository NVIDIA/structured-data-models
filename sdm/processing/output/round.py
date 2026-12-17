# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import EnsembleTable, Stype
from sdm.processing import TargetAwareEnsembleProcessor


class RoundIntegers(TargetAwareEnsembleProcessor):
    r"""Round outputs for targets with only integer observations."""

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

        observed, integral = [], []
        for target in self._target._iter_groups():
            numerical = target.numerical  # [B, ..., R_context, Y]
            missing = numerical.isnan()
            observed.append((~missing).any(dim=(0, -2)))
            integer = (numerical == numerical.round()) | missing
            integral.append(integer.all(dim=(0, -2)))

        should_round = torch.stack(observed).any(dim=0)  # [..., Y]
        should_round &= torch.stack(integral).all(dim=0)
        num_targets = should_round.size(-1)
        should_round = should_round[..., None, :, None]  # [..., 1, Y, 1]

        groups = []
        for group in ensemble_table._iter_groups():
            # [B, ..., R_query, Y * Q] -> [B, ..., R_query, Y, Q]
            numerical = group.numerical.unflatten(-1, (num_targets, -1))
            numerical = torch.where(should_round, numerical.round(), numerical)
            groups.append(
                group.replace_blocks(numerical=numerical.flatten(-2))
            )
        return ensemble_table.replace_groups(groups)
