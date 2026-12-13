# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import EnsembleTable, Stype
from sdm.processing import TargetAwareEnsembleProcessor


class ZeroUnobserved(TargetAwareEnsembleProcessor):
    r"""Set outputs to zero for targets without finite observations."""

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

        observed = []
        for target in self._target._iter_groups():
            observed.append(target.numerical.isfinite().any(-2).any(0))
        mask = ~torch.stack(observed).any(dim=0)
        mask = mask.unsqueeze(-2).unsqueeze(-1)

        groups = []
        for group in ensemble_table._iter_groups():
            numerical = group.numerical.unflatten(-1, (mask.size(-2), -1))
            numerical = numerical.masked_fill(mask, 0.0)
            groups.append(
                group.replace_blocks(numerical=numerical.flatten(-2))
            )
        return ensemble_table.replace_groups(groups)
