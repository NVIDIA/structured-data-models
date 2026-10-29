# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior import HP, LogUniformInt, Mixture
from sdm.prior.tabular.converter import CategoricalConverter


class NearestNeighborConverter(CategoricalConverter):
    """Assigns each row to its nearest sampled center using Minkowski distance.

    Distances use all channels or a random subset. Input slices are unchanged.

    Args:
        p: Fixed or sampled distance exponent: ``1`` for Manhattan and
            ``2`` for Euclidean distance.
    """

    def __init__(self, p: HP[float] | float) -> None:
        self.p = HP.from_value(p)
        self.use_full_slice = Mixture(
            items=[False, True],
            correlated=True,
            key="CategoricalConverter.use_full_slice",
        )

    def forward(  # noqa: D102
        self,
        slices: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        ps = self.p.sample_batch(size=slices.size(0), generator=generator)

        outs = []
        for x, p in zip(slices.unbind(), ps.tolist()):
            k, batch_size, num_rows = x.size()
            x = x.permute(1, 2, 0)  # [B, R, K]
            if self.use_full_slice.pick(generator=generator) or k == 1:
                x_distance = x
            else:
                d = LogUniformInt(1, k - 1).sample(generator=generator)
                dims = torch.randperm(k, device=x.device, generator=generator)[
                    :d
                ]
                x_distance = x[..., dims]

            # Category centers are distinct rows within each dataset.
            center_index = torch.rand(
                size=(batch_size, num_rows),
                device=x.device,
                generator=generator,
            ).argsort(dim=-1)[:, :k]
            batch_index = torch.arange(batch_size, device=x.device).unsqueeze(
                -1
            )
            centers = x_distance[batch_index, center_index]
            outs.append(
                torch.cdist(x_distance, centers, p=float(p)).argmin(dim=-1)
            )

        return torch.stack(outs), slices
