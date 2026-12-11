# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import torch

import sdm.processing as sp


def default_recipe() -> sp.Recipe:  # noqa: D103
    base = sp.Standardize(eps=1e-6)
    robust = [
        sp.Standardize(eps=1e-6),
        sp.RobustScale(),
        sp.Clip(-3.0, 3.0, method="saturate"),
    ]
    rank_gaussian = [sp.RankGaussian(), sp.Standardize()]
    views = (
        base,
        robust,
        robust,
        base,
        base,
        base,
        rank_gaussian,
        rank_gaussian,
    )
    return sp.Recipe(
        features=[
            sp.StypeDispatch(
                categorical=[
                    sp.AlignCategories(sort_by="value"),
                    sp.AddCategoryCounts(min_cardinality=50),
                    sp.ToNumerical(),
                ],
            ),
            sp.Cast(torch.float64),
            sp.DropConstantColumns(),
            sp.Choice(
                *(deepcopy(view) for view in views),
                method="round_robin",
            ),
            sp.ClipSigma(method="asinh"),
            sp.Cast(torch.float32),
            sp.Choice(
                sp.Identity(),
                *(sp.FlipSign() for _ in range(len(views) - 1)),
                method="round_robin",
            ),
        ],
        target=sp.StypeDispatch(
            categorical=[
                sp.AlignCategories(sort_by="value"),
                # The first estimator defines the output class order.
                sp.Choice(
                    sp.Identity(),
                    *(
                        sp.ShuffleCategories(method="shift")
                        for _ in range(len(views) - 1)
                    ),
                    method="round_robin",
                ),
            ],
            numerical=[
                sp.Standardize(),
                sp.Choice(
                    sp.Identity(),
                    sp.FlipSign(probability=1.0),
                    method="round_robin",
                ),
            ],
        ),
        output=sp.TaskDispatch(
            classification=[sp.AverageEstimators(), sp.Softmax()],
            regression=[
                sp.SortQuantiles(),
                sp.AverageEstimators(trim_fraction=0.25),
            ],
        ),
    )
