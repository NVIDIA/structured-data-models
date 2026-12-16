# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

import sdm.processing as sp


def default_recipe() -> sp.Recipe:  # noqa: D103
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
                sp.Standardize(eps=1e-6),
                [
                    sp.Standardize(eps=1e-6),
                    sp.RobustScale(),
                    sp.Clip(-3.0, 3.0, method="saturate"),
                ],
                [
                    sp.Standardize(eps=1e-6),
                    sp.RobustScale(),
                    sp.Clip(-3.0, 3.0, method="saturate"),
                ],
                sp.Standardize(eps=1e-6),
                sp.Standardize(eps=1e-6),
                sp.Standardize(eps=1e-6),
                [sp.RankGaussian(), sp.Standardize()],
                [sp.RankGaussian(), sp.Standardize()],
                method="round_robin",
            ),
            sp.ClipSigma(method="asinh"),
            sp.Cast(torch.float32),
            sp.Choice(
                sp.Identity(),
                *(sp.FlipSign() for _ in range(7)),
                method="round_robin",
            ),
        ],
        target=sp.StypeDispatch(
            categorical=[
                sp.AlignCategories(sort_by="value"),
                sp.ShuffleCategories(method="shift"),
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
