# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

import sdm.processing as sp


def _view_order(num_estimators: int) -> tuple[int, ...]:
    # One estimator uses the base view.
    # Four use 2 base and 2 robust. Five use 3 base and 2 robust.
    # Eight use 4 base, 2 robust, and 2 rank-Gaussian, in that order.
    other = num_estimators // 2
    base = num_estimators - other
    robust = other if num_estimators in (4, 5) else (other + 1) // 2
    return (0,) * base + (1,) * robust + (2,) * (other - robust)


def _identity_first(num_estimators: int) -> tuple[int, ...]:
    return (0,) + (1,) * (num_estimators - 1)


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
                [sp.RankGaussian(), sp.Standardize()],
                method=_view_order,
            ),
            sp.ClipSigma(method="asinh"),
            sp.Cast(torch.float32),
            sp.Choice(
                sp.Identity(),
                sp.FlipSign(),
                method=_identity_first,
            ),
        ],
        target=sp.StypeDispatch(
            categorical=[
                sp.AlignCategories(sort_by="value"),
                # The first estimator defines the output class order.
                sp.Choice(
                    sp.Identity(),
                    sp.ShuffleCategories(method="shift"),
                    method=_identity_first,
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
