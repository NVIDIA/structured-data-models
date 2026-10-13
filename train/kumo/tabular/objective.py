# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from torch import Tensor

import sdm.processing as sp
from sdm import Recipe
from sdm.evaluation import to_class_indices
from sdm.models import ICLModel
from train.data import ICLBatch


def loss(
    model: ICLModel,
    batch: ICLBatch,
    *,
    recipe: Recipe,
) -> Tensor:
    """Compute query cross-entropy or context-normalized pinball loss.

    Args:
        model: In-context model in train mode. Regression outputs must be
            Kumo's 999 quantiles at levels ``0.001`` through ``0.999``.
        batch: One supervised task; query targets are used only for loss.
        recipe: Feature processing recipe with identity target and output
            pipelines, so predictions remain raw logits or normalized
            quantiles with a single estimator axis.
    """
    y_context, y_query = batch.y_context, batch.y_query
    if y_context.numerical.size(-1) > 0:
        target = sp.Standardize().fit(y_context)
        y_context = target.transform(y_context)
        y_query = target.transform(y_query)

    out = model(
        x_context=batch.x_context,
        y_context=y_context,
        x_query=batch.x_query,
        recipe=recipe,
        num_estimators=1,
    )[0]
    if y_query.categorical.size(-1) > 0:
        logits, labels = to_class_indices(
            pred=out, target=y_query, missing_score=-torch.inf
        )
        return F.cross_entropy(logits, labels)

    residual = y_query.numerical - out.numerical  # [R_query, 999]
    levels = torch.linspace(
        start=0.001,
        end=0.999,
        steps=999,
        device=out.device,
        dtype=out.numerical.dtype,
    )
    return torch.maximum(levels * residual, (levels - 1) * residual).mean()
