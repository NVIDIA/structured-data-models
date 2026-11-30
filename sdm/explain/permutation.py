# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from collections.abc import Callable
from typing import cast

import torch
from torch import Tensor

from sdm import TableTensor
from sdm.evaluation import to_class_indices
from sdm.models import ICLModel


def default_scoring(  # noqa: D103
    pred: TableTensor,
    target: TableTensor,
) -> Tensor:
    if target.categorical.size(-1) > 0:  # Log loss:
        prob, index = to_class_indices(pred, target, missing_score=0.0)
        prob = prob.gather(-1, index.unsqueeze(-1)).squeeze(-1)  # [R]
        return prob.clamp(min=torch.finfo(prob.dtype).tiny).log().mean(dim=-1)
    mean = pred.numerical.mean(dim=-1)  # [R]
    return -(mean - target.numerical[..., 0]).square().mean(dim=-1)


class PermutationExplainer:
    r"""Compute the score decrease from shuffling feature columns from the
    `"Random Forests" <https://doi.org/10.1023/A:1010933404324>`_ paper.

    Each column is in turn shuffled across the query rows of a fitted model.

    .. testcode::

        import sdm
        import torch

        x_context = sdm.TableTensor.from_tensor(
            torch.tensor([
                [-3., 0.],
                [-2., 1.],
                [-1., 2.],
                [ 1., 0.],
                [ 2., 1.],
                [ 3., 2.],
            ], device="cuda"),
            columns=["signal", "noise"],
        )
        y_context = sdm.TableTensor.from_tensor(
            2 * x_context["signal"].numerical,
            columns=["target"],
        )
        x_query = sdm.TableTensor.from_tensor(
            torch.tensor([[-0.5, 1.], [0., 1.], [0.5, 1.]], device="cuda"),
            columns=["signal", "noise"],
        )
        model = sdm.models.TabICLv2(device="cuda")

        model.fit(x_context, y_context)

        y_query = sdm.TableTensor.from_tensor(
            2 * x_query["signal"].numerical,
            columns=["target"],
        )

        explainer = sdm.explain.PermutationExplainer(num_repeats=3)
        out = explainer(model, x_query, y_query)

        # "signal" attributions, one per shuffle repeat:
        out["signal"].numerical.squeeze()
        # [2.2752, 2.9862, 2.2040]

        # "noise" attributions:
        out["noise"].numerical.squeeze()
        # [0.0, 0.0, 0.0]

    Positive values mean shuffling worsened the score; negative values
    mean it improved the score. With default regression scoring, values
    measure increases in mean squared error. Each result row summarizes
    all query examples for one shuffle repeat.

    Args:
        num_repeats: The number of shuffles ``N`` per column.
        scoring: A function ``scoring(pred, target)`` that maps the predictions
            and the targets of the query rows to one number, for which
            higher is better, *e.g.*, an accuracy or the negative of an
            error. If ``None``, will use the negative log loss for
            categorical targets, and the negative mean squared error for
            numerical targets.
    """

    def __init__(
        self,
        num_repeats: int = 5,
        scoring: Callable[[TableTensor, TableTensor], Tensor | float]
        | None = None,
    ) -> None:
        self.num_repeats = num_repeats
        self.scoring = default_scoring if scoring is None else scoring

    def __call__(
        self,
        model: ICLModel,
        x: TableTensor,
        y: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> TableTensor:
        r"""Explain the importance of feature columns.

        Args:
            model: The fitted model.
            x: The feature tensor of query examples with shape ``[..., R, D]``
                with ``R`` rows and ``D`` columns.
            y: The targets of query examples with shape ``[..., R, 1]``.
            generator: Pseudorandom number generator used for shuffling.

        Returns:
            The table of score decreases with shape ``[..., N, D]``.
        """
        ref = self.scoring(model.predict(x), y)

        perm = [
            torch.randperm(x.size(-2), device=x.device, generator=generator)
            for _ in range(self.num_repeats)
        ]
        perm = torch.cat(perm, dim=0)
        x = cast(TableTensor, torch.cat([x] * self.num_repeats, dim=-2))

        decreases: dict[str, Tensor] = {}
        for stype, block in x.items():
            for i, name in enumerate(x.columns[stype]):
                before, column, after = block.tensor_split([i, i + 1], dim=-1)
                column = column[..., perm, :]
                x_i = x.replace_blocks(
                    **{stype: torch.cat([before, column, after], dim=-1)},
                )
                out = model.predict(x_i)
                out = out.unflatten(-2, (self.num_repeats, -1))
                decreases[name] = torch.stack(
                    [
                        torch.as_tensor(
                            ref - self.scoring(out[..., i, :, :], y),
                            device=out.device,
                            dtype=out.numerical.dtype,
                        )
                        for i in range(self.num_repeats)
                    ],
                    dim=-1,
                )

        return TableTensor.from_tensor(
            tensor=torch.stack(list(decreases.values()), dim=-1),
            columns=list(decreases),
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(num_repeats={self.num_repeats})"
