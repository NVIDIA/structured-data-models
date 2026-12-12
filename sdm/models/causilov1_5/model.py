# Portions derived from Causilo:
# Copyright 2026 Nums AI Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar, cast

import torch
from torch import Tensor
from torch.nn import ModuleDict

from sdm import Recipe, RelatedTables, Stype, TableTensor, Task, TaskLike
from sdm.cache import Cache
from sdm.models._huggingface import download_checkpoint
from sdm.models.base import ECOC, ICLModel
from sdm.models.causilov1_5.ckpt import remap_ckpt
from sdm.models.causilov1_5.icl import ICLBlock
from sdm.models.causilov1_5.recipe import default_recipe
from sdm.models.causilov1_5.row_embedding import RowEmbedding

_QUANTILE_COLUMNS = tuple(f"q{i:03d}" for i in range(1, 1000))
_WEIGHTS_REVISION = "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"
_WEIGHTS_LICENSE_URL = (
    "https://huggingface.co/nums-ai/causilo-1.5/blob/"
    f"{_WEIGHTS_REVISION}/LICENSE"
)


class CausiloV1_5(ICLModel):
    r"""The tabular foundation model from the `"Causilo Technical Report"
    <https://arxiv.org/abs/2609.22866>`__ paper.

    :class:`CausiloV1_5` embeds each cell from Fourier features of its value
    and of its rank among the column's context values, plus a learned
    missing-value embedding. Eight pairs of column and row layers follow:
    column layers attend across rows through induced set attention over the
    context rows, and row layers gather each row's cells into learnable readout
    tokens and broadcast them back. A dataset-wise in-context learning
    transformer then predicts each query row from the labeled context rows,
    giving logits for up to 10 classes or 999 regression quantiles.

    Ported from `Causilo v1.5.1 (9507adc) <https://github.com/nums-ai/causilo/
    tree/9507adc1a700b8f39a80355f7e18be3eb232b85c>`__, with weights from
    `nums-ai/causilo-1.5 (4ca2275) <https://huggingface.co/nums-ai/causilo-1.5/
    tree/4ca2275bae85014a19422e8c18fcf8f24c5c14e1>`__.

    .. note::
        :class:`CausiloV1_5` model weights are distributed under the
        `Nums AI Model License`_.
        Before downloading pretrained weights, users must accept the license
        either interactively when prompted or explicitly via
        ``accept_license=True``.

    Args:
        task: The tasks to initialize. If ``None``, all tasks supported by this
            model are initialized.
        pretrained: Whether to load the pretrained checkpoints.
        accept_license: Whether to accept the `Nums AI Model License`_ without
            showing the interactive license prompt.
        device: The device.

    .. _Nums AI Model License: https://huggingface.co/nums-ai/causilo-1.5/
       blob/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/LICENSE
    """

    supported_feature_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical}
    )
    supported_target_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical, Stype.categorical}
    )
    supports_multi_target: ClassVar[bool] = False
    supports_context_only_columns: ClassVar[bool] = False
    supports_related_tables: ClassVar[bool] = False

    paper: ClassVar[str] = "https://arxiv.org/abs/2609.22866"
    source: ClassVar[str] = "https://github.com/nums-ai/causilo"
    release_date: ClassVar[str] = "2026-11-25"
    parameter_count: ClassVar[str] = "275.04M-277.05M"
    code_license: ClassVar[tuple[str, str]] = (
        "Apache-2.0",
        "https://github.com/nums-ai/causilo/blob/"
        "9507adc1a700b8f39a80355f7e18be3eb232b85c/LICENSE",
    )
    weights_license: ClassVar[tuple[str, str]] = (
        "Nums AI Model License",
        _WEIGHTS_LICENSE_URL,
    )
    metadata: ClassVar[Mapping[str, str]] = {
        "Classification Output": (
            "Class probabilities; ECOC for more than 10 classes"
        ),
        "Regression Output": (
            '999 quantiles named ``"q001"`` through ``"q999"``'
        ),
        "Missing Values": "Handled natively",
        "Pretraining Scope": "Unknown",
    }

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = None,
        pretrained: bool = True,
        accept_license: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(task=task)

        if Task.classification in self.tasks:
            self.ecoc = ECOC(max_classes=10)

        self.models: ModuleDict[TaskLike, torch.nn.Module] = ModuleDict()
        for task in self.tasks:
            self.models[task] = _CausiloV1_5(
                num_classes=10 if task == Task.classification else 0,
                num_quantiles=999 if task == Task.regression else 0,
                device="meta" if pretrained else device,
            )

        if pretrained:
            self._load_from_pretrained(accept_license, device=device)

        self.eval()

    def default_recipe(self) -> Recipe:  # noqa: D102
        return default_recipe()

    def _load_from_pretrained(
        self,
        accept_license: bool,
        device: torch.device | str | None,
    ) -> CausiloV1_5:
        from safetensors.torch import load_file  # noqa: PLC0415

        CAUSILO_LICENSE_PROMPT = (
            "Causilo 1.5 pretrained weights are distributed under the Nums AI "
            "Model License and may be used only for non-commercial purposes. "
            f"Review the license at '{_WEIGHTS_LICENSE_URL}' "
            "before downloading."
        )

        device = torch.get_default_device() if device is None else device

        for task, model in self.models.items():
            if task == Task.classification:
                folder = "classifier"
            else:
                assert task == Task.regression
                folder = "regressor"

            path = download_checkpoint(
                repo_id="nums-ai/causilo-1.5",
                filename=f"{folder}/model.safetensors",
                revision=_WEIGHTS_REVISION,
                license_prompt=None
                if accept_license
                else CAUSILO_LICENSE_PROMPT,
                config_filename=f"{folder}/config.json",
            )
            ckpt = load_file(path, device=str(device))
            ckpt = remap_ckpt(ckpt, is_classifier=task == Task.classification)
            model.load_state_dict(ckpt, assign=True)

        return self

    def _forward(
        self,
        x_context: TableTensor | None,  # [..., R_context, D]
        y_context: TableTensor | None,  # [..., R_context, 1]
        x_query: TableTensor | None,  # [..., R_query, D]
        x_context_only: TableTensor | None,  # [..., R_context, D_only]
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        **kwargs: Any,
    ) -> TableTensor:  # [..., R_query, num_classes or 999]

        if x_query is None and x_context is not None:
            x = x_context.numerical
        elif x_context is None and x_query is not None:
            x = x_query.numerical
        else:
            assert x_context is not None
            assert x_query is not None
            x = torch.cat([x_context.numerical, x_query.numerical], dim=-2)

        classes: Tensor | None = None
        if y_context is not None and y_context.categorical.size(-1) > 0:
            y = y_context.categorical.code.squeeze(-1)
            classes = y_context.categorical.categories[0]
        elif y_context is not None and y_context.numerical.size(-1) > 0:
            y = y_context.numerical.squeeze(-1)
        else:
            assert cache is not None
            classes = cast(Tensor | None, cache["classes"])
            y = x.new_empty(
                (*x.size()[:-2], 0),
                dtype=torch.int64 if classes is not None else x.dtype,
            )

        if classes is None:
            out = self.models[Task.regression](x=x, y=y, cache=cache)
            return TableTensor(
                columns={Stype.numerical: _QUANTILE_COLUMNS},
                numerical=out,
            )

        out = self.ecoc(
            model=self.models[Task.classification],
            x=x,
            y=y,
            num_classes=len(classes),
            num_members=x.size(0) if x.dim() > 2 else 1,
            cache=cache,
            generator=generator,
        )
        if cache is not None and cache.is_replaying:
            columns = cast(tuple[str, ...], cache["class_columns"])
        else:
            columns = tuple(str(i) for i in classes.tolist())

        if cache is not None and cache.is_recording:
            cache["class_columns"] = columns

        return TableTensor(
            columns={Stype.numerical: columns},
            numerical=out,
        )


class _CausiloV1_5(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_quantiles: int,
        channels: int = 256,
        num_embedding_layers: int = 8,
        num_embedding_col_heads: int = 4,
        num_embedding_row_heads: int = 8,
        num_inducing_points: int = 256,
        num_frequencies: int = 16,
        num_rank_frequencies: int = 4,
        num_readout_tokens: int = 4,
        num_icl_layers: int = 24,
        num_icl_heads: int = 8,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.row_embedding = RowEmbedding(
            num_classes=num_classes,
            channels=channels,
            num_layers=num_embedding_layers,
            num_col_heads=num_embedding_col_heads,
            num_row_heads=num_embedding_row_heads,
            num_frequencies=num_frequencies,
            num_rank_frequencies=num_rank_frequencies,
            num_inducing_points=num_inducing_points,
            num_readout_tokens=num_readout_tokens,
            **factory_kwargs,
        )
        self.icl_block = ICLBlock(
            num_classes=num_classes,
            out_channels=num_classes or num_quantiles,
            channels=num_readout_tokens * channels,
            num_layers=num_icl_layers,
            num_heads=num_icl_heads,
            **factory_kwargs,
        )

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        *,
        cache: Cache | None = None,
    ) -> Tensor:  # [..., R_test, num_classes or num_quantiles]
        x = self.row_embedding(x, y, cache=cache)  # [..., R, K * D]
        return self.icl_block(x, y, cache=cache)
