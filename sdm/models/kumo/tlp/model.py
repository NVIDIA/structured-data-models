# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, cast

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import (
    GELU,
    Embedding,
    Linear,
    Parameter,
    Sequential,
)

import sdm.processing as sp
from sdm import Recipe, RelatedTables, Stype, TableTensor, Task
from sdm._warnings import warn_once
from sdm.cache import Cache
from sdm.models import ICLModel
from sdm.models._huggingface import download_checkpoint
from sdm.models.kumo.tabular import KumoTabular
from sdm.models.kumo.tlp.hook import _captured_inputs
from sdm.models.kumo.tlp.lm import _LMClassifier
from sdm.models.kumo.tlp.prompt import _Prompt
from sdm.models.kumo.tlp.recipe import default_recipe

_REPO_ID = "nvidia/Kumo-Labs-Tabular-Language-Predictor"
_REVISION = "v1"

_MISSING = "?"

# The user turn is split where the query row starts, so that the prefix shared
# by every query row is encoded only once.
# The part of the user turn shared by every query row, with a soft token after
# the table and each column:
_PROMPT_PREFIX_TEMPLATE = _Prompt(
    "Table:{% if table_description and table_description.strip() %}"
    " {{ table_description.strip() }}{% endif %}<$table$>\n"
    "Columns ({{ num_rows }} context rows):"
    "{% for c in columns %} {{ c.name }} ({{ c.stype }})"
    "{% if c.description %}: {{ c.description.strip() }}{% endif %}"
    "<$col$>{% endfor %}"
)

# The part of the user turn of a query row, with a soft token for its verdict:
_PROMPT_SUFFIX_TEMPLATE = _Prompt(
    "{% if query_description and query_description.strip() %}"
    " Query description: {{ query_description.strip() }}\n{% endif %}"
    "{{ row }}\n"
    "Predict {{ target }} (options: {{ options }}):"
    " Statistical verdict:<$verdict$>"
    " The statistical verdict comes from the context rows; where the text "
    "says that outcomes changed after them, apply that change to the verdict."
    " Instructions: weigh the listed options against the row, then answer "
    "directly - after {{ target }}= write only the letter of your chosen "
    "option."
)


class KumoLabsTLP(ICLModel):
    r"""The tabular-language foundation model from the `"Tabular-Language
    Predictor: Empowering LLMs with Tabular In-Context Learning"
    <https://arxiv.org/abs/2612.11190>`__ paper.

    .. figure:: /images/kumo_tlp_light.svg
        :figclass: light-only
        :width: 100%

    .. figure:: /images/kumo_tlp_dark.svg
        :figclass: dark-only
        :width: 100%

    :class:`KumoLabsTLP` empowers large language models (LLMs) with tabular
    in-context learning.
    It performs in-context learning over the table with a
    :class:`~sdm.models.KumoTabular` encoder, and projects its representation
    of each query row into the embedding space of a `Nemotron 3 Nano 4B
    <https://huggingface.co/blog/nvidia/nemotron-3-nano-4b>`__ language model
    to make the final prediction.
    This lets predictions draw on the LLM's world knowledge and on textual
    context about the table.
    Both models are fine-tuned on classification tasks where semantic context
    is provided alongside the tabular data.

    Text feature columns describe their query row, such as an event it belongs
    to, and are read as that row's description. Their values in context rows
    are not used. Several text columns are joined into one description.

    Args:
        pretrained: Whether to load the pretrained checkpoint.
        device: The device for model parameters. If ``None``, uses PyTorch's
            default device.

    Additional Forward Parameters:
        description (str | None): What the table and task describe.
            (default: ``None``)
        column_descriptions (Mapping[str, str] | None): What each column
            means, by column name. (default: ``None``)
        class_descriptions (Mapping[str, str] | None): What each class of the
            target means, by class. (default: ``None``)
    """

    supported_feature_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical, Stype.categorical, Stype.text}
    )
    supported_target_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.categorical}
    )
    supports_multi_target: ClassVar[bool] = False
    supports_context_only_columns: ClassVar[bool] = False
    supports_related_tables: ClassVar[bool] = False

    paper: ClassVar[str] = "https://arxiv.org/abs/2612.11190"
    source: ClassVar[str] = (
        "https://github.com/NVIDIA/structured-data-models/tree/main/sdm/models/kumo/tlp"
    )
    release_date: ClassVar[str] = "2026-12-07"
    parameter_count: ClassVar[str] = "4.21B"
    code_license: ClassVar[tuple[str, str]] = (
        "Apache-2.0",
        "https://github.com/NVIDIA/structured-data-models/blob/main/LICENSE",
    )
    weights_license: ClassVar[tuple[str, str]] = (
        "OpenMDW-1.1",
        "https://huggingface.co/nvidia/Kumo-Labs-Tabular-Language-Predictor/blob/main/LICENSE",
    )
    metadata: ClassVar[Mapping[str, str]] = {
        "Classification Output": ("Class probabilities; up to 8 classes"),
        "Missing Values": "Handled natively",
        "Posttraining Scope": "Up to 8,192 rows",
    }

    def __init__(
        self,
        pretrained: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(task=Task.classification)

        device = torch.get_default_device() if device is None else device

        self.lm = _LMClassifier(
            repo_id=_REPO_ID,
            revision=_REVISION,
            tokenizer_subfolder="tokenizer",
            model_subfolder="lm",
            max_classes=8,
            pretrained=pretrained,
            device=device,
        )
        self.max_classes = self.lm.max_classes

        self.encoder = KumoTabular(
            task=Task.classification,
            size="large",
            pretrained=False,
            device="meta" if pretrained else device,
        )
        with torch.device("meta" if pretrained else device):
            self.projector = _Projector(
                in_channels=self._table_verdict_layer.in_features,
                out_channels=self.lm.channels,
            )
            # The soft prompt, four tokens filling each table and column slot:
            self.table_tokens = Parameter(torch.randn(4, self.lm.channels))
            self.column_tokens = Parameter(torch.randn(4, self.lm.channels))

        if pretrained:
            self._load_from_pretrained(device=device)

        self.eval()

    def _load_from_pretrained(
        self,
        device: torch.device | str,
    ) -> KumoLabsTLP:
        path = download_checkpoint(
            repo_id=_REPO_ID,
            filename="tabular.safetensors",
            revision=_REVISION,
            config_filename="config.json",
        )
        state = load_file(path, device=str(device))
        missing, unexpected = self.load_state_dict(
            state,
            strict=False,
            assign=True,
        )
        # Everything but the language model is loaded from the checkpoint:
        missing = [key for key in missing if not key.startswith("lm.")]
        if missing or unexpected:
            raise RuntimeError(
                f"Mismatched checkpoint (missing {missing}, "
                f"unexpected {unexpected})"
            )
        return self

    def forward(self, *args: Any, **kwargs: Any) -> TableTensor:
        r""":meta private:"""  # noqa: D415
        return super().forward(*args, **self._one_by_one(kwargs))

    def fit(self, *args: Any, **kwargs: Any) -> None:
        r""":meta private:"""  # noqa: D415
        super().fit(*args, **self._one_by_one(kwargs))

    def clear(self) -> None:
        r""":meta private:"""  # noqa: D415
        super().clear()
        self.encoder.clear()

    def _one_by_one(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        # Each estimator renders its own prompt, so estimators run one by one:
        if kwargs.get("estimator_batch_size", 1) != 1:
            warn_once(
                key="kumo-tlp-estimator-batch-size",
                message=(
                    f"{self.__class__.__name__!r} runs estimators one by one. "
                    f"'estimator_batch_size' will be ignored."
                ),
                stacklevel=3,
            )
        kwargs["estimator_batch_size"] = 1
        return kwargs

    @property
    def _table_verdict_layer(self) -> Linear:
        head = self.encoder.models[Task.classification].icl_block.head
        return cast(Linear, head[0])

    def default_recipe(self) -> Recipe:
        r""":meta private:"""  # noqa: D415
        return default_recipe()

    def _encoder_recipe(self) -> Recipe:
        # The views the projector was trained on. Class order is kept as
        # given, so that the option letters and the encoder's class slots
        # coincide in every view; feature signs are kept as given, since the
        # projector identifies each view by its position only.
        recipe = self.encoder.default_recipe().remove_from_features(
            sp.FlipSign
        )
        return Recipe(features=recipe.features, output=recipe.output)

    def _forward(
        self,
        x_context: TableTensor | None,  # [R_context, D]
        y_context: TableTensor | None,  # [R_context, 1]
        x_query: TableTensor | None,  # [R_query, D]
        x_context_only: TableTensor | None,
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        *,
        description: str | None = None,
        column_descriptions: Mapping[str, str] | None = None,
        class_descriptions: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> TableTensor:  # [R_query, num_classes]
        if cache is not None and cache.is_replaying:
            prompt = cast("dict[str, Any]", cache["prompt"])
        else:
            assert x_context is not None
            assert y_context is not None
            x_context = self._drop_context_text(x_context)
            prompt = self._prepare_prompt(
                x_context,
                y_context,
                description=description,
                column_descriptions=column_descriptions,
                class_descriptions=class_descriptions,
            )
            if cache is not None:  # Fitting: keep the context for predict
                # The encoder caches the context as read through its views:
                self.encoder.fit(
                    x_context,
                    y_context,
                    recipe=self._encoder_recipe(),
                    num_estimators=self.projector.num_views,
                    estimator_batch_size=None,
                    generator=generator,
                )
                cache["encoder"] = self.encoder._cache
                cache["prompt"] = prompt
                return TableTensor(
                    columns={Stype.numerical: prompt["classes"]},
                    numerical=x_context.numerical.new_empty(
                        0, len(prompt["classes"])
                    ),
                )
        assert x_query is not None

        query_descriptions: list[str | None] = [None] * x_query.size(0)
        if len(x_query.text_columns) > 0:
            query_descriptions = [
                " ".join(text for text in texts if text) or None
                for texts in x_query.text.tolist()  # [R_query, C_text]
            ]
            x_query = x_query.drop_stypes(Stype.text)

        # The views' hidden states of query rows, read at the class head:
        with _captured_inputs(self._table_verdict_layer) as verdict:
            if cache is None:
                assert x_context is not None
                assert y_context is not None
                self.encoder(
                    x_context,
                    y_context,
                    x_query,
                    recipe=self._encoder_recipe(),
                    num_estimators=self.projector.num_views,
                    estimator_batch_size=None,
                    generator=generator,
                )
            else:
                self.encoder._cache = cast(Cache, cache["encoder"])
                self.encoder.predict(x_query)

        verdicts = self.projector(
            torch.cat(verdict)
            .view(self.projector.num_views, -1, self.projector.in_channels)
            .transpose(0, 1)
        )  # [R_query, V, D]

        classes, summary = prompt["classes"], prompt["summary"]
        rows = _render_rows(
            x_query,
            context=prompt["context"],
            columns=[c["name"] for c in summary["columns"][:-1]],
        )
        suffixes = [
            _PROMPT_SUFFIX_TEMPLATE.encode(
                self.lm.embed,
                text_values=summary
                | {"row": row, "query_description": query_description},
                soft_values={"verdict": verdict.to(self.lm.dtype)},
            )
            for row, query_description, verdict in zip(
                rows, query_descriptions, verdicts, strict=True
            )
        ]
        logits = self.lm(
            prefix_state=prompt["prefix_state"],
            suffixes=suffixes,
            answer=f"{summary['target']}=",
            num_options=len(classes),
        )

        return TableTensor(
            columns={Stype.numerical: classes},
            numerical=logits.log_softmax(dim=-1),
        )

    def _drop_context_text(self, x_context: TableTensor) -> TableTensor:
        # Text describes query rows only, so context text goes unread:
        if len(x_context.text_columns) == 0:
            return x_context
        valid = x_context.text.valid  # None when no value is missing.
        if valid is None or valid.any():
            warn_once(
                key="kumo-tlp-context-text",
                message=(
                    f"{self.__class__.__name__!r} reads text columns as "
                    f"descriptions of query rows only. Their values in "
                    f"context rows are not used."
                ),
            )
        return x_context.drop_stypes(Stype.text)

    def _prepare_prompt(
        self,
        x_context: TableTensor,  # [R_context, D]
        y_context: TableTensor,  # [R_context, 1]
        *,
        description: str | None,
        column_descriptions: Mapping[str, str] | None,
        class_descriptions: dict[str, str] | None,
    ) -> dict[str, Any]:
        categories, *_ = y_context.categorical.categories
        classes = [str(c) for c in categories.tolist()]
        if len(classes) > self.max_classes:
            raise ValueError(
                f"'{self.__class__.__name__}' supports at most "
                f"{self.max_classes} classes (got {len(classes)})"
            )
        summary = self._table_summary(
            x_context,
            y_context,
            classes=classes,
            table_description=description,
            column_descriptions=column_descriptions,
            class_descriptions=class_descriptions,
        )
        return {
            "classes": classes,
            "summary": summary,
            "context": x_context.numerical.double().T.sort(dim=-1).values,
            "prefix_state": self._prefill(summary),
        }

    def _table_summary(
        self,
        x_context: TableTensor,  # [R_context, D]
        y_context: TableTensor,  # [R_context, 1]
        *,
        classes: list[str],
        table_description: str | None = None,
        column_descriptions: Mapping[str, str] | None = None,
        class_descriptions: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        target, *_ = y_context.categorical_columns
        column_descriptions = column_descriptions or {}
        class_descriptions = class_descriptions or {}
        rank = {name: i for i, name in enumerate(column_descriptions)}
        stypes = {**x_context.stypes, **y_context.stypes}
        features = sorted(
            x_context.stypes,
            key=lambda name: rank.get(name, len(rank)),
        )

        # Shift codes by one to count missing targets (code -1):
        code = y_context.categorical.code.squeeze(-1) + 1
        counts = code.bincount(minlength=len(classes) + 1)[1:]
        shares = (counts / y_context.size(0)).tolist()
        options = []
        for letter, value, share in zip(
            self.lm.option_letters, classes, shares, strict=False
        ):
            description = class_descriptions.get(value)
            description = f" ({description!s})" if description else ""
            options.append(f"{letter}={value}{description} ({share:.0%})")

        return {
            "table_description": table_description,
            "num_rows": x_context.size(0),
            "target": target,
            "columns": [
                {
                    "name": name,
                    "stype": stypes[name],
                    "description": column_descriptions.get(name),
                }
                for name in [*features, target]
            ],
            "options": " ".join(options),
        }

    def _prefill(self, summary: dict[str, Any]) -> list[dict[str, Tensor]]:
        prefix = _PROMPT_PREFIX_TEMPLATE.encode(
            self.lm.embed,
            text_values=summary,
            soft_values={
                "table": self.table_tokens.to(self.lm.dtype),
                "col": self.column_tokens.to(self.lm.dtype),
            },
        )  # [P, D]
        return self.lm.prefill(prefix)


class _Projector(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_views: int = 8,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_views = num_views
        self.mlp = Sequential(
            Linear(in_channels, 4 * in_channels),
            GELU(),
            Linear(4 * in_channels, out_channels),
            GELU(),
            Linear(out_channels, out_channels),
        )
        # The encoder reads the context through `num_views` views, which the
        # language model reads as one token each, told apart by position:
        self.view_embed = Embedding(num_views, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x) + self.view_embed.weight


def _render_rows(
    x: TableTensor,  # [R, D]
    context: Tensor,  # [D_numerical, R_context]
    columns: list[str],
) -> list[str]:
    numerical = x.numerical.double().cpu().numpy()
    percentiles = _percentiles(
        context=context.double().cpu().numpy(),
        query=numerical,
    )

    # The rendered cells of each column, by column name:
    cells: dict[str, list[str]] = {}
    for name, values, ranks in zip(
        x.numerical_columns,
        numerical.T.tolist(),
        percentiles.T.tolist(),
    ):
        cells[name] = [
            f" {name}={_format_number(value)}"
            + (f" (p{rank})" if rank >= 0 else "")
            for value, rank in zip(values, ranks)
        ]

    for name, code, categories in zip(
        x.categorical_columns,
        x.categorical.code.T.tolist(),
        x.categorical.categories,
    ):
        values = [str(value) or _MISSING for value in categories.tolist()]
        cells[name] = [
            f" {name}={values[c] if c >= 0 else _MISSING}" for c in code
        ]

    return [
        " Query row:" + "".join(cells[name][i] for name in columns)
        for i in range(x.size(0))
    ]


def _format_number(value: float) -> str:
    if not np.isfinite(value):
        return _MISSING
    return np.format_float_positional(
        value,
        precision=4,
        unique=True,
        fractional=False,
        trim="-",
    )


def _percentiles(
    context: np.ndarray,  # [D, R_context]
    query: np.ndarray,  # [R, D]
) -> np.ndarray:  # [R, D]
    out = np.full(query.shape, -1, dtype=np.int64)
    for i, (column, values) in enumerate(zip(context, query.T)):
        column = column[np.isfinite(column)]
        if column.size == 0:
            continue
        finite = np.isfinite(values)
        below = (
            np.searchsorted(column, values[finite], side="left") / column.size
        )
        out[finite, i] = np.clip(np.round(100.0 * below), 0, 99)
    return out
