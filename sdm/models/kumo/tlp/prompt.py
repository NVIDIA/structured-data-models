# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from collections.abc import Callable, Iterator
from typing import Any

import torch
from jinja2 import Environment, StrictUndefined, Template, UndefinedError
from torch import Tensor

_SOFT_TOKEN_PLACEHOLDER = re.compile(r"<\$(\w+)\$>")
_SOFT_TOKEN_START, _SOFT_TOKEN_END = "\ue000", "\ue001"
_SOFT_TOKEN = re.compile(f"{_SOFT_TOKEN_START}(\\w+){_SOFT_TOKEN_END}")
_REMOVE_DELIMITERS = str.maketrans("", "", _SOFT_TOKEN_START + _SOFT_TOKEN_END)


def _literal(value: Any) -> str:
    return str(value).translate(_REMOVE_DELIMITERS)


_JINJA_ENV = Environment(
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    finalize=_literal,
)


# A Jinja template whose ``<$name$>`` slots are filled with embeddings rather
# than text. Text values are inserted literally, so they never form slots.
class _Prompt:
    def __init__(self, template: str) -> None:
        self.template = _JINJA_ENV.from_string(
            _SOFT_TOKEN_PLACEHOLDER.sub(
                f"{_SOFT_TOKEN_START}\\1{_SOFT_TOKEN_END}", template
            )
        )

    def encode(
        self,
        embed_text: Callable[[str], Tensor],
        text_values: dict[str, Any] | None = None,
        soft_values: dict[str, Tensor] | None = None,
    ) -> Tensor:  # [L, D]
        text_values = text_values or {}
        soft_values = soft_values or {}

        text = _render_text(self.template, text_values)
        segments = []
        for run, name in _split_soft_tokens(text):
            if run:
                segments.append(embed_text(run))
            if name is not None:
                segments.append(_render_soft(name, soft_values))
        return torch.cat(segments, dim=0)


def _split_soft_tokens(text: str) -> Iterator[tuple[str, str | None]]:
    end = 0
    for match in _SOFT_TOKEN.finditer(text):
        yield text[end : match.start()], match.group(1)
        end = match.end()
    yield text[end:], None


def _render_text(template: Template, text_values: dict[str, Any]) -> str:
    try:
        return template.render(text_values)
    except UndefinedError as e:
        raise KeyError(f"Missing value in prompt: {e}") from e


def _render_soft(name: str, soft_values: dict[str, Tensor]) -> Tensor:
    if (value := soft_values.get(name)) is not None:
        return value
    raise KeyError(f"Missing value for soft token '{name}' in prompt")
