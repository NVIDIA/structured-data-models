# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sdm._attention.backends.base import AttentionBackend
from sdm._attention.backends.fp8 import FP8AttentionBackend


@AttentionBackend.register("fp8_query_scale")
class FP8QueryScaleAttentionBackend(FP8AttentionBackend):
    r"""FP8 attention with fitted query scales from
    `"Attention Quantization for Tabular Foundation Models"
    <https://arxiv.org/abs/2609.13031>`_.

    Reusing per-head scales from context rows keeps query quantization
    independent of how prediction rows are batched. If no fitted scales are
    available, compute them per call.

    Args:
        plain_kv: How to handle plain keys and values, as in
            :class:`FP8AttentionBackend`. Defaults to ``"quantize"``.
    """  # noqa: D205

    use_query_scale = True
