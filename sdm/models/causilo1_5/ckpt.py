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

import re

from torch import Tensor

# Upstream `AttentionLayer` names to `Causilo1_5TransformerBlock` names
_ATTN_LAYER_NAME_MAP = {
    "attention.projection.": "attn.qkv_lin.",
    "attention.output.": "attn.out_lin.",
    "attention.scaling.length.": "attn.query_scaling.scale.",
    "attention.scaling.content.": "attn.query_scaling.gate.",
    "feedforward.value.": "mlp.1.up_lin.",
    "feedforward.gate.": "mlp.1.gate_lin.",
    "feedforward.output.": "mlp.1.down_lin.",
    "feedforward_norm.": "mlp.0.",
}


def _remap_layer(
    key: str,
    prefix: str,
    tail: str,
    value: Tensor,
) -> dict[str, Tensor]:
    if tail.startswith("attention_norm."):
        # One norm for queries, keys and values.
        tail = tail.removeprefix("attention_norm.")
        return {
            f"{prefix}query_norm.{tail}": value,
            f"{prefix}key_value_norm.{tail}": value,
        }
    for old, new in _ATTN_LAYER_NAME_MAP.items():
        if tail.startswith(old):
            return {prefix + new + tail.removeprefix(old): value}
    raise ValueError(f"Unexpected checkpoint parameter '{key}'")


def remap_ckpt(  # noqa: D103
    ckpt: dict[str, Tensor],
    is_classifier: bool,
) -> dict[str, Tensor]:
    ckpt = dict(ckpt)
    out: dict[str, Tensor] = {}

    for source, target in (
        ("feature_embedding.target.projection", "row_embedding"),
        ("prediction.target.projection", "icl_block"),
    ):
        weight = ckpt.pop(f"{source}.weight")
        bias = ckpt.pop(f"{source}.bias")
        if is_classifier:
            # One-hot classes through a linear layer: the embedding's rows are
            # the weight's columns plus the bias.
            out[f"{target}.y_emb.weight"] = weight.t() + bias
        else:
            out[f"{target}.y_lin.weight"] = weight
            out[f"{target}.y_lin.bias"] = bias

    for key, value in ckpt.items():
        if key == "feature_embedding.frequencies":
            out["row_embedding.cell_embedding.freq"] = value.flatten()

        elif key == "feature_embedding.rank_frequencies":
            out["row_embedding.cell_embedding.rank_freq"] = value.flatten()

        elif key == "feature_embedding.missing":
            out["row_embedding.cell_embedding.nan_lin.weight"] = value.t()

        elif key.startswith("feature_embedding.projection."):
            out[
                key.replace(
                    "feature_embedding.projection",
                    "row_embedding.cell_embedding.lin",
                )
            ] = value

        elif key == "row.latents":
            out["row_embedding.readout_token"] = value

        elif key.startswith("row.output_norm."):
            out[key.replace("row.output_norm", "row_embedding.norm")] = value

        elif key.startswith("prediction.head.normalize."):
            out[key.replace("prediction.head.normalize", "icl_block.norm")] = (
                value
            )

        elif key.startswith("prediction.head.hidden."):
            out[key.replace("prediction.head.hidden", "icl_block.head.0")] = (
                value
            )

        elif key.startswith("prediction.head.output."):
            out[key.replace("prediction.head.output", "icl_block.head.2")] = (
                value
            )

        elif match := re.fullmatch(r"columns\.layers\.(\d+)\.latents", key):
            layer = match.group(1)
            out[f"row_embedding.col_blocks.{layer}.inducing_points"] = value

        elif match := re.fullmatch(
            r"columns\.layers\.(\d+)\.(gather|broadcast)\.(.+)", key
        ):
            layer, name, tail = match.groups()
            block = {"gather": "inducing_block", "broadcast": "output_block"}
            out |= _remap_layer(
                key=key,
                prefix=f"row_embedding.col_blocks.{layer}.{block[name]}.",
                tail=tail,
                value=value,
            )

        elif match := re.fullmatch(
            r"row\.layers\.(\d+)\.(gather|broadcast)(_norm)?\.(.+)", key
        ):
            # Attention without a feed-forward, named without `attention`.
            layer, name, norm, tail = match.groups()
            out |= _remap_layer(
                key=key,
                prefix=f"row_embedding.row_blocks.{layer}.{name}.",
                tail=f"attention{norm or ''}.{tail}",
                value=value,
            )

        elif match := re.fullmatch(
            r"row\.layers\.(\d+)\.(feedforward.+)", key
        ):
            # The feed-forward of the readout tokens.
            layer, tail = match.groups()
            out |= _remap_layer(
                key=key,
                prefix=f"row_embedding.row_blocks.{layer}.",
                tail=tail,
                value=value,
            )

        elif match := re.fullmatch(r"prediction\.layers\.(\d+)\.(.+)", key):
            layer, tail = match.groups()
            out |= _remap_layer(key, f"icl_block.layers.{layer}.", tail, value)

        else:
            raise ValueError(f"Unexpected checkpoint parameter '{key}'")

    return out
