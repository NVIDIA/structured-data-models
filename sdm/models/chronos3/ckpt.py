# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import torch
from torch import Tensor


def _remap_ckpt(
    get_tensor: Callable[[str], Tensor], num_layers: int
) -> dict[str, Tensor]:
    out = {
        "reg_token": get_tensor("shared.weight")[1:2],
        "no_text_token": get_tensor("text.sentinel.weight"),
        "encoder.norm.weight": get_tensor("encoder.final_layer_norm.weight"),
    }
    for source, target in (
        ("input_patch_embedding", "patch_embedding"),
        ("frame.mlp", "frame"),
        ("output_patch_embedding", "head"),
    ):
        for upstream, local in (
            ("hidden_layer", "mlp.0"),
            ("output_layer", "mlp.2"),
            ("residual_layer", "res"),
        ):
            for suffix in ("weight", "bias"):
                out[f"{target}.{local}.{suffix}"] = get_tensor(
                    f"{source}.{upstream}.{suffix}"
                )
    for index in range(num_layers):
        source = f"encoder.block.{index}.layer"
        target = f"encoder.blocks.{index}"
        for axis, layer in (("time", 0), ("group", 1)):
            prefix = f"{source}.{layer}.self_attention"
            name = f"{target}.{axis}"
            norm = get_tensor(f"{source}.{layer}.layer_norm.weight")
            out[f"{name}.query_norm.weight"] = norm
            out[f"{name}.key_value_norm.weight"] = norm
            out[f"{name}.attn.qkv_lin.weight"] = torch.cat(
                [
                    get_tensor(f"{prefix}.{projection}.weight")
                    for projection in "qkv"
                ]
            )
            for upstream, local in (
                ("q_norm.weight", "query_transform.norm.weight"),
                ("k_norm.weight", "key_transform.norm.weight"),
                ("logn_gain", "query_scaling.gain"),
                ("o.weight", "out_lin.weight"),
            ):
                out[f"{name}.attn.{local}"] = get_tensor(
                    f"{prefix}.{upstream}"
                )
        out[f"{target}.signal"] = get_tensor(f"{source}.1.series_rope.signal")
        out[f"{target}.group.mlp.0.weight"] = get_tensor(
            f"{source}.2.layer_norm.weight"
        )
        out[f"{target}.group.mlp.1.weight"] = get_tensor(
            f"{source}.2.mlp.wi.weight"
        )
        out[f"{target}.group.mlp.3.weight"] = get_tensor(
            f"{source}.2.mlp.wo.weight"
        )
    return out
