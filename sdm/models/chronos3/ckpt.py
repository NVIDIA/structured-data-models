# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import Tensor

from sdm.models.chronos3.block import pair_speeds
from sdm.models.chronos3.head import quantile_increments


def remap_ckpt(ckpt: dict[str, Tensor]) -> dict[str, Tensor]:  # noqa: D103
    ckpt = {key: value.float() for key, value in ckpt.items()}
    out = {
        "reg_token": ckpt["shared.weight"][1],
        "no_text_token": ckpt["text.sentinel.weight"][0],
        "icl_block.norm.weight": ckpt["encoder.final_layer_norm.weight"],
    }
    for source, target in (
        ("input_patch_embedding", "patch_embedding"),
        ("frame.mlp", "frame_embedding"),
        ("output_patch_embedding", "head"),
    ):
        for upstream, local in (
            ("hidden_layer", "mlp.0"),
            ("output_layer", "mlp.2"),
            ("residual_layer", "res"),
        ):
            for suffix in ("weight", "bias"):
                out[f"{target}.{local}.{suffix}"] = ckpt[
                    f"{source}.{upstream}.{suffix}"
                ]

    device = out["reg_token"].device
    speeds = pair_speeds(64, 10_000).to(device)
    # Upstream rotates the channel pairs (i, i + 32) of a head with even i by
    # time and with odd i by series phase. Reordering query and key channels
    # leaves attention unchanged and makes the rotated pairs lead, as pairs
    # (i, i + 16):
    even = torch.arange(0, 32, 2, device=device)
    odd = even + 1
    orders = {
        "time": torch.cat([even, even + 32, odd, odd + 32]),
        "group": torch.cat([odd, odd + 32, even, even + 32]),
    }
    num_layers = 1 + max(
        int(key.split(".")[2])
        for key in ckpt
        if key.startswith("encoder.") and key.split(".")[2].isdigit()
    )
    for layer in range(num_layers):
        prefix = f"encoder.block.{layer}.layer"
        for index, block, ref in ((0, "time", 129), (1, "group", 16)):
            source = f"{prefix}.{index}"
            attention = f"{source}.self_attention"
            target = f"icl_block.{block}_blocks.{layer}"
            norm = ckpt[f"{source}.layer_norm.weight"]
            out[f"{target}.query_norm.weight"] = norm
            out[f"{target}.key_value_norm.weight"] = norm
            order = orders[block]
            weights = [ckpt[f"{attention}.{name}.weight"] for name in "qkv"]
            for i in range(2):  # Query and key rows of shape [H * 64, C]:
                weights[i] = weights[i].unflatten(0, (-1, 64))[:, order]
                weights[i] = weights[i].flatten(0, 1)
            out[f"{target}.attn.qkv_lin.weight"] = torch.cat(weights)
            out[f"{target}.attn.out_lin.weight"] = ckpt[
                f"{attention}.o.weight"
            ]
            for side, key in (("query", "q"), ("key", "k")):
                weight = ckpt[f"{attention}.{key}_norm.weight"][order]
                if block == "time":
                    transform = f"{target}.attn.{side}_transform"
                    out[f"{transform}.norm.weight"] = weight
                    out[f"{transform}.rope.inv_freq"] = speeds[0::2]
                else:
                    out[f"{target}.attn.{side}_transform.weight"] = weight
            # log(n) / log(ref) scaling with a learned gain per head:
            out[f"{target}.attn.query_scaling.head_scale"] = ckpt[
                f"{attention}.logn_gain"
            ] / math.log(ref)

        target = f"icl_block.group_blocks.{layer}"
        out[f"{target}.series_phase.signal"] = ckpt[
            f"{prefix}.1.series_rope.signal"
        ]
        out[f"{target}.series_phase.speeds"] = speeds[1::2]
        out[f"{target}.mlp.0.weight"] = ckpt[f"{prefix}.2.layer_norm.weight"]
        out[f"{target}.mlp.1.weight"] = ckpt[f"{prefix}.2.mlp.wi.weight"]
        out[f"{target}.mlp.3.weight"] = ckpt[f"{prefix}.2.mlp.wo.weight"]

    out["head.increments"] = quantile_increments().to(device)
    return out
