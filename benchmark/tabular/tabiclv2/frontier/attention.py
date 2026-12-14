# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare installed eager SDPA kernels on TabICLv2 attention shapes."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark.tabular.tabiclv2.runtime import measure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    results = []
    with torch.inference_mode():
        for batch, queries, keys, channels in (
            (16, 128, 384, 16),
            (16, 512, 128, 16),
            (256, 68, 68, 16),
            (1, 128, 96, 64),
            (1, 2048, 1536, 64),
            (1, 8192, 6144, 64),
            (1, 50_000, 37_500, 64),
            (1, 100_000, 75_000, 64),
        ):
            # Projections produce token-major tensors with strided head views.
            q = torch.randn(
                batch, queries, 8, channels, device="cuda", dtype=torch.float16
            ).transpose(1, 2)
            k = torch.randn(
                batch, keys, 8, channels, device="cuda", dtype=torch.float16
            ).transpose(1, 2)
            v = torch.randn_like(k)
            reference = F.scaled_dot_product_attention(q, k, v)
            for backend in (
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
            ):
                row: dict[str, Any] = {
                    "shape": [batch, queries, keys, channels],
                    "backend": backend.name,
                }
                try:
                    with sdpa_kernel(backend):
                        actual = F.scaled_dot_product_attention(q, k, v)
                        row["max_abs"] = (
                            (actual - reference).abs().max().item()
                        )
                        row.update(
                            measure(
                                lambda q=q, k=k, v=v: (
                                    F.scaled_dot_product_attention(q, k, v)
                                ),
                                args.repeats,
                            )
                        )
                except RuntimeError as error:
                    row["error"] = str(error)
                results.append(row)
                args.output.write_text(json.dumps(results, indent=2) + "\n")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
