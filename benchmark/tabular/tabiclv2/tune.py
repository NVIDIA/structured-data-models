# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sweep full-stack chunk sizes using resident pretrained weights."""

import argparse
import functools
import json
import types
from pathlib import Path
from unittest.mock import patch

import torch

from benchmark.tabular.tabiclv2.experiments import stack_embedding
from benchmark.tabular.tabiclv2.runtime import make_data, measure
from sdm.models import TabICLv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["512x64", "2048x64", "8192x64", "2048x256", "32768x16"],
    )
    parser.add_argument(
        "--column-chunks", type=int, nargs="+", default=[8, 16, 32, 64]
    )
    parser.add_argument(
        "--row-chunks", type=int, nargs="+", default=[128, 512, 2048]
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = TabICLv2(task="classification", device="cuda")
    embedding = model.models["classification"].row_embedding
    results = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for shape in args.shapes:
            rows, columns = map(int, shape.split("x"))
            _, x, y = make_data(rows, columns, "numerical", 0, 2)
            fn = functools.partial(
                model.models["classification"],
                x,
                y[:, : rows * 3 // 4],
                num_classes=10,
            )
            results.append(
                {
                    "rows": rows,
                    "columns": columns,
                    "variant": "baseline",
                    **measure(fn, args.repeats),
                }
            )
            for col in args.column_chunks:
                for row in args.row_chunks:
                    with patch.object(
                        embedding,
                        "forward",
                        functools.partial(
                            types.MethodType(stack_embedding, embedding),
                            column_chunk=col,
                            row_chunk=row,
                        ),
                    ):
                        result = {
                            "rows": rows,
                            "columns": columns,
                            "variant": "stack",
                            "column_chunk": col,
                            "row_chunk": row,
                            **measure(fn, args.repeats),
                        }
                    results.append(result)
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(
                        json.dumps(results, indent=2) + "\n"
                    )
                    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
