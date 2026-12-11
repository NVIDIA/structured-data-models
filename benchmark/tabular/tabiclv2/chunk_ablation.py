# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Separate chunk sizing, stack scheduling and fused embedding kernels."""

import argparse
import contextlib
import functools
import json
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from benchmark.tabular.tabiclv2.experiments import stack_embedding
from benchmark.tabular.tabiclv2.runtime import make_data, measure
from sdm._kernels import eager_transformer
from sdm.models import TabICLv2


def force_limit(fn: Callable[..., Any], limit: int) -> Callable[..., Any]:
    def forward(*args: Any, **kwargs: Any) -> Any:
        kwargs["batch_size_limit"] = limit
        return fn(*args, **kwargs)

    return forward


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[2048, 50_000, 100_000]
    )
    parser.add_argument("--columns", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    core = TabICLv2(task="classification", device="cuda").models[
        "classification"
    ]
    embedding = core.row_embedding
    report = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for rows in args.rows:
            table, x, y = make_data(rows, args.columns, "numerical", 0, 2)
            del table
            y = y[:, : rows * 3 // 4]
            cells = torch.cuda.get_device_properties(x.device).L2_cache_size
            cells //= 3 * embedding.lin.out_features * 2
            columns = max(8, min(args.columns, cells // rows))
            row_chunk = min(512, max(128, cells // (2 * args.columns)))
            for fused in (False, True):
                for schedule in ("layerwise-auto", "layerwise-small", "stack"):
                    print(
                        f"Starting {rows} fused={fused} {schedule}", flush=True
                    )
                    with contextlib.ExitStack() as stack:
                        if not fused:
                            stack.enter_context(
                                patch.object(
                                    eager_transformer, "_native", None
                                )
                            )
                        if schedule == "stack":
                            run = functools.partial(
                                types.MethodType(stack_embedding, embedding),
                                x,
                                y,
                                num_classes=10,
                                column_chunk=columns,
                                row_chunk=row_chunk,
                            )
                        else:
                            # This disables the stack path without sampling:
                            # context length cannot exceed the total rows.
                            run = functools.partial(
                                embedding, x, y, num_classes=10, max_keys=rows
                            )
                            if schedule == "layerwise-small":
                                for layer in embedding.col_layers:
                                    stack.enter_context(
                                        patch.object(
                                            layer,
                                            "forward",
                                            force_limit(
                                                layer.forward, columns
                                            ),
                                        )
                                    )
                                for layer in embedding.row_layers:
                                    stack.enter_context(
                                        patch.object(
                                            layer,
                                            "forward",
                                            force_limit(
                                                layer.forward, row_chunk
                                            ),
                                        )
                                    )
                        torch.clear_autocast_cache()
                        result = measure(run, args.repeats)
                        row = {
                            "rows": rows,
                            "columns": args.columns,
                            "fused": fused,
                            "schedule": schedule,
                            "column_chunk": columns,
                            "row_chunk": row_chunk,
                            **result,
                        }
                        report.append(row)
                        args.output.write_text(
                            json.dumps(report, indent=2) + "\n"
                        )
                        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
