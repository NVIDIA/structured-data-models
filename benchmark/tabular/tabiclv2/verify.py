# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare current and chunked predictions to a trusted local Git revision."""

import argparse
import contextlib
import functools
import json
import subprocess
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor

import sdm._kernels.eager_transformer as eager_kernels
import sdm.processing as sp
import sdm.processing.categorical.align as align_module
from benchmark.tabular.tabiclv2.experiments import stack_embedding
from benchmark.tabular.tabiclv2.runtime import make_data, upstream_model
from sdm import TableTensor
from sdm.models import TabICLv2


def explicit_self_attention(fn: Callable[..., Any]) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("key_value") is None:
            kwargs["key_value"] = kwargs["query"]
        return fn(*args, **kwargs)

    return call


def error(actual: Tensor, expected: Tensor) -> dict[str, float]:
    delta = actual - expected
    return {
        "max_abs": delta.abs().max().item(),
        "rms": delta.square().mean().sqrt().item(),
    }


def predict(
    model: TabICLv2, table: TableTensor, target: TableTensor
) -> Tensor:
    return model(
        table[:384],
        target,
        table[384:],
        num_estimators=1,
        generator=torch.Generator(device="cuda").manual_seed(7),
    ).numerical.clone()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="b2c4da85e")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = subprocess.check_output(
        [
            "git",
            "show",
            f"{args.revision}:sdm/processing/categorical/align.py",
        ],
        text=True,
    )
    namespace = dict(vars(align_module))
    # Reuse current tensor/join primitives with the historical class.
    # Registering the whole historical module would duplicate its custom ops.
    exec(
        source[
            source.index("class AlignCategories") : source.index(
                "\ndef _flatten_strings"
            )
        ],
        namespace,
    )
    old_align = namespace["AlignCategories"]
    torch.set_num_threads(4)
    report = []
    with torch.inference_mode():
        for task in ("classification", "regression"):
            model = TabICLv2(task=task, device="cuda")
            core = model.models[task]
            embedding = core.row_embedding
            upstream, config = upstream_model(task)
            for group in (
                config.COL_CONFIG,
                config.ROW_CONFIG,
                config.ICL_CONFIG,
            ):
                group.update({"use_amp": False})
            for kind in ("numerical", "categorical", "mixed"):
                table, x, y = make_data(512, 16, kind, 256, 3)
                y = (
                    y[:, :384]
                    if task == "classification"
                    else x[:, :384, 0] + 0.1 * x[:, :384, -1]
                )
                target = TableTensor.from_columns(
                    {"y": y[0].cpu().numpy()},
                    stypes={
                        "y": "categorical"
                        if task == "classification"
                        else "numerical"
                    },
                    device="cuda",
                )
                run = functools.partial(predict, model, table, target)
                outputs = {}
                for precision in ("fp32", "fp16"):
                    with torch.autocast(
                        "cuda",
                        dtype=torch.float16,
                        enabled=precision == "fp16",
                    ):
                        with contextlib.ExitStack() as stack:
                            stack.enter_context(patch.object(eager_kernels, "_native", None))
                            stack.enter_context(
                                patch.object(sp, "AlignCategories", old_align)
                            )
                            for layer in embedding.row_layers:
                                stack.enter_context(
                                    patch.object(
                                        layer,
                                        "forward",
                                        explicit_self_attention(layer.forward),
                                    )
                                )
                            old = run()
                        current = run()
                        with patch.object(
                            embedding,
                            "forward",
                            functools.partial(
                                types.MethodType(stack_embedding, embedding),
                                column_chunk=8,
                                row_chunk=128,
                            ),
                        ):
                            chunked = run()
                        outputs[precision] = old
                        if precision == "fp32":
                            # Regression outputs are in original target units.
                            scale = max(1.0, y.float().std().item())
                            torch.testing.assert_close(
                                current / scale,
                                old / scale,
                                atol=3e-5,
                                rtol=3e-4,
                            )
                            torch.testing.assert_close(
                                chunked / scale,
                                old / scale,
                                atol=3e-5,
                                rtol=3e-4,
                            )
                        row = {
                            "task": task,
                            "kind": kind,
                            "precision": precision,
                            "current_vs_original": error(current, old),
                            "stack_vs_original": error(chunked, old),
                        }
                        if precision == "fp16":
                            oracle = outputs["fp32"]
                            row.update(
                                original_vs_fp32=error(old, oracle),
                                current_vs_fp32=error(current, oracle),
                                stack_vs_fp32=error(chunked, oracle),
                            )
                        report.append(row)
                expected = upstream(x, y, inference_config=config).float()
                actual = core(
                    x, y, num_classes=10 if task == "classification" else None
                ).float()[..., : expected.size(-1)]
                torch.testing.assert_close(
                    actual, expected, atol=3e-4, rtol=3e-4
                )
                report.append(
                    {
                        "task": task,
                        "kind": kind,
                        "precision": "fp32",
                        "upstream_raw_max_abs": error(actual, expected)[
                            "max_abs"
                        ],
                    }
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "original_revision": args.revision,
                "rows": 512,
                "columns": 16,
                "context_rows": 384,
                "classes": 3,
                "feature_categories": 256,
                "column_chunk": 8,
                "row_chunk": 128,
                "cases": report,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "FP32 parity checks passed; FP16 differences are recorded in",
        args.output,
    )


if __name__ == "__main__":
    main()
