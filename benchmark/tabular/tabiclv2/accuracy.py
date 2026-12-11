# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check optimization drift on bundled sklearn datasets without downloads."""

import argparse
import contextlib
import functools
import json
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_wine,
)
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

from benchmark.tabular.tabiclv2.experiments import adaptive_embedding
from benchmark.tabular.tabiclv2.kernels import install
from sdm import TableTensor
from sdm._kernels import eager_transformer
from sdm.models import TabICLv2


def predict(
    model: TabICLv2,
    context: TableTensor,
    target: TableTensor,
    query: TableTensor,
) -> torch.Tensor:
    return model(
        context,
        target,
        query,
        num_estimators=1,
        generator=torch.Generator(device="cuda").manual_seed(7),
    ).numerical.clone()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = []
    with torch.inference_mode():
        for task, datasets in (
            (
                "classification",
                (
                    ("breast_cancer", load_breast_cancer),
                    ("wine", load_wine),
                    ("digits", load_digits),
                ),
            ),
            ("regression", (("diabetes", load_diabetes),)),
        ):
            model = TabICLv2(task=task, device="cuda")
            for name, load in datasets:
                dataset = load()
                train, test = train_test_split(
                    np.arange(len(dataset.target)),
                    train_size=0.75,
                    random_state=42,
                    stratify=dataset.target
                    if task == "classification"
                    else None,
                )
                for kind in ("numerical", "categorical", "mixed"):
                    x = np.asarray(dataset.data, dtype=np.float32)
                    frame = pd.DataFrame(x)
                    cats = (
                        x.shape[1]
                        if kind == "categorical"
                        else x.shape[1] // 2
                        if kind == "mixed"
                        else 0
                    )
                    for column in range(cats):
                        edges = np.quantile(
                            x[train, column], np.linspace(0, 1, 9)[1:-1]
                        )
                        frame[column] = pd.Categorical(
                            np.searchsorted(edges, x[:, column])
                        )
                    stypes = {
                        str(c): "categorical" if c < cats else "numerical"
                        for c in range(x.shape[1])
                    }
                    frame.columns = list(stypes)
                    table = TableTensor.from_pandas(
                        frame, stypes=stypes, device="cuda"
                    )
                    target = TableTensor.from_columns(
                        {"y": dataset.target[train]},
                        stypes={
                            "y": "categorical"
                            if task == "classification"
                            else "numerical"
                        },
                        device="cuda",
                    )
                    fn = functools.partial(
                        predict, model, table[train], target, table[test]
                    )
                    with patch.object(eager_transformer, "_native", None):
                        oracle = fn().float()
                    reference = None
                    for variant, ops in (
                        ("baseline", []),
                        ("promoted", []),
                        ("direct", ["dispatch"]),
                        (
                            "kernels-direct",
                            ["norm", "rope", "qass", "dispatch"],
                        ),
                        (
                            "adaptive-fused",
                            [
                                "norm",
                                "rope",
                                "qass",
                                "dispatch",
                                "residual",
                                "ffn",
                            ],
                        ),
                    ):
                        originals = [
                            (module, module.forward)
                            for module in model.modules()
                        ]
                        try:
                            with (
                                contextlib.ExitStack() as stack,
                                torch.autocast("cuda", dtype=torch.float16),
                            ):
                                if variant != "promoted":
                                    stack.enter_context(
                                        patch.object(
                                            eager_transformer, "_native", None
                                        )
                                    )
                                if ops:
                                    install(model, ops)
                                if variant.startswith("adaptive"):
                                    embedding = model.models[
                                        task
                                    ].row_embedding
                                    stack.enter_context(
                                        patch.object(
                                            embedding,
                                            "forward",
                                            functools.partial(
                                                types.MethodType(
                                                    adaptive_embedding,
                                                    embedding,
                                                ),
                                                original=embedding.forward,
                                            ),
                                        )
                                    )
                                torch.clear_autocast_cache()
                                output = fn().float()
                                if reference is None:
                                    reference = output
                                row: dict[str, Any] = {
                                    "dataset": name,
                                    "task": task,
                                    "features": kind,
                                    "variant": variant,
                                    "rows_context": len(train),
                                    "rows_query": len(test),
                                    "columns": x.shape[1],
                                    "max_abs_vs_original_fp16": (
                                        output - reference
                                    )
                                    .abs()
                                    .max()
                                    .item(),
                                    "rms_vs_fp32": (output - oracle)
                                    .square()
                                    .mean()
                                    .sqrt()
                                    .item(),
                                }
                                values = output.cpu().numpy()
                                if task == "classification":
                                    row.update(
                                        accuracy=accuracy_score(
                                            dataset.target[test],
                                            values.argmax(-1),
                                        ),
                                        log_loss=log_loss(
                                            dataset.target[test], values
                                        ),
                                        prediction_agreement=(
                                            output.argmax(-1)
                                            == reference.argmax(-1)
                                        )
                                        .float()
                                        .mean()
                                        .item(),
                                    )
                                else:
                                    median = values[:, 499]
                                    row.update(
                                        rmse=root_mean_squared_error(
                                            dataset.target[test], median
                                        ),
                                        mae=mean_absolute_error(
                                            dataset.target[test], median
                                        ),
                                    )
                                report.append(row)
                                print(json.dumps(row), flush=True)
                        finally:
                            for module, original in originals:
                                module.forward = original
                            torch.clear_autocast_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
