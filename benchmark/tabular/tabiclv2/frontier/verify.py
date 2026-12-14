# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check optimization drift on bundled sklearn datasets without downloads."""

import argparse
import functools
import json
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
    parser.add_argument("--rows", type=int)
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
                if args.rows is not None:
                    # Preserve the source train/test split while enlarging it.
                    rng = np.random.default_rng(2026)
                    context_rows = args.rows * 3 // 4
                    train = rng.choice(train, context_rows, replace=True)
                    test = rng.choice(
                        test, args.rows - context_rows, replace=True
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
                    row: dict[str, Any] = {
                        "dataset": name,
                        "task": task,
                        "features": kind,
                    }
                    with torch.autocast("cuda", dtype=torch.float16):
                        output = fn().float()
                    with patch.object(eager_transformer, "_native", None):
                        oracle = fn().float()
                    row["rms_vs_fp32"] = (
                        (output - oracle).square().mean().sqrt().item()
                    )
                    values = output.cpu().numpy()
                    if task == "classification":
                        row.update(
                            accuracy=accuracy_score(
                                dataset.target[test], values.argmax(-1)
                            ),
                            log_loss=log_loss(dataset.target[test], values),
                        )
                    else:
                        row.update(
                            rmse=root_mean_squared_error(
                                dataset.target[test], values[:, 499]
                            ),
                            mae=mean_absolute_error(
                                dataset.target[test], values[:, 499]
                            ),
                        )
                    print(json.dumps(row), flush=True)
                    if args.rows is not None:
                        row.update(
                            context_rows=len(train), query_rows=len(test)
                        )
                    if args.rows is not None and task == "regression":
                        row["output_format"] = "median"
                        row["output"] = values[:, 499].tolist()
                    else:
                        row["output"] = values.tolist()
                    report.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
