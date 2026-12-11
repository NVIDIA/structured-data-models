# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Write the TabArena and BeyondArena table shapes to ``presets.py``.

Runs every split of the real benchmarks on CPU with a recording model in place
of KumoTabular, so the shapes are those after AutoGluon's preprocessing.
"""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from tabarena.benchmark.experiment import (
    BeyondArenaExperimentBundle,
    TabArenaV0pt1ExperimentBundle,
)
from tabarena.contexts import BeyondArenaContext, TabArenaContext
from tabarena.utils.config_utils import ConfigGenerator

import sdm
from benchmark.tabular.model import SDMModel

records: list[dict[str, Any]] = []


def missing(df: pd.DataFrame) -> float:
    return round(float(df.isna().to_numpy().mean()), 4) if df.size else 0.0


class Recorder(SDMModel):
    ag_key = "SYNTHETIC-RECORDER"
    ag_name = "SyntheticRecorder"
    default_num_estimators = 1
    default_num_gpus = 0
    minimum_num_gpus = 0

    @staticmethod
    def _create_model(task, device):
        raise NotImplementedError

    def _fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> None:
        X = self.preprocess(X, y=y)
        stypes = sdm.infer_stypes(X)
        numerical = [c for c, s in stypes.items() if s == "numerical"]
        categorical = [c for c, s in stypes.items() if s == "categorical"]
        assert len(numerical) + len(categorical) == X.shape[1]
        cardinalities = Counter(X[c].nunique() for c in categorical)
        records.append(
            {
                "context_rows": len(X),
                "numerical_cols": len(numerical),
                "cardinalities": dict(sorted(cardinalities.items())),
                "problem_type": self.problem_type,
                "num_classes": self.num_classes,
                "numerical_missing": missing(X[numerical]),
                "categorical_missing": missing(X[categorical]),
            }
        )

    def _predict_proba(self, X: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        records[-1]["test_rows"] = len(X)
        if self.problem_type == REGRESSION:
            return np.zeros(len(X))
        return self._convert_proba_to_unified_form(
            np.full((len(X), self.num_classes), 1 / self.num_classes),
        )

    def get_device(self) -> str:
        return "cpu"


def similar(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Same dataset, and rows and columns within 5%."""
    return a["dataset"] == b["dataset"] and all(
        abs(a[k] - b[k]) <= 0.05 * b[k]
        for k in ("context_rows", "test_rows", "num_cols")
    )


def preset(shape: dict[str, Any]) -> dict[str, Any]:
    """The keys that differ from the defaults of ``main.py``."""
    keep = {
        key: shape[key]
        for key in ("context_rows", "test_rows", "numerical_cols")
    }
    if shape["cardinalities"]:
        keep["cardinalities"] = shape["cardinalities"]
    if shape["problem_type"] != BINARY:
        keep["problem_type"] = shape["problem_type"]
    if shape["problem_type"] == MULTICLASS:
        keep["num_classes"] = shape["num_classes"]
    for key in ("numerical_missing", "categorical_missing"):
        if shape[key] > 0:
            keep[key] = shape[key]
    return keep


suites = {
    "TABARENA": (TabArenaV0pt1ExperimentBundle, TabArenaContext(), None),
    "BEYONDARENA": (
        BeyondArenaExperimentBundle,
        BeyondArenaContext(),
        ["core"],
    ),
}
generator = ConfigGenerator(
    search_space={},
    model_cls=Recorder,
    manual_configs=[{}],
)
lines = [
    "# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & "
    "AFFILIATES. All rights reserved.",
    "# SPDX-License-Identifier: Apache-2.0",
    "",
    '"""TabArena and BeyondArena table shapes from extract_shapes.py."""',
    "",
    "# ruff: noqa: E501",
    "# fmt: off",
]
for suite, (bundle, context, subset) in suites.items():
    experiments = bundle(
        models=[(generator, 0)],
        outer_experiments=True,
    ).build_experiments()
    shapes = []
    for job in context.build_jobs(experiments=experiments, subset=subset):
        context.run_jobs(jobs=[job], expname=None, register=False)
        split = f"r{job.task.repeat}f{job.task.fold}"
        record = records[-1]
        record["num_cols"] = record["numerical_cols"] + sum(
            record["cardinalities"].values()
        )
        shapes.append({"dataset": job.task.dataset, "split": split, **record})

    # Keep the largest split of every group of similar splits.
    kept: list[dict[str, Any]] = []
    for shape in sorted(
        shapes, key=lambda s: (s["dataset"], -s["context_rows"])
    ):
        if not any(similar(shape, k) for k in kept):
            kept.append(shape)
    counts = Counter(shape["dataset"] for shape in kept)
    lines.append(f"{suite}_PRESETS = {{")
    for shape in kept:
        name = shape["dataset"]
        if counts[name] > 1:
            name = f"{name}/{shape['split']}"
        line = f"    {name!r}: {preset(shape)!r},"
        lines.append(line.replace("'", '"'))
    lines += ["}", ""]
path = Path(__file__).parent / "presets.py"
path.write_text("\n".join(lines).rstrip() + "\n")
