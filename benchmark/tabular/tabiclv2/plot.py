# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plot the recorded GB10 numerical-feature model measurements."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def load(name: str) -> dict[tuple[int, int], dict[str, Any]]:
    report = json.loads((Path(__file__).parent / "results" / name).read_text())
    return {
        (case["rows"], case["columns"]): case
        for case in report["cases"]
        if case["kind"] == "numerical"
    }


def main() -> None:
    baseline = load("baseline.json") | load("wide-baseline.json")
    optimized = load("eager-kernels/public-promoted.json")
    shapes = [
        (512, 16),
        (512, 64),
        (2048, 16),
        (2048, 64),
        (8192, 16),
        (8192, 64),
        (2048, 256),
    ]
    positions = np.arange(len(shapes))
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True, layout="constrained"
    )
    for ax, metric, ylabel in zip(
        axes,
        ("median_ms", "incremental_peak_mib"),
        ("Model latency (ms)", "Incremental peak allocation (MiB)"),
        strict=True,
    ):
        for offset, label, cases, key, color in (
            (-0.25, "Original SDM", baseline, "sdm_raw", "#8495a7"),
            (0, "Upstream", baseline, "upstream_raw", "#d89452"),
            (
                0.25,
                "Optimized SDM (default)",
                optimized,
                "sdm_raw",
                "#168a83",
            ),
        ):
            values = [cases[shape][key][metric] for shape in shapes]
            ax.bar(
                positions + offset,
                values,
                width=0.24,
                label=label,
                color=color,
            )
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", ncols=1, frameon=False)
    axes[0].set_title("TabICLv2 · GB10 · eager FP16 autocast · one estimator")
    axes[1].set_xticks(
        positions, [f"{rows:,} x {cols}" for rows, cols in shapes]
    )
    axes[1].set_xlabel(
        "Total rows x feature columns (75% context / 25% query)"
    )
    fig.savefig(Path(__file__).parent / "runtime.svg")
    fig.savefig(Path(__file__).parent / "runtime.png", dpi=150)


if __name__ == "__main__":
    main()
