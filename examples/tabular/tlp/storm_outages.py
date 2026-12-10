# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TLP on the storm_outages case study.

Predict how many of a US county's electricity customers newly lose power
within six hours, from a table of the county's size and outage record. Each
test row also comes with its event's text: a severe weather warning with its
counties' names withheld, or a statement that none is in effect.
`KumoLabsTLP` reads the table alone, with the table's descriptions (of the
table, its columns and its classes), and with those plus each row's event
text. `KumoTabular`, the unadapted tabular foundation model TLP builds on,
reads the table alone.

Error is 1 - macro one-vs-rest AUROC over the test rows (none, minor, major),
the mean over seeds for each context size k, and over a band's k. Intervals
are 95% percentile intervals over 2,000 resamples of whole events (the rows
of an event share its text), paired where two methods are compared.

NOTE: The KumoLabsTLP model slightly underperforms on this case study compared
to the figures in the paper, which uses an early unpublished version of the
model. The uplift against the baseline tabular foundation model persists in
spite of this.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch

import sdm

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, default=Path("data"))
parser.add_argument(
    "--k",
    type=int,
    action="append",
    help="Context size; repeat to run several (default: 4 to 8,192).",
)
parser.add_argument(
    "--seed",
    type=int,
    action="append",
    help="Seed; repeat to run several (default: 0, 1 and 2).",
)
parser.add_argument("--batch-size", type=int, default=256)
args = parser.parse_args()
sizes = args.k or [2**i for i in range(2, 14)]
seeds = args.seed or [0, 1, 2]


def sample_context(labels: pd.Series, size: int, seed: int) -> np.ndarray:
    """Positions of a class-stratified sample of ``size`` rows.

    Each class keeps its share of the rows, with at least one row.
    """
    counts = labels.value_counts().sort_index()
    quota = (size * counts / len(labels)).round().clip(lower=1).astype(int)
    while quota.sum() > size:
        quota[quota.idxmax()] -= 1
    while quota.sum() < size:
        quota[(counts - quota).idxmax()] += 1
    rng = np.random.default_rng(seed)
    positions = [
        rng.choice(
            np.flatnonzero(labels == label), quota[label], replace=False
        )
        for label in quota.index
    ]
    return np.sort(np.concatenate(positions))


def auroc(
    scores: np.ndarray,  # [N]
    positive: np.ndarray,  # [N]
    weights: np.ndarray,  # [B, N]
) -> np.ndarray:  # [B]
    """AUROC under each weighting of the rows; ties count half."""
    order = np.argsort(scores)
    _, start, size = np.unique(
        scores[order],
        return_index=True,
        return_counts=True,
    )
    w = weights[:, order]
    pos, neg = w * positive[order], w * ~positive[order]
    below = np.pad(neg.cumsum(axis=1), ((0, 0), (1, 0)))  # [B, N + 1]
    # The negative weight below each group of tied scores, ties counting half:
    tied = (below[:, start] + below[:, start + size]) / 2  # [B, G]
    pos_tied = np.add.reduceat(pos, start, axis=1)  # [B, G]
    return (pos_tied * tied).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))


def error(
    probs: np.ndarray,  # [S, N, C]
    y: np.ndarray,  # [N]
    weights: np.ndarray,  # [B, N]
) -> np.ndarray:  # [B]
    """1 - macro one-vs-rest AUROC, averaged over the seeds."""
    aurocs = [
        auroc(p[:, c], y == c, weights)
        for p in probs
        for c in range(probs.shape[-1])
    ]
    return 1 - np.mean(aurocs, axis=0)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
frame = pd.read_csv(args.data / "table.csv")
descriptions = json.loads((args.data / "descriptions.json").read_text())
target = "outage_next_6h"
is_test = frame["split"].eq("test").to_numpy()
frame["event_text"] = (
    frame["event_id"].map(descriptions["events"]).where(is_test)
)
columns = [*descriptions["columns"], "event_text"]
table = sdm.TableTensor.from_pandas(
    df=frame[columns],
    stypes=sdm.infer_stypes(frame[columns]) | {"event_text": "text"},
    device=device,
)
train = table[torch.tensor(~is_test, device=device)]
test = table[torch.tensor(is_test, device=device)]
x_test_with_event_text = test.drop_columns(target)
x_test, y_test = (
    x_test_with_event_text.drop_columns("event_text"),
    test[:, target],
)
train_labels = frame.loc[~is_test, target].reset_index(drop=True)
events = frame.loc[is_test, "event_id"].to_numpy()
described = {
    "description": descriptions["description"],
    "column_descriptions": descriptions["columns"],
    "class_descriptions": descriptions["classes"],
}
tlp = sdm.models.kumo.KumoLabsTLP(device=device)
tfm = sdm.models.kumo.KumoTabular(task="classification", device=device)


def predict_tlp(
    x_context: sdm.TableTensor,
    y_context: sdm.TableTensor,
    x_query: sdm.TableTensor,
    seed: int,
    **descriptions: Any,
) -> sdm.TableTensor:
    outs = []
    for start in range(0, x_query.size(0), args.batch_size):
        stop = start + args.batch_size
        outs.append(
            tlp(
                x_context=x_context,
                y_context=y_context,
                x_query=x_query[start:stop],
                generator=torch.Generator(device).manual_seed(seed),
                **descriptions,
            )
        )
    return cast(sdm.TableTensor, torch.cat(outs))


def predict_tfm(
    x_context: sdm.TableTensor,
    y_context: sdm.TableTensor,
    x_query: sdm.TableTensor,
    seed: int,
) -> sdm.TableTensor:
    return tfm(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=8,
        generator=torch.Generator(device).manual_seed(seed),
    )


y = y_test.categorical.code.squeeze(-1).cpu().numpy()
every = np.ones((1, len(y)))
probs: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
for seed in seeds:
    for k in sizes:
        sample = sample_context(train_labels, k, seed=seed)
        context = train[torch.tensor(sample, device=device)]
        x_context_with_event_text = context.drop_columns(target)
        x_context = x_context_with_event_text.drop_columns("event_text")
        y_context = context[:, target]
        outs = {
            "TLP, no descriptions": predict_tlp(
                x_context,
                y_context,
                x_test,
                seed,
            ),
            "TLP + descriptions, no event text": predict_tlp(
                x_context,
                y_context,
                x_test,
                seed,
                **described,
            ),
            "TLP + descriptions": predict_tlp(
                x_context_with_event_text,
                y_context,
                x_test_with_event_text,
                seed,
                **described,
            ),
            "Kumo Tabular": predict_tfm(
                x_context,
                y_context,
                x_test,
                seed,
            ),
        }
        for name, out in outs.items():
            scores, _ = sdm.evaluation.to_class_indices(out, y_test)
            probs[name, k].append(scores.float().cpu().numpy())
            cell_error = error(probs[name, k][-1][None], y, every)[0]
            print(f"k={k}, seed={seed}, {name}: error {cell_error:.3f}")

resamples = 2000
_, event = np.unique(events, return_inverse=True)
num_events = event.max() + 1
draws = np.random.default_rng(0).integers(
    0, num_events, (resamples, num_events)
)
weights = np.stack([np.bincount(d, minlength=num_events) for d in draws])
weights = weights[:, event]  # [B, N]

names = list(dict.fromkeys(name for name, _ in probs))
errors = {key: error(np.stack(p), y, every)[0] for key, p in probs.items()}
resampled = {key: error(np.stack(p), y, weights) for key, p in probs.items()}

classes = frame.loc[is_test, target].value_counts()
print(
    f"\nstorm_outages: 1 - macro AUROC, mean of {len(seeds)} seeds, "
    f"{len(y)} test rows of {num_events} events "
    f"({', '.join(f'{c} {n}' for c, n in classes.items())}); "
    f"95% intervals over {resamples} event resamples.\n"
)
print("== error by k")
print(
    pd.Series(errors)
    .unstack(level=0)
    .reindex(columns=names)
    .to_string(float_format="{:.3f}".format)
)

print("\n== error by band (mean over the band's k), [95% interval]")
reference = "TLP + descriptions"
bands = {
    "4-64": (4, 64),
    "128-1,024": (128, 1024),
    "2,048-8,192": (2048, 8192),
}
for band, (low, high) in bands.items():
    ks = [k for k in sizes if low <= k <= high]
    if not ks:
        continue
    point = {n: np.mean([errors[n, k] for k in ks]) for n in names}
    draw = {n: np.mean([resampled[n, k] for k in ks], axis=0) for n in names}
    for name in names:
        lo, hi = np.percentile(draw[name], [2.5, 97.5])
        label = f"{band:>12}  {name:<34}"
        print(f"  {label} {point[name]:.3f} [{lo:.3f}, {hi:.3f}]")
    for name in names:
        if name == reference:
            continue
        diff = point[reference] - point[name]
        lo, hi = np.percentile(draw[reference] - draw[name], [2.5, 97.5])
        label = f"{band:>12}  {reference} - {name:<34}"
        print(f"  {label} {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]")
