# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Reproduce the TLP paper's context-size sweep of `KumoLabsTLP`."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from huggingface_hub import hf_hub_download
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split
from tabarena.benchmark.task import task_spec_from_task_id_str
from tabarena.contexts import BeyondArenaContext, TabArenaContext

import sdm

BENCHMARK_DIR = Path(__file__).parent.parent
TABLES = [
    "tabarena/coil2000_insurance_policies",
    "tabarena/Bank_Customer_Churn",
    "tabarena/heloc",
    "tabarena/jm1",
    "tabarena/E-CommereShippingData",
    "tabarena/online_shoppers_intention",
    "tabarena/in_vehicle_coupon_recommendation",
    "tabarena/HR_Analytics_Job_Change_of_Data_Scientists",
    "tabarena/credit_card_clients_default",
    "tabarena/Amazon_employee_access",
    "tabarena/bank-marketing",
    "tabarena/Diabetes130US",
    "tabarena/SDSS17",
    "tabarena/customer_satisfaction_in_airline",
    "tabarena/GiveMeSomeCredit",
    "beyondarena/ghanas_indigenous_intel",
    "beyondarena/emscad",
    "beyondarena/hotel_booking_demand",
    "beyondarena/kick",
    "beyondarena/sepsis_survival_minimal_clinical_records",
    "beyondarena/consumer_complaints_1m",
    "strable/device-covid19serology",
    "strable/michelin-ratings",
    "strable/food-event",
    "strable/rasff_window",
    "strable/drug-drugsfda",
    "strable/rasnf_notification_list",
    "strable/device-pma",
    "strable/mobile-home-parks",
    "strable/transmission-lines",
    "strable/cosmetic-event",
]
SPLIT_SEED = 0
MAX_TEST_ROWS = 1000
MAX_CONTEXT_ROWS = 100_000
MAX_CONTEXT_SIZE = 8192
STRABLE_REPO = "inria-soda/STRABLE-benchmark"
STRABLE_REVISION = "335c0a77595d4a9ddd86f46dc9c3b414f63a09a8"
STRABLE_PROBLEM_TYPES = {
    "b-classification": "binary",
    "m-classification": "multiclass",
}


def load_table(
    suite: str,
    dataset: str,
) -> tuple[pd.DataFrame, str, str, str | None]:
    """Every row of a table with its target, problem type and time column."""
    if suite == "strable":
        config = json.loads(_strable_file(dataset, "config.json").read_text())
        frame = pd.read_parquet(_strable_file(dataset, "data.parquet"))
        target = config["target_name"]
        frame = frame.drop(columns=target).assign(
            **{target: frame[target].to_numpy().astype(str)}
        )
        return frame, target, STRABLE_PROBLEM_TYPES[config["task"]], None

    context = {"tabarena": TabArenaContext, "beyondarena": BeyondArenaContext}
    (metadata,) = (
        context[suite]()
        .task_metadata_collection.subset_tasks(
            dataset_names=[dataset],
            split_indices=["r0f0"],
        )
        .materialize()
        .tasks
    )
    task = (
        task_spec_from_task_id_str(metadata.task_id_str)
        .with_task_metadata(metadata)
        .load()
    )
    x, y, x_test, y_test = task.get_train_test_split(fold=0, repeat=0)
    target = metadata.target_name
    frame = pd.concat([x, x_test], ignore_index=True)
    frame[target] = (
        pd.concat([y, y_test], ignore_index=True).astype(str).to_numpy()
    )
    return frame, target, metadata.problem_type, metadata.time_on or None


def _strable_file(dataset: str, filename: str) -> Path:
    return Path(
        hf_hub_download(
            repo_id=STRABLE_REPO,
            filename=f"{dataset}/{filename}",
            repo_type="dataset",
            revision=STRABLE_REVISION,
        )
    )


def split(
    frame: pd.DataFrame,
    target: str,
    *,
    time: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The paper's ``s0`` split into context and test rows."""
    size = min(MAX_TEST_ROWS, len(frame) // 3)
    if time is not None:
        latest = frame.sort_values(time, ascending=False, kind="stable").index
        test, context = latest[:size], latest[size : size + MAX_CONTEXT_ROWS]
    else:
        context, test = train_test_split(
            frame.index,
            test_size=size,
            stratify=frame[target],
            random_state=SPLIT_SEED,
        )
        context = context.sort_values()
        if len(context) > MAX_CONTEXT_ROWS:
            context, _ = train_test_split(
                context,
                train_size=MAX_CONTEXT_ROWS,
                stratify=frame.loc[context, target],
                random_state=SPLIT_SEED,
            )
    return (
        frame.loc[context.sort_values()].reset_index(drop=True),
        frame.loc[test.sort_values()].reset_index(drop=True),
    )


def sample_context(
    context: pd.DataFrame,
    target: str,
    size: int,
    *,
    seed: int,
) -> pd.DataFrame:
    """A class-stratified sample of ``size`` context rows.

    Each class keeps its share of the rows, with at least one row.
    """
    if size >= len(context):
        return context
    groups = list(context.groupby(target, sort=True, observed=True))
    quota = {
        label: max(1, round(size * len(rows) / len(context)))
        for label, rows in groups
    }
    while sum(quota.values()) > size:
        quota[max(quota, key=quota.__getitem__)] -= 1
    while sum(quota.values()) < size:
        left = {label: len(rows) - quota[label] for label, rows in groups}
        quota[max(left, key=left.__getitem__)] += 1
    rng = np.random.default_rng(seed)
    parts = [
        rows.iloc[rng.choice(len(rows), size=quota[label], replace=False)]
        for label, rows in groups
    ]
    return pd.concat(parts).sort_index()


def to_table(
    frame: pd.DataFrame,
    stypes: dict[str, sdm.Stype],
    device: torch.device,
) -> sdm.TableTensor:
    """``frame`` as the paper's model reads it.

    Numeric columns are numbers, and every other column holds categories of
    its values' text.
    """
    frame = frame.assign(
        **{
            column: (
                frame[column].astype("float64")
                if stype == sdm.Stype.numerical
                else frame[column].astype(object).map(str, na_action="ignore")
            )
            for column, stype in stypes.items()
        }
    )
    return sdm.TableTensor.from_pandas(df=frame, stypes=stypes, device=device)


def finished_cells(path: Path, *, rows: int) -> set[tuple[int, int]]:
    """The ``(k, seed)`` cells in ``path`` with all ``rows`` test rows."""
    if not path.exists():
        return set()
    counts = pd.read_csv(path, usecols=["k", "seed"]).value_counts()
    return {(int(k), int(seed)) for k, seed in counts.index[counts == rows]}


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--table",
    action="append",
    choices=TABLES,
    help="Run only this <suite>/<dataset> table; repeat to run several.",
)
parser.add_argument(
    "--seed",
    action="append",
    type=int,
    help="Run only this seed; repeat to run several (default: 0, 1 and 2).",
)
parser.add_argument(
    "--batch_size",
    type=int,
    default=512,
    help="Prediction batch size.",
)
parser.add_argument(
    "--result_dir",
    type=Path,
    default=BENCHMARK_DIR / "tlp_out",
    help="Write results here.",
)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = sdm.models.kumo.KumoLabsTLP(device=device)
knowledge_root = Path(__file__).parent / "descriptions"

for table in args.table or TABLES:
    suite, dataset = table.split("/")
    frame, target, problem_type, time = load_table(suite, dataset)
    context, test = split(frame, target, time=time)
    classes = sorted(set(frame[target]))
    features = [column for column in frame.columns if column != target]
    knowledge_file = knowledge_root / suite / f"{dataset}.yaml"
    knowledge = yaml.safe_load(knowledge_file.read_text())
    description = knowledge["description"] or None
    descriptions = knowledge["column_descriptions"]
    column_descriptions = {column: descriptions[column] for column in features}
    class_descriptions = knowledge.get("class_descriptions")

    directory = args.result_dir / suite / dataset
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "dataset.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "suite": suite,
                "split": f"s{SPLIT_SEED}",
                "target": target,
                "problem_type": problem_type,
                "classes": classes,
                "train_rows": len(context),
                "test_rows": len(test),
            },
            indent=2,
        )
    )
    predictions_path = directory / "predictions.csv"
    finished = finished_cells(predictions_path, rows=len(test))

    stypes = {
        column: sdm.Stype.numerical
        if is_numeric_dtype(frame[column])
        else sdm.Stype.categorical
        for column in features
    }
    x_test = to_table(test[features], stypes, device)
    sizes = [
        2**i
        for i in range(
            (len(classes) - 1).bit_length(),
            MAX_CONTEXT_SIZE.bit_length(),
        )
    ]
    for seed in args.seed or [0, 1, 2]:
        for size in sizes:
            if (size, seed) in finished:
                continue
            sample = sample_context(context, target, size, seed=seed)
            model.fit(
                x=to_table(sample[features], stypes, device),
                y=sdm.TableTensor.from_pandas(
                    df=sample[[target]],
                    stypes={target: sdm.Stype.categorical},
                    device=device,
                ),
                num_estimators=1,
                generator=torch.Generator(device).manual_seed(seed),
                description=description,
                column_descriptions=column_descriptions,
                class_descriptions=class_descriptions,
            )
            outs = [
                model.predict(x_test[start : start + args.batch_size])
                for start in range(0, len(test), args.batch_size)
            ]
            model.clear()
            order = [list(outs[0].numerical_columns).index(c) for c in classes]
            probabilities = (
                torch.cat([out.numerical for out in outs])[:, order]
                .float()
                .cpu()
                .numpy()
            )
            pd.DataFrame(
                {
                    "arm": "TLP",
                    "described": "main",
                    "k": size,
                    "seed": seed,
                    "y_true": test[target].to_numpy(),
                    **{
                        f"p_{c}": probabilities[:, j]
                        for j, c in enumerate(classes)
                    },
                }
            ).to_csv(
                predictions_path,
                mode="a",
                header=not predictions_path.exists(),
                index=False,
            )
            accuracy = (
                probabilities.argmax(axis=1)
                == pd.Categorical(test[target], categories=classes).codes
            ).mean()
            print(f"[{table}] k={size} seed={seed}: accuracy {accuracy:.4f}")

    torch.cuda.empty_cache()
