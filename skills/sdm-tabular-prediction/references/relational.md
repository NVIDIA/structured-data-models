# Relational prediction with KumoRelational

`sdm.models.KumoRelational` predicts a target for task rows, such as one row per user and prediction time. It learns from labeled context rows plus the rows reachable from them through foreign keys, so do not flatten the tables yourself.

Values below come from the installed package. When they disagree, trust `KumoRelational.metadata` and the docstrings of `sdm.RelationalData` and its sampler.

## Install

The pretrained constructor downloads weights from Hugging Face (`nvidia/Kumo-Relational`, OpenMDW-1.1 with a BSD-3-Clause notice) on first use. Sampling needs an extra package:

- **CPU sampling:** `pip install pyg-lib -f https://data.pyg.org/whl/torch-<torch version>+<cpu|cuXXX>.html`, matching the installed torch build. If `pyg-lib` is missing, the sampler's `ImportError` prints the exact URL.
- **CUDA sampling:** `cupy` and `pylibcugraph`.

## Build the relational data

Prepare each DataFrame as [data preparation](data-prep.md) describes, plus:

- **Dates:** Parse date columns with `pd.to_datetime`. String dates are inferred as `categorical`, and the sampler then rejects them as time columns.
- **Keys:** Override every primary key, foreign key and other identifier to `id`. `RelationalData` raises a `ValueError` if a relationship column is not `id`.
- **Leaky columns:** Drop the target and any column recorded after the outcome from every table, not only the task table.

Declare each foreign key as one relationship, with the child table on the left and the referenced table on the right. A table with several foreign keys into the same table, such as `ship_to` and `bill_to` into `customers`, gets one relationship per key.

```python
import pandas as pd
import torch

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])


def to_table(df, keys):
    stypes = sdm.infer_stypes(
        df.head(10_000),  # A sample is enough for inference.
        overrides=dict.fromkeys(keys, "id"),
        text="drop",
        unsupported="drop",
    )
    return sdm.TableTensor.from_pandas(df=df, stypes=stypes)


data = sdm.RelationalData(
    tables={
        "users": to_table(users_df, ["user_id"]),
        "orders": to_table(orders_df, ["order_id", "user_id"]),
    },
    relationships=[
        {
            "left_table": "orders",
            "left_column": "user_id",
            "right_table": "users",
            "right_column": "user_id",
        }
    ],
)
sampler = data.sampler(time_columns={"orders": "order_date"})
```

Keep `RelationalData` and the task tables on the CPU, which `pyg-lib` requires, and move each sampled output to the model's device.

## Time columns and leakage

`time_columns` decides what each prediction is allowed to see. For a table listed there, a row is sampled only if its timestamp is at or before the query's prediction time. A row stamped exactly at the prediction time is visible.

A label window must therefore start after the prediction time, for example `(cutoff, cutoff + 30 days]`. Otherwise events at the cutoff count as both features and label. A table left out of `time_columns` is static: all of its rows are always visible.

Two kinds of mistake cause temporal leakage:

- An event table with a timestamp missing from `time_columns`.
- A static table that holds values recorded later, such as a `churned_at` column on `users`.

## Build the task table

The task table has one row per prediction and needs three kinds of column:

- An `id` column linking each row to exactly one row of an entity table, given in `task_link`. Unknown or duplicated entity keys raise a `ValueError`, so drop task rows with unknown entities and deduplicate the entity key.
- A `datetime` prediction time, given in `task_time_column`.
- The target: `categorical` for classification, including integer class labels, and `numerical` for regression.

Build the task table once from all rows, then split it with boolean masks, as [data preparation](data-prep.md) describes. Keep row keys such as `task_id` out of the task table and in their own array: a numerical key would become a feature, and a column present only in the query breaks the shared schema.

A context label must be fully observed before the earliest query time. Temporal sampling only filters related rows; it does not remove outcomes inside a context row's label window. Keep only context rows whose label window ends by the first query time, and leave rows whose window overlaps the holdout out of both sets. Report how many rows were left out.

```python
target = "spend_next_30d"
label_window = pd.Timedelta(days=30)
first_query_time = pd.Timestamp("2025-04-01")
task_df["cutoff_date"] = pd.to_datetime(task_df["cutoff_date"])
is_query = (task_df["cutoff_date"] >= first_query_time).to_numpy()
is_context = (task_df["cutoff_date"] + label_window <= first_query_time).to_numpy()
query_ids = task_df.loc[is_query, "task_id"].to_numpy()

task_table = sdm.TableTensor.from_pandas(
    df=task_df[["user_id", "cutoff_date", target]],
    stypes={"user_id": "id", "cutoff_date": "datetime", target: "numerical"},
)
context = task_table[torch.tensor(is_context)]
query = task_table[torch.tensor(is_query)]

sample_kwargs = {
    "task_link": {
        "task_column": "user_id",
        "table": "users",
        "table_column": "user_id",
    },
    "num_neighbors": [16, 16],
    "task_time_column": "cutoff_date",
}
```

`num_neighbors` sets the number of neighbors sampled per hop, and its length is the number of hops. `[]` samples only the linked entity rows. The RelBench example defaults to `[16, 16]` and the SALT example to `[4, 4]`. Tune it on a validation split.

The model was pretrained with up to 10,000 context examples. With more labeled rows, keep the most recent ones, for example `task_df[is_context].sort_values("cutoff_date").tail(10_000)`, or a random subset, and say so.

## Sample, fit, and predict

```python
model = sdm.models.KumoRelational(task="regression", device=device)

context, related_tables = sampler(context, **sample_kwargs).to(device)
model.fit(
    x=context.drop_columns(target),
    y=context[target],
    related_tables=related_tables,
    generator=torch.Generator(device=device).manual_seed(0),
)

preds = []
try:
    for batch in query.split(10_000, dim=-2):
        x_query = batch.drop_columns(target)
        out = model.predict(*sampler(x_query, **sample_kwargs).to(device))
        preds.append(out["q500"].numerical.squeeze(-1).cpu())
finally:
    model.clear()

predictions = pd.DataFrame({"task_id": query_ids, "prediction": torch.cat(preds).numpy()})
```

- **Task head:** Use `task="classification"` for a categorical target. Omitting `task` downloads both the classifier and the regressor, and the target's semantic type picks which one runs.
- **Same sampling settings:** Sample every query batch with the same `sample_kwargs` as the context. Different settings are accepted silently. `predict` takes the `(task_table, related_tables)` pair the sampler returns.
- **Query batches:** When query rows arrive later, build each batch the same way: the context's columns and semantic types minus the target, and no extra columns.
- **Sampling strategy:** The default `temporal_strategy="last"` takes the most recent neighbors before each prediction time. With `"uniform"`, also seed torch globally with `torch.manual_seed` for repeatable samples.
- **Mixed precision:** On CUDA, the examples wrap `fit` and `predict` in `torch.amp.autocast("cuda", torch.float16)` to save memory.
- **More than 10 classes:** The model uses hierarchical classification.

Read and evaluate outputs as [evaluation](evaluation.md) describes.

## Troubleshooting

| Symptom                                                        | Cause                                          | Fix                                                                                                                                       |
| -------------------------------------------------------------- | ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `ImportError` from the sampler                                 | `pyg-lib` not installed                        | Install it from the URL in the error                                                                                                      |
| `ValueError` from `RelationalData` about a relationship column | Key not marked `id`                            | Override every key to `id`                                                                                                                |
| Sampler rejects a time column                                  | Date stored as a string                        | Parse it with `pd.to_datetime` before building the table                                                                                  |
| `ValueError` about unknown or duplicated entity keys           | Task rows link to missing or repeated entities | Drop task rows with unknown entities; deduplicate the entity table's key                                                                  |
| Holdout metric much better than expected                       | Temporal leakage                               | Check that every event table is in `time_columns`, that label windows start after the cutoff, and that static tables hold no later values |

## Examples in the repository

- The [RelBench example](https://github.com/NVIDIA/structured-data-models/tree/main/examples/relational/relbench) shows binary, multiclass and regression tasks with temporal sampling, ensembling and text embeddings.
- The [SALT example](https://github.com/NVIDIA/structured-data-models/tree/main/examples/relational/salt) shows multiclass classification with several foreign keys into one table.
- The [relational context guide](https://nvidia.github.io/structured-data-models/icl) explains `RelatedTables` and composite keys.
