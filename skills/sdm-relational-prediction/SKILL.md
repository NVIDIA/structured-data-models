---
name: sdm-relational-prediction
description: Runs classification and regression over multiple linked tables with NVIDIA Structured Data Models (SDM), a PyTorch-native library, using KumoRelational, a pretrained relational foundation model. Use for in-context prediction on relational databases with entity, event, and dimension tables, including time-aware subgraph sampling, holdout evaluation, batch scoring, and exporting predictions.
license: Apache-2.0
---

# Relational prediction with SDM

`sdm.models.KumoRelational` predicts a target for task rows, such as one row per user and prediction time. It learns from labeled context rows plus the rows reachable from them through foreign keys, so do not flatten the tables yourself. For a single table, use the `sdm-tabular-prediction` skill instead.

The package is [`structured-data-models`](https://nvidia.github.io/structured-data-models/install) and the import is `sdm`. The pretrained constructor downloads weights from Hugging Face (`nvidia/Kumo-Relational`, OpenMDW-1.1 license) on first use.

Sampling needs an extra package:

- **CPU sampling:** `pip install pyg-lib -f https://data.pyg.org/whl/torch-<torch version>+<cpu|cuXXX>.html`, matching the installed torch build. If `pyg-lib` is missing, the sampler's `ImportError` prints the exact URL.
- **CUDA sampling:** `cupy` and `pylibcugraph`.

## Build the relational data

`infer_stypes` decides each column's semantic type from its dtype, and several defaults are wrong for relational data. Prepare each DataFrame first:

- **Dates:** Parse date columns with `pd.to_datetime`. String dates are inferred as `categorical`, and the sampler then rejects them as time columns.
- **Keys:** Override every key column (primary keys, foreign keys and other identifiers) to `id`. Integer keys are otherwise inferred as `numerical`, or as `categorical` when they have few distinct values, and used as features. `RelationalData` raises a `ValueError` if a relationship column is not `id`.
- **Free text:** Pass `text="drop"`. It only drops columns detected as text: at least 200 distinct values, more than 5% of them distinct, and at least three words on average. Drop other long strings yourself. To use the text instead, embed it into numerical columns as `examples/relational/relbench/text.py` does.
- **Unsupported dtypes:** Pass `unsupported="drop"` for dtypes such as lists, which raise by default.
- **Leaky columns:** Drop the target and any column recorded after the outcome from every table, not only the task table.

Declare each foreign key as one relationship, with the child table on the left and the referenced table on the right. A table with several foreign keys into the same table, such as `ship_to` and `bill_to` into `customers`, gets one relationship per key.

```python
import pandas as pd
import torch

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)  # Predictions vary between runs unless seeded.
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

`time_columns` decides what each prediction is allowed to see. For a table listed there, a row is sampled only if its timestamp is at or before the query's prediction time. A row stamped exactly at the prediction time is visible.

A label window must therefore start after the prediction time, for example `(cutoff, cutoff + 30 days]`. Otherwise events at the cutoff count as both features and label. A table left out of `time_columns` is static: all of its rows are always visible.

Two kinds of mistake cause temporal leakage:

- An event table with a timestamp missing from `time_columns`.
- A static table that holds values recorded later, such as a `churned_at` column on `users`.

Keep `RelationalData` and the task tables on the CPU, which `pyg-lib` requires, and move each sampled output to the model's device.

## Build the task table

The task table has one row per prediction and needs three kinds of column:

- An `id` column linking each row to exactly one row of an entity table, given in `task_link`. Unknown or duplicated entity keys raise a `ValueError`, so drop task rows with unknown entities and deduplicate the entity key.
- A `datetime` prediction time, given in `task_time_column`.
- The target: `categorical` for classification, including integer class labels, and `numerical` for regression.

Build the task table once from all rows, then split it with a boolean mask. This gives the context and query the same schema and class categories, and keeps the input order. Split chronologically:

- Context prediction times come before query prediction times.
- No context label window extends past the earliest query prediction time.
- If a split is supplied, keep it.

Keep row keys such as `task_id` out of the task table and in their own array. A numerical key would become a feature, and a column present only in the query breaks the shared schema.

```python
target = "spend_next_30d"
task_df["cutoff_date"] = pd.to_datetime(task_df["cutoff_date"])
is_context = (task_df["cutoff_date"] < "2025-04-01").to_numpy()
query_ids = task_df.loc[~is_context, "task_id"].to_numpy()

task_table = sdm.TableTensor.from_pandas(
    df=task_df[["user_id", "cutoff_date", target]],
    stypes={"user_id": "id", "cutoff_date": "datetime", target: "numerical"},
)
mask = torch.tensor(is_context)
context, query = task_table[mask], task_table[~mask]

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

The model was pretrained with up to 10,000 context rows. The RelBench and SALT examples default to 10,000 and 50,000. With more labeled rows, keep the most recent ones, for example `task_df[is_context].sort_values("cutoff_date").tail(10_000)`, or a random subset.

When query rows arrive in later batches, build each one the same way: the context's columns and stypes minus the target, and no extra columns.

## Sample, fit, and predict

```python
model = sdm.models.KumoRelational(task="regression", device=device)

context, related_tables = sampler(context, **sample_kwargs).to(device)
model.fit(
    x=context.drop_columns(target),
    y=context[target],
    related_tables=related_tables,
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

- **Task head:** Use `task="classification"` for a categorical target. Omitting `task` downloads both the classifier and the regressor, and the target's stype picks which one runs.
- **Same sampling settings:** Sample every query batch with the same `sample_kwargs` as the context. Different settings are accepted silently. `predict` takes the `(task_table, related_tables)` pair the sampler returns.
- **Caching:** `fit` caches the context without changing any weights. Refit after changing the context, the relationships or the sampling settings.
- **Reproducibility and variance:** Seed with `torch.manual_seed`, or pass `generator=` to `fit`. `fit(..., num_estimators=k)` averages `k` estimators and reduces run-to-run variance.
- **Mixed precision:** On CUDA, the examples wrap `fit` and `predict` in `torch.amp.autocast("cuda", torch.float16)` to save memory.

## Read and check predictions

- **Row count and order:** There is one output row per query row, in query order. Concatenate batch outputs in order and confirm the total matches the number of query rows before joining back on the row key.
- **Regression:** The output has 999 quantile columns, `q001` to `q999`. The median is `out["q500"].numerical`, and pairs such as `q050` and `q950` give a 90% interval.
- **Classification:** The output has one probability column per class label seen in the context. Align with the targets using `sdm.evaluation.to_class_indices(out, y_query)`, where `y_query = batch[target]`. Pass `missing_score=0` if the query contains classes absent from the context. For binary metrics, use `sdm.evaluation.to_binary_class(out, y_query, positive_class=...)` with the actual positive label, in its original type: the int `1` for 0/1 labels, not `"1"`. With more than 10 classes, the model uses hierarchical classification.

## References

- The [relational context guide](https://nvidia.github.io/structured-data-models/icl) explains `RelatedTables` concepts and composite keys.
- The [RelBench example](https://github.com/NVIDIA/structured-data-models/tree/main/examples/relational/relbench) shows binary, multiclass and regression tasks with temporal sampling, ensembling and text embeddings.
- The [SALT example](https://github.com/NVIDIA/structured-data-models/tree/main/examples/relational/salt) shows multiclass classification with several foreign keys into one table.
