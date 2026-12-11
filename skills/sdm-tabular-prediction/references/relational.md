# Relational prediction with KumoRelational

`sdm.models.KumoRelational` predicts a target for task rows, such as one row per user and prediction time. It learns from labeled context rows plus the rows reachable from them through foreign keys, so do not flatten the tables yourself.

## Install

The pretrained constructor downloads weights from Hugging Face (`nvidia/Kumo-Relational`) on first use. The sampler runs where the relational data lives:

- **CPU sampling:** keep `RelationalData` and the task tables on the CPU and install `pip install pyg-lib -f https://data.pyg.org/whl/torch-<torch version>+<cpu|cuXXX>.html`, matching the installed torch build. If `pyg-lib` is missing, the sampler's `ImportError` prints the exact URL.
- **CUDA sampling:** put `RelationalData` and the task tables on the same CUDA device and install `cupy` and `pylibcugraph`.

Move each sampled output to the model's device with `.to(device)`.

## Build the relational data

Prepare each DataFrame as [data preparation](data-prep.md) describes, in every table, plus:

- **Dates:** Parse date columns with `pd.to_datetime`. String dates are inferred as `categorical`, and the sampler then rejects them as time columns.
- **Keys:** Override every primary key, foreign key and other identifier to `id`, in the entity tables and in the task table. `RelationalData` and the sampler raise a `ValueError` naming the column if a key is not `id`.

Declare each foreign key as one relationship, with the child table on the left and the referenced table on the right. A table with several foreign keys into the same table, such as `ship_to` and `bill_to` into `customers`, gets one relationship per key.

```python
import pandas as pd
import torch

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])


def to_table(df, keys):
    stypes = sdm.infer_stypes(
        df,
        overrides=dict.fromkeys(keys, "id"),
        text="drop",
        unsupported="warn",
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

## Time columns and leakage

`time_columns` decides what each prediction is allowed to see. For a table listed there, a row is sampled only if its timestamp is at or before the query's prediction time, given by `task_time_column`. A row stamped exactly at the prediction time is visible, so a label window must start after it, for example `(cutoff, cutoff + 30 days]`. A table left out of `time_columns` is static: all of its rows are always visible.

These mistakes leak future information, and none of them raises an error or a warning:

- An event table with a timestamp missing from `time_columns`.
- Calling the sampler without `task_time_column`: every row of every table becomes visible, whatever `time_columns` says.
- A static table that holds values recorded later, such as a `churned_at` column, or current-state values like `lifetime_spend`, `current_status` or `last_login_at` that reflect the export date rather than the prediction time. Drop columns that clearly summarize later activity. When it is unclear whether a value was known at prediction time and the user has not said, keep it, state the assumption in the report, and continue.

Temporal sampling filters related rows only. It does not stop a context row's own label from covering the holdout period, which the split below handles.

## Build the task table

The task table has one row per prediction and needs three kinds of column:

- An `id` column linking each row to exactly one row of an entity table, given in `task_link`. Drop task rows whose entity is missing and deduplicate the entity table's key; otherwise the sampler raises `ValueError: Expected each task row to match exactly one row in '<table>'`.
- A `datetime` prediction time, given in `task_time_column`.
- The target: `categorical` for classification, including integer class labels, and `numerical` for regression.

Keep row keys such as `task_id` out of the task table and in their own array: a numerical key would become a feature, and a column present only in the query breaks the shared schema. Split with the label-window rule from [data preparation](data-prep.md):

```python
target = "spend_next_30d"
label_window = pd.Timedelta(days=30)
cutoff = pd.Timestamp("2025-04-01")
task_df = task_df.reset_index(drop=True)
task_df["cutoff_date"] = pd.to_datetime(task_df["cutoff_date"])
is_query = (task_df["cutoff_date"] >= cutoff).to_numpy()
is_context = (task_df["cutoff_date"] + label_window <= cutoff).to_numpy()
print(f"Left out {(~is_context & ~is_query).sum()} rows whose label window overlaps the holdout")

# The model was pretrained with up to 10,000 context examples; keep the most recent.
recent = task_df.loc[is_context, "cutoff_date"].nlargest(10_000).index
capped = is_context & task_df.index.isin(recent)
print(f"Cap dropped {is_context.sum() - capped.sum()} older context rows")
is_context = capped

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

- **Task head:** Use `task="classification"` for a categorical target. Omitting `task` downloads both the classifier and the regressor, and the target's semantic type picks which one runs. More than 10 classes uses hierarchical classification.
- **Same sampling settings:** Sample the context and every query batch with the same `sample_kwargs`, including `task_time_column`. Different settings are accepted silently. `predict` takes the `(task_table, related_tables)` pair the sampler returns.
- **Query batches:** When query rows arrive later, build each batch with the context's columns and semantic types minus the target, and no extra columns.
- **Sampling strategy:** On CPU, the default `temporal_strategy="last"` takes the most recent neighbors before each prediction time. CUDA sampling falls back to `"uniform"`, warning once per process. With `"uniform"`, also call `torch.manual_seed` for repeatable samples.
- **Mixed precision:** On CUDA, the examples wrap `fit` and `predict` in `torch.amp.autocast("cuda", torch.float16)` to save memory.

## Troubleshooting

| Symptom                                                                                                            | Fix                                                                                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Holdout metric much better than expected                                                                           | Suspect temporal leakage: check that every event table is in `time_columns`, that `task_time_column` is passed for the context and every query batch, that context label windows end by the cutoff date, and that static tables hold no later values |
| `ValueError: Expected column '...' to have semantic type 'id'`                                                     | Override that key to `id` in the entity table or the task table                                                                                                                                                                                      |
| `ValueError: Expected '...' in table '...' to have semantic type 'datetime'`, or the same for the task time column | Parse it with `pd.to_datetime` before building the table                                                                                                                                                                                             |

## Examples in the repository

- The [RelBench example](https://github.com/NVIDIA/structured-data-models/tree/main/examples/relational/relbench) shows binary, multiclass and regression tasks with temporal sampling, ensembling and text embeddings.
- The [SALT example](https://github.com/NVIDIA/structured-data-models/tree/main/examples/relational/salt) shows multiclass classification with several foreign keys into one table.
- The [relational context guide](https://nvidia.github.io/structured-data-models/icl) explains `RelatedTables` and composite keys.
