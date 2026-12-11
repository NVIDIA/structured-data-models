---
name: sdm-tabular-prediction
description: Runs classification and regression with NVIDIA Structured Data Models (SDM), a PyTorch-native library of pretrained in-context foundation models. Uses KumoTabular for one table and KumoRelational for several linked tables, such as entity, event and dimension tables. Use for in-context prediction from labeled rows, including holdout evaluation, batch scoring and exporting predictions. Not for raw time-series forecasting, anomaly detection, or general scikit-learn, XGBoost or pandas work that does not use SDM.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [sdm, kumo-tabular, kumo-relational, tabular, relational, classification, regression, in-context-learning]
---

# Prediction with SDM

SDM models predict a target for query rows from labeled context rows at inference time, without training. Build `x_context`, `y_context` and `x_query` as `sdm.TableTensor`s and call a model from `sdm.models`. The package is [`structured-data-models`](https://nvidia.github.io/structured-data-models/install) and the import is `sdm`. When a value in these files disagrees with the installed package, trust the installed class attributes (such as `metadata`) and docstrings.

## Choose the model

| The data                                                                                      | Model            | Read                                   |
| --------------------------------------------------------------------------------------------- | ---------------- | -------------------------------------- |
| One table, one row per prediction, features already on the row                                | `KumoTabular`    | [tabular](references/tabular.md)       |
| Several tables linked by keys, such as users and their orders, with a prediction time per row | `KumoRelational` | [relational](references/relational.md) |

Decide by what the rows mean, not by how many files there are. A single table that already summarizes history into feature columns, with the future value as a target column, is tabular. Linked tables go to `KumoRelational` as they are: do not flatten or aggregate them into one table unless the user asks.

Use another SDM model only when the user names it; [the tabular reference](references/tabular.md) lists the other single-table models and their limits.

Out of scope: forecasting the next steps of a raw time series and time-series anomaly detection. When rows are time steps of a series and the user wants future values or anomalies, say this skill does not cover it and point to SDM's time-series models (`KumoForecast`, `Chronos2` or `TimesFM3` for forecasting, `KumoAnomaly` for anomalies) instead of framing it as regression.

## Instructions

### 1. Confirm the task

Proceed without asking when the request states all of these; otherwise ask once, listing every missing item:

- The target, and for binary classification the positive label when a metric or probability depends on it.
- The task type when the target could be either: integer codes or a numeric column with few distinct values may be classes or quantities.
- How context and query rows are separated: an existing split, a date cutoff, or unlabeled rows to score.
- When labels cover a period after each row's time, such as churn or next-30-day spend, and the split is a cutoff date: the length of that label window, unless the target's name or the request states it. For tables the user already split, do not ask; follow the overlap check in [data preparation](references/data-prep.md).
- For relational data: the entity each prediction is about and the prediction time of each row, unless a task table already holds them.
- The feature columns, when the tables contain columns the user may not want used.

Do not guess the positive label from column names or value order, and do not pick a split the user did not describe for data that has a time order.

### 2. Prepare the data

Follow [data preparation](references/data-prep.md) for semantic types, keys, dates, text, leakage and splits. Before running, state the split and each excluded column with a one-line reason.

### 3. Run the model

- When the user asks only for code, return code and do not run it. When the user supplies data and asks for results, such as metrics or a saved file, run the code and report the results.
- Use the one-shot call when the context is used once, and `fit`/`predict`/`clear` when one context scores several query batches. `fit` caches the context without changing weights; refit when the context, recipe, relationships or sampling settings change.
- Pass a seeded `torch.Generator` through `generator=` when results must be reproducible, and `num_estimators` above 1 to average several estimators and reduce run-to-run variance.

### 4. Interpret, evaluate and report

Follow [evaluation](references/evaluation.md) to read outputs, align them with labels, compute metrics and write the report.

## Examples

One-shot classification on one table, assuming pandas DataFrames `context_df` and `query_df`, a label column `target`, and a list `feature_columns`:

```python
import torch

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
feature_stypes = sdm.infer_stypes(context_df[feature_columns])
x_context = sdm.TableTensor.from_pandas(
    df=context_df[feature_columns], stypes=feature_stypes, device=device
)
y_context = sdm.TableTensor.from_pandas(
    df=context_df[[target]], stypes={target: "categorical"}, device=device
)
x_query = sdm.TableTensor.from_pandas(
    df=query_df[feature_columns], stypes=feature_stypes, device=device
)

model = sdm.models.KumoTabular(task="classification", size="small", device=device)
predictions = model(x_context=x_context, y_context=y_context, x_query=x_query)
```

For regression, use `task="regression"` and a `numerical` target. The [tabular reference](references/tabular.md) shows batched scoring, and the [relational reference](references/relational.md) shows building linked tables, sampling and scoring with `KumoRelational`.
