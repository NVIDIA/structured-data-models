# Evaluation and reporting

## Outputs

`KumoTabular` and `KumoRelational` return a `TableTensor` with one row per query row, in query order.

- Classification: one probability column per class seen in the context, named by the class label as a string (for example `"0"` and `"1"`).
- Regression: 999 quantile columns `q001` to `q999`. `predictions["q500"].numerical` is the median point prediction; `q050` and `q950` bound a 90% interval.
- `predictions.to_pandas()` converts the output. When scoring in batches, concatenate outputs in batch order.

Check that the number of output rows equals the number of query rows before joining predictions back on the row key.

## Align predictions with labels

Build a categorical `y_query` in the same row order as the query.

- `sdm.evaluation.to_class_indices(predictions, y_query)` returns `(scores, indices)` with scores reordered to the target's category order, for multiclass metrics.
- `sdm.evaluation.to_binary_class(predictions, y_query, positive_class=...)` returns positive-class scores and binary labels. Pass the actual positive label in its original type, such as the int `1` for 0/1 labels; the string `"1"` fails with an unclear `AttributeError`.
- If the query contains a class absent from the context, `to_class_indices` raises `ValueError: Target contains classes missing from prediction`. Report the missing class and its count. With the user's agreement, add context rows of that class only from labeled data available before the query time and not in the query set; never move holdout rows into the context. Pass `missing_score=0.0` only when the user accepts scoring the class as never predicted, and say so in the report.

## Metrics

SDM does not choose metrics. Unless the user names one:

| Task                      | Metric                                                          | Computed from                                |
| ------------------------- | --------------------------------------------------------------- | -------------------------------------------- |
| Binary classification     | ROC AUC, plus average precision when the positive class is rare | Positive-class scores from `to_binary_class` |
| Multiclass classification | Accuracy and log loss                                           | Scores and indices from `to_class_indices`   |
| Regression                | MAE, plus RMSE when large errors matter                         | `q500` median                                |

## Report

Lead with any column SDM dropped or did not use, and with any missing-class handling. Then report:

- The model, size and number of estimators, and the seed if one was used.
- Context and query row counts, and any rows left out of both because their label window overlapped the holdout.
- The features used and the columns excluded, with reasons.
- The metric, its split, and how many query rows it covers.
- The path of any file written, with its columns and row count.
