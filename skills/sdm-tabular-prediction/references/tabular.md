# Tabular prediction with KumoTabular

## Check the installed version

```python
import sdm

print(sdm.__version__, hasattr(sdm.models, "KumoTabular"))
```

If `KumoTabular` is missing, say so and ask whether to upgrade `structured-data-models`. Do not substitute a different model silently.

## Model sizes

`size` is `"small"`, `"medium"` or `"large"` (the default). Use `"small"` for CPU runs, quick baselines and memory-constrained GPUs, and `"large"` for the best accuracy when GPU memory allows. `task="classification"` or `task="regression"` loads only that head; `task=None` loads both. Weights download from Hugging Face (`nvidia/Kumo-Tabular`) on first use.

## Limits

- One target column per call; multi-target and multilabel prediction are not supported.
- More than 10 classes is supported through error-correcting output codes (ECOC).
- The model was pretrained on tables with up to 60,000 rows and 100 columns. Larger contexts run but are outside the pretraining scope, so validate accuracy on a holdout before relying on them.
- The default recipe uses at most 500 feature columns per estimator. For wider tables, use at least `ceil(num_columns / 500)` estimators so every column can be used, or select features first.
- Missing values are handled natively. Do not impute unless the user asks.
- Datetime and text features are not used; see [data preparation](data-prep.md).

## Score in batches

To reuse one context across query batches, build each batch with the same feature columns and semantic types as `x_context`:

```python
model.fit(x=x_context, y=y_context)
try:
    batch_predictions = [model.predict(batch) for batch in x_query_batches]
finally:
    model.clear()
```

## Reproducibility and memory

- Unseeded calls give slightly different outputs because the default recipe shuffles column and category order. Pass `generator=torch.Generator(device=...).manual_seed(seed)` to the call or to `fit`.
- `estimator_batch_size` (default 1) controls how many estimators run at once; raising it is faster but uses more memory.

## Other single-table models

Use these only when the user names one. All follow the same `x_context`, `y_context`, `x_query` interface.

| Model         | Targets                                       | Limits and notes                                                                                                                                                                                                      |
| ------------- | --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TabICLv2`    | Classification, regression                    | Up to 60,000 rows and 100 columns; quantile regression output like KumoTabular                                                                                                                                        |
| `TabFM`       | Classification (up to 10 classes), regression | 1.6B parameters; regression returns point predictions in `"pred"`, not quantiles; weights are licensed for non-commercial use only, so confirm the user accepts that                                                  |
| `KumoLabsTLP` | Classification only, up to 8 classes          | 4.2B parameters with a language model; accepts text columns and `description`, `column_descriptions` and `class_descriptions` keyword arguments; posttrained on contexts up to 8,192 rows; see `examples/tabular/tlp` |

## Troubleshooting

| Symptom                                                                    | Fix                                                                                                                                                         |
| -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ValueError: Expected context and query features to share the same schema` | Build context and every query batch from the same `feature_columns` and one `feature_stypes` mapping                                                        |
| `RuntimeError` mentioning gradient-based training in `predict`             | The model is in train mode; call `model.eval()`                                                                                                             |
| CUDA out of memory                                                         | Use `size="small"` or `"medium"`, keep `estimator_batch_size=1`, or subsample the context (random, stratified, or most recent rows) and say so              |
| Weight download fails                                                      | No access to Hugging Face: ask the user to pre-download `nvidia/Kumo-Tabular` into the Hugging Face cache, or set `HF_TOKEN` if access needs authentication |
