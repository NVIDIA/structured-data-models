# Tabular prediction with KumoTabular

Values below come from `sdm.models.KumoTabular` in the installed package. When they disagree with the installed version, trust its class attributes (`KumoTabular.metadata`, `supported_target_stypes`) and docstring.

## Check the installed version

```python
import sdm

print(sdm.__version__, hasattr(sdm.models, "KumoTabular"))
```

If `KumoTabular` is missing, say so and ask whether to upgrade `structured-data-models`. Do not substitute a different model silently.

## Model sizes

| `size`              | Parameters (approx.)    | Use                                                |
| ------------------- | ----------------------- | -------------------------------------------------- |
| `"small"`           | 27M                     | CPU runs, quick baselines, memory-constrained GPUs |
| `"medium"`          | between small and large | Most GPU runs                                      |
| `"large"` (default) | 216M                    | Best accuracy when GPU memory allows               |

`task="classification"` or `task="regression"` loads only that head; `task=None` loads both. Weights come from the Hugging Face repository `nvidia/Kumo-Tabular` on first use and are cached by `huggingface_hub`. The code is Apache-2.0 and the weights are OpenMDW-1.1.

## Limits

- One target column per call; multi-target and multilabel prediction are not supported.
- More than 10 classes is supported through error-correcting output codes (ECOC).
- The model was pretrained on tables with up to 60,000 rows and 100 columns. Larger contexts run but are outside the pretraining scope, so validate accuracy on a holdout before relying on them.
- The default recipe uses at most 500 feature columns per estimator. For wider tables, use at least `ceil(num_columns / 500)` estimators so every column can be used, or select features first.
- Missing values are handled natively. Do not impute unless the user asks.
- Datetime and text features are not consumed; see [data preparation](data-prep.md).

## Score in batches

To reuse one context across query batches, build each batch with the same feature columns and semantic types as `x_context`:

```python
model.fit(x=x_context, y=y_context)
try:
    batch_predictions = [model.predict(batch) for batch in x_query_batches]
finally:
    model.clear()
```

## Reproducibility and ensembling

- Unseeded calls give slightly different outputs because the default recipe shuffles columns and picks preprocessing variants at random. Pass `generator=torch.Generator(device=...).manual_seed(seed)` to the call or to `fit`.
- `num_estimators` sets how many preprocessed views are averaged; more estimators usually improve stability at a linear cost in time.
- `estimator_batch_size` (default 1) controls how many estimators run at once; raising it is faster but uses more memory.

## Other single-table models

Use these only when the user names one. All follow the same `x_context`, `y_context`, `x_query` interface.

| Model         | Targets                                       | Limits and notes                                                                                                                                                                                                      |
| ------------- | --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TabICLv2`    | Classification, regression                    | Up to 60,000 rows and 100 columns; quantile regression output like KumoTabular; BSD-3-Clause weights                                                                                                                  |
| `TabFM`       | Classification (up to 10 classes), regression | 1.6B parameters; regression returns point predictions in `"pred"`, not quantiles; weights are licensed for non-commercial use only, so confirm the user accepts that                                                  |
| `KumoLabsTLP` | Classification only, up to 8 classes          | 4.2B parameters with a language model; accepts text columns and `description`, `column_descriptions` and `class_descriptions` keyword arguments; posttrained on contexts up to 8,192 rows; see `examples/tabular/tlp` |

## Troubleshooting

| Symptom                                                                    | Cause                                                                | Fix                                                                                                                                            |
| -------------------------------------------------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Warning that `datetime` or `text` columns "will not be consumed"           | Unsupported feature type                                             | Follow [data preparation](data-prep.md); report which columns were dropped                                                                     |
| `ValueError: Expected context and query features to share the same schema` | Different columns, order or semantic types between context and query | Build both from the same `feature_columns` and one `feature_stypes` mapping                                                                    |
| `ValueError: Expected target to have exactly one column`                   | More than one target column                                          | Predict one target per call                                                                                                                    |
| `RuntimeError: ... not yet fitted`                                         | `predict` called before `fit` or after `clear`                       | Call `fit` first                                                                                                                               |
| `RuntimeError` mentioning gradient-based training in `predict`             | Model left in train mode                                             | Call `model.eval()`                                                                                                                            |
| CUDA out of memory                                                         | Context too large for the device                                     | Use `size="small"` or `"medium"`, keep `estimator_batch_size=1`, or subsample the context (random, stratified, or most recent rows) and say so |
| Weight download fails                                                      | No network access to Hugging Face                                    | Ask the user to pre-download `nvidia/Kumo-Tabular` into the Hugging Face cache, or set `HF_TOKEN` if access needs authentication               |
