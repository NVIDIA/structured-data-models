# Accelerating Inference

Tune latency, throughput, and peak GPU memory use for [in-context learning](icl) on NVIDIA GPUs.
The examples assume the {ref}`context and query tensors <icl-interface>` are on the same GPU as the model.

## Cheat Sheet

| Technique                                         | When to use it           | Fit                       | Predict                      | Peak GPU memory | Accuracy    |
| ------------------------------------------------- | ------------------------ | ------------------------- | ---------------------------- | --------------- | ----------- |
| {ref}`FP8 attention <attention-backends>`         | Large contexts           | ✅ Faster                 | ✅ Faster                    | ✅ Lower        | ⚠️ May drop |
| {ref}`torch.compile <compiled-predictions>`       | Repeated inference       | {abbr}`N/A (Unsupported)` | ✅ Faster\*                  | Varies          | Similar     |
| {ref}`CPU offloading <cpu-offloading>`            | `fit` runs out of memory | ❌ Slower                 | {abbr}`N/A (Not applicable)` | ✅ Lower        | Similar     |
| {ref}`Estimator batching <acceleration-batching>` | Small tables             | ✅ Faster                 | ✅ Faster                    | ❌ Higher       | Similar     |

\* Speedups apply after warm-up. For tabular models, one-shot calls and `predict` compile separately on first use.

## Inference Performance

```{raw} html
{% from "benchmark.html.jinja" import chart with context %}
{{ chart("attention", "FP8 attention and torch.compile",
         ["Prediction speedup", "Fit speedup", "Throughput vs. latency"],
         {"Columns": 10, "Query rows": 1024, "Context rows": 131072}) }}
```

(attention-backends)=

## FP8 Attention

FP8 attention stores cached keys and values in 8 bits and uses FP8 matrix multiplication.
For small contexts or query batches, quantization can cost more time than it saves.

Enable `"fp8"` for attention across rows. The row encoder keeps the default `"torch"` backend.

```python
import sdm

model = sdm.models.KumoTabular(
    device="cuda",
    attention_backend={"icl": "fp8"},
)
model.fit(x_context, y_context)
out = model.predict(x_query)
```

The `"fp8"` backend scales each query batch separately. Check accuracy against `"torch"` on held-out queries at the batch sizes you plan to use.

See {py:class}`~sdm._attention.backends.base.AttentionBackend` for supported backends and GPU requirements.

(compiled-predictions)=

## `torch.compile`

Call {py:meth}`~sdm.models.ICLModel.compile` once on the model instance. It accepts {py:func}`torch.compile` options and changes the model in place.
SDM compiles the network. Preprocessing, `fit`, and postprocessing run eagerly.

```python
import sdm

model = sdm.models.KumoTabular(device="cuda")
model.compile()
```

If the context changes with each query batch, pass it directly to the model:

```python
out = model(x_context, y_context, x_query)
```

If several query batches share the same context, call `fit` once and reuse the cached context:

```python
model.fit(x_context, y_context)
outputs = [model.predict(batch) for batch in x_query.split(1024)]
```

One-shot inference and `predict` share weights but use separate compiled graphs because only `predict` reads the fitted cache.
PyTorch compiles each path the first time you use it. Warm up each path you use before measuring latency.

To [reuse compiled code across datasets](https://github.com/NVIDIA/structured-data-models/blob/main/examples/tabular/compile_predict.py), call `fit` again on the same instance.
SDM can reuse a graph when the number of rows or columns changes. Other changes, such as a different input dtype, may trigger recompilation.

Calls that require gradients and one-shot calls with `offload="cpu"` run eagerly.
{py:class}`~sdm.models.KumoRelational` compiles selected steps of `predict` only.

(cpu-offloading)=

## CPU Offloading

{py:class}`~sdm.models.KumoTabular`, {py:class}`~sdm.models.TabFM`, and {py:class}`~sdm.models.TabICLv2` support `offload="cpu"` to reduce peak GPU memory usage during `fit`.
With this option, SDM stores large intermediate tensors, such as per-cell embeddings, in pinned host memory and transfers them to the GPU in chunks.

These transfers can slow down `fit`.
On small tables, the GPU transfer buffers can use more memory than offloading saves.

```python
import sdm

model = sdm.models.KumoTabular(device="cuda")
model.fit(x_context, y_context, offload="cpu")
out = model.predict(x_query)
```

Run `fit` on an NVIDIA GPU with `estimator_batch_size=1` (the default).
For classification, offloading supports up to 10 classes.

```{raw} html
{{ chart("offload", "Peak GPU memory during fit", ["GPU peak (GiB)"],
         setup="100 numerical columns · 1 estimator · BF16") }}
```

If pinned memory allocation slows down `fit`, see [PyTorch’s CUDA memory settings](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management).

(acceleration-batching)=

## Estimator Batching

On small tables, run several estimators together to keep the GPU busy.
`num_estimators` sets the {ref}`ensemble <icl-ensembling>` size. `estimator_batch_size` limits how many estimators run together during `fit` and `predict`.

```python
import sdm

model = sdm.models.KumoTabular(device="cuda")
model.fit(x_context, y_context, num_estimators=8, estimator_batch_size=4)
out = model.predict(x_query)
```

Keep `num_estimators` fixed. Increase `estimator_batch_size` from `1` (the default) until latency stops improving or you reach your GPU memory limit.
Set `estimator_batch_size=None` to batch as many compatible estimators as possible. See {py:meth}`~sdm.models.ICLModel.fit` for compatibility rules.
