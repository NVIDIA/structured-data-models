# Accelerating Inference

Tune latency, throughput, and peak GPU memory use for [in-context learning](icl) on NVIDIA GPUs.
The examples assume the {ref}`context and query tensors <icl-interface>` are on the same GPU as the model.

## Cheat Sheet

| Technique                                         | When to use it           | Fit                       | Predict                      | Peak GPU memory | Accuracy    |
| ------------------------------------------------- | ------------------------ | ------------------------- | ---------------------------- | --------------- | ----------- |
| {ref}`FP8 attention <attention-backends>`         | Large contexts           | ✅ Faster                 | ✅ Faster                    | ✅ Lower        | ⚠️ May drop |
| {ref}`torch.compile <compiled-predictions>`       | Repeated predictions     | {abbr}`N/A (Unsupported)` | ✅ Faster\*                  | Varies          | Similar     |
| {ref}`CPU offloading <cpu-offloading>`            | `fit` runs out of memory | ❌ Slower                 | {abbr}`N/A (Not applicable)` | ✅ Lower        | Similar     |
| {ref}`Estimator batching <acceleration-batching>` | Small tables             | ✅ Faster                 | ✅ Faster                    | ❌ Higher       | Similar     |

\* Speedups apply after warm-up. The first `predict` call triggers just-in-time compilation.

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

You can choose a backend for each group of attention layers.
This KumoTabular example uses FP8 for in-context learning and SageAttention throughout the row encoder.

```python
import sdm

model = sdm.models.KumoTabular(
    device="cuda",
    attention_backend={"icl": "fp8", "row_embedding": "sage"},
)
model.fit(x_context, y_context)
out = model.predict(x_query)
```

### How the backend handles keys and values

During `fit`, KumoTabular stores the keys and values projected from the inducing points and the ICL context.
The selected kernels read those quantized projections directly during `fit` and `predict`.
When inducing points attend to context cells or cells attend within a row, the row encoder supplies plain tensors.
The same SageAttention backend quantizes those tensors for the current call and discards the temporary quantized data afterward.

The names `"fp8"`, `"fp8_query_scale"` and `"sage"` all select `plain_kv="quantize"`.
To change how a backend handles plain inputs, pass a backend instance.

| `plain_kv`   | Both K and V are plain               | Both K and V have the kernel's format |
| ------------ | ------------------------------------ | ------------------------------------- |
| `"quantize"` | Quantize and run the selected kernel | Run the selected kernel               |
| `"torch"`    | Run PyTorch attention                | Run the selected kernel               |
| `"error"`    | Raise `RuntimeError`                 | Run the selected kernel               |

The choice applies to every call, including one-shot inference without a fitted cache.
Mixed inputs, incompatible quantized formats and unsupported kernel options raise `RuntimeError`.
SDPA never retries a failed call with another kernel.
Omitting a group selects PyTorch for the entire group.

For example, KumoTabular's `fit(offload="cpu")` needs log-sum-exp outputs from partial attention over plain context cells.
The quantized kernels cannot return these outputs. Select PyTorch for plain inputs while keeping SageAttention for the fitted inducing points.

```python
from sdm._attention.backends import SageAttentionBackend

model = sdm.models.KumoTabular(
    device="cuda",
    attention_backend={"row_embedding": SageAttentionBackend(plain_kv="torch")},
)
```

To store the row encoder's cache in 8 bits while using PyTorch for attention, pass a cache format explicitly.
PyTorch then dequantizes the same stored keys and values during both `fit` and `predict`.

```python
from sdm._attention.backends import TorchAttentionBackend
from sdm._attention.kv_cache_formats import Int8KeyFloat8Value

model = sdm.models.KumoTabular(
    device="cuda",
    attention_backend={
        "icl": "fp8",
        "row_embedding": TorchAttentionBackend(kv_cache_format=Int8KeyFloat8Value()),
    },
)
```

### Which values share a scale?

For a projection of shape `[B, S, H, d]`, a row is the vector `X[b, s, h, :]` of `d` channels at one sequence position in one head.
In column attention, the sequence can contain training rows or inducing points. In row attention, it contains cells and readout tokens.
A quantization group is the set of values that share a scale. For example, grouping every `g` channels within a row gives scales of shape `[B, S, H, ceil(d/g)]`.

| Projection    | Values sharing one scale                                        | Scale shape             |
| ------------- | --------------------------------------------------------------- | ----------------------- |
| FP8 Q, K or V | All positions and channels in one head                          | `[B, 1, H, 1]`          |
| Sage INT8 Q   | One row                                                         | `[B, S, H, 1]`          |
| Sage INT8 K   | Up to 64 consecutive positions in one head, across all channels | `[B, ceil(S/64), H, 1]` |
| Sage FP8 V    | One channel in one head across all positions                    | `[B, 1, H, d]`          |

Here `S` and `H` refer to each projection's sequence length and head count.
When inducing points attend to training cells, `S = I` for Q and `S = R_train` for K and V.
In the other direction, the cells attend to `I` inducing points.
For KumoTabular Large with `C = 10` columns, each row-embedding layer stores K and V of shape `[C, I, H, d] = [10, 256, 4, 64]` per estimator.
SageAttention stores K scales of shape `[10, 4, 4, 1]` and V scales of shape `[10, 1, 4, 64]`.
These shapes are independent of `R_train`. The ICL cache grows with `R_train`.

Dynamic quantization calculates scales from the current input.
The backend can do this in a separate kernel or inside attention.
For example, SageAttention quantizes Q inside its split-KV kernel and uses a separate Q quantization kernel on its regular path.
Both backends prepare plain K/V before attention because centering each key requires the mean over all key positions.

The `"fp8"` backend scales each query batch separately. Check accuracy against `"torch"` on held-out queries at the batch sizes you plan to use.

See {py:class}`~sdm._attention.backends.base.AttentionBackend` for supported backends and GPU requirements.

(compiled-predictions)=

## `torch.compile`

For repeated predictions, call `model.compile()` once before `predict`. It accepts {py:func}`torch.compile` options.
SDM compiles the prediction network. `fit` and preprocessing run eagerly.

```python
import sdm

model = sdm.models.KumoTabular(device="cuda")
model.compile()
model.fit(x_context, y_context)
out = model.predict(x_query)
```

Warm up with a representative query batch before measuring latency.
To reuse compiled code across datasets, [call `fit` again on the same model](https://github.com/NVIDIA/structured-data-models/blob/main/examples/tabular/compile_predict.py).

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
