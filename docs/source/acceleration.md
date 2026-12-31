# Accelerated Inference

This package provides several optimizations to accelerate latency, throughput, and peak memory of [structured data models](api/models) on NVIDIA GPUs:

| Technique                                         | When to use                                            | {py:meth}`~sdm.models.ICLModel.fit` | {py:meth}`~sdm.models.ICLModel.predict` | Peak Memory | Accuracy |
| ------------------------------------------------- | ------------------------------------------------------ | ----------------------------------- | --------------------------------------- | ----------- | -------- |
| {ref}`FP8 Attention <attention-backends>`         | Large contexts                                         | ⚡                                  | ⚡                                      | ⬇️          | ⚠️       |
| {ref}`Model Compilation <compiled-predictions>`   | Repeated inference                                     | {abbr}`N/A (Unsupported)`           | ⚡\*                                    | ⚠️          | ≈        |
| {ref}`CPU Offloading <cpu-offloading>`            | {py:meth}`~sdm.models.ICLModel.fit` runs out of memory | 🐢                                  | {abbr}`N/A (Not applicable)`            | ⬇️          | ≈        |
| {ref}`Estimator Batching <acceleration-batching>` | Small tables                                           | ⚡                                  | ⚡                                      | ⬆️          | ≈        |

<small style="display: block; margin-top: -1.5rem">\* Speedups apply after warm-up. The first {py:meth}`~sdm.models.ICLModel.predict` call triggers just-in-time compilation.</small>

The benchmarks below compare {ref}`FP8 attention <attention-backends>` and {ref}`model compilation <compiled-predictions>` against eager execution with 16-bit attention.
Select a model, GPU, and workload to explore how the gains change with context size, query batch size, and number of columns:

```{raw} html
{% from "benchmark.html.jinja" import chart with context %}
{{ chart("attention", "FP8 attention and torch.compile",
         ["Prediction speedup", "Fit speedup", "Throughput vs. latency"],
         {"Columns": 10, "Query rows": 1024, "Context rows": 131072}) }}
```

(attention-backends)=

## FP8 Attention

FP8 attention stores cached keys and values in 8 bits and uses FP8 matrix multiplication.
For small context or query batches, quantization can cost more time than it saves.

You can enable FP8 attention by customizing the attention backend a model uses.
For example, to enable FP8 attention in the ICL blocks in {py:class}`~sdm.models.KumoTabular`, write:

```python
import sdm

model = sdm.models.KumoTabular(
    device="cuda",
    attention_backend={"icl": "fp8"},
)
model.fit(x_context, y_context)
out = model.predict(x_query)
```

The `"fp8"` backend computes query quantization scales separately for each query batch.
Alternatively, `"fp8_query_scale"` to reuse per-head query scales fitted on the context rows during {py:meth}`~sdm.models.ICLModel.fit`, making query quantization independent of how prediction rows are batched.
See {py:class}`~sdm._attention.backends.base.AttentionBackend` for supported backends and GPU requirements.

## cuDNN Attention for Padded Inputs

Install the `cudnn` extra and select `attention_backend="cudnn"` on the model.
On CUDA, the backend uses cuDNN for supported FP16 and BF16 inference calls that supply valid key/value lengths. Calls outside those conditions use the Torch backend.
Warm up the target shape before CUDA graph capture so cuDNN can build its execution plan.

(compiled-predictions)=

## Model Compilation

For repeated calls to the same model, call {py:meth}`sdm.models.ICLModel.compile()` once to compile the underlying PyTorch model, enabling operation fusion and reducing execution overhead.
Preprocessing, {py:meth}`~sdm.models.ICLModel.fit`, and postprocessing remain eager.
It accepts all available options of {py:func}`torch.compile`:

```python
import sdm

model = sdm.models.KumoTabular(device="cuda")
model.compile()
out = model(x_context, y_context, x_query)
# or
model.fit(x_context, y_context)
out = model.predict(x_query)
```

While both {py:meth}`~sdm.models.ICLModel.forward` and {py:meth}`~sdm.models.ICLModel.predict` share the underlying network and weights, {py:func}`torch.compile` will create separate compiled graphs for them.
Compilation takes place just-in-time in each path the first time you use it.
As such, warm up each path with representative inputs before measuring latency.
Compiled models support varying number of rows or columns.
Other changes, such as a different input dtype, may trigger recompilation.

(cpu-offloading)=

## CPU Offloading

Use the `offload="cpu"` flag in {py:meth}`~sdm.models.ICLModel.fit` to reduce peak GPU memory usage and to scale to larger context sizes.
This will offload large intermediate tensors, such as per-cell embeddings, in pinned host memory and transfer them to the GPU in chunks when requested:

```python
import sdm

model = sdm.models.KumoTabular(device="cuda")
model.fit(x_context, y_context, offload="cpu")
out = model.predict(x_query)
```

Offloading reduces GPU memory usage at the cost of runtime.
Use it when {py:meth}`~sdm.models.ICLModel.fit` would otherwise run out of GPU memory.

```{raw} html
{{ chart("offload", "Peak GPU memory during fit", ["GPU peak (GiB)"],
         setup="100 numerical columns · 1 estimator · BF16") }}
```

If pinned memory allocation slows down {py:meth}`~sdm.models.ICLModel.fit`, see [PyTorch’s CUDA memory settings](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) for options to tune these allocations.

(acceleration-batching)=

## Estimator Batching

On small tables, run several estimators together to keep the GPU busy.
The `estimator_batch_size` option in {py:meth}`~sdm.models.ICLModel.forward` and {py:meth}`~sdm.models.ICLModel.fit` controls how many estimators run together:

```python
import sdm

model = sdm.models.KumoTabular(device="cuda")
model.fit(x_context, y_context, num_estimators=8, estimator_batch_size=4)
out = model.predict(x_query)
```

Increase `estimator_batch_size` from `1` (the default) until latency stops improving or you reach your GPU memory limit.
Set `estimator_batch_size=None` to batch as many compatible estimators as possible.
