# Accelerating Inference

By default, an {py:class}`~sdm.models.ICLModel` runs in FP32, executes ensemble estimators one at a time, uses PyTorch's standard scaled dot-product attention, and runs eagerly so that it works across CPUs and GPUs.
On NVIDIA GPUs, you can accelerate [in-context learning](icl) inference without changing the prediction workflow by combining mixed precision, estimator batching, specialized attention backends, and {py:func}`torch.compile`.

```{note}
When predicting multiple query batches against the same context, call {py:meth}`~sdm.models.ICLModel.fit` once and reuse it across {py:meth}`~sdm.models.ICLModel.predict` calls to avoid recomputing the context side of the model (see {ref}`icl-interface`).
```

## Mixed Precision

An {py:class}`~sdm.models.ICLModel` does **not** enable mixed precision by default, and instead respects the caller's active PyTorch autocast context ([`torch.amp.autocast()`](https://docs.pytorch.org/docs/stable/amp)):

```python
import torch
import sdm

model = sdm.models.KumoTabular(device="cuda")
with torch.amp.autocast("cuda", dtype=torch.float16):
    model.fit(x_context, y_context)
    out = model.predict(x_query)
```

Preprocessing and postprocessing routines remain outside the model's autocast policy and run with the dtypes of the inputs.
On CUDA GPUs, running in `torch.float16` or `torch.bfloat16` reduces latency and memory use, and is required for some attention backends (such as `"fa3"`).

## Estimator Batching

When ensembling with `num_estimators` (see {ref}`icl-ensembling`), estimators run one at a time by default (`estimator_batch_size=1`) to keep peak GPU memory low.
Pass `estimator_batch_size` to {py:meth}`~sdm.models.ICLModel.forward` or {py:meth}`~sdm.models.ICLModel.fit` to run multiple consecutive estimators together in one model call, or `estimator_batch_size=None` to batch as many as possible:

```python
model.fit(
    x_context,
    y_context,
    num_estimators=8,
    estimator_batch_size=4,
)
out = model.predict(x_query)
```

Estimators fitted together are predicted together.
Estimators whose preprocessed tables differ in shape, dtype, or target class set—or calls with `related_tables`—automatically run in separate calls.
Because peak device memory scales with `estimator_batch_size`, reduce it if you hit out-of-memory errors on large tables.

(cpu-offloading)=

## CPU Offloading

CPU offloading is available for {py:class}`~sdm.models.KumoTabular`, {py:class}`~sdm.models.TabFM`, and {py:class}`~sdm.models.TabICLv2`.
For large tables, use `model.fit(x_context, y_context, offload="cpu")` to keep intermediate activations in pinned host memory while the model runs on CUDA.

If allocating large pinned buffers slows down fitting, you can let PyTorch use multiple CPU threads to register host memory.
Place this optional setting at the top of your script, before importing `torch` or `sdm`.

```python
import os

os.environ["PYTORCH_ALLOC_CONF"] = (
    "pinned_use_cuda_host_register:True,pinned_num_register_threads:8"
)
```

This setting applies to the entire process. If you already set `PYTORCH_ALLOC_CONF`, add these options to your existing configuration.
See [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) for details.

## Attention Backends

Pass `attention_backend` when creating a model to choose the kernel that computes attention and the storage format for cached keys and values:

```python
import torch
import sdm

model = sdm.models.KumoTabular(
    device="cuda",
    attention_backend={"icl": "fp8"},
)
with torch.amp.autocast("cuda", dtype=torch.float16):
    model.fit(x_context, y_context)
    out = model.predict(x_query)
```

```{note}
`attention_backend` is supported by {py:class}`~sdm.models.KumoTabular`, {py:class}`~sdm.models.TabICLv2`, and {py:class}`~sdm.models.TabFM`.
```

### Built-In Backends

| Backend             | Computation                                                                                                                                           | Requirements                                                                                            |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `"torch"`           | PyTorch {py:func}`~torch.nn.functional.scaled_dot_product_attention` ({py:class}`~sdm.nn.attention_backend.TorchAttentionBackend`, default)           | Any CPU or GPU; supports masks, causal attention, dropout, and gradients.                               |
| `"fa3"`             | FlashAttention-3 ({py:class}`~sdm.nn.attention_backend.FlashAttention3Backend`)                                                                       | Optional `flash-attn-3` wheel; Hopper GPUs (SM 9.0), FP16/BF16; no masks, causal attention, or dropout. |
| `"fp8"`             | Triton FP8 (E4M3) {math}`QK^\top` and {math}`PV`, computing query scales per call ({py:class}`~sdm.nn.attention_backend.FP8AttentionBackend`)         | SM 8.9, 9.0, 12.0, or 12.1; head dim in `{32, 64, 128, 256}`; inference only; no masks or padding.      |
| `"fp8_query_scale"` | Same Triton FP8 kernel, reusing fitted query scales from `fit` (batch-invariant; {py:class}`~sdm.nn.attention_backend.FP8QueryScaleAttentionBackend`) | Same as `"fp8"`.                                                                                        |
| `"sage"`            | Triton INT8 {math}`QK^\top` and FP8 (E4M3) {math}`PV` ({py:class}`~sdm.nn.attention_backend.SageAttentionBackend`)                                    | Same as `"fp8"`.                                                                                        |

On Blackwell GPUs, `"fp8"` speeds up end-to-end {py:class}`~sdm.models.KumoTabular` inference by up to 1.5–1.7× (and `"sage"` by up to 2×) on large contexts (100K+ rows) relative to 16-bit `"torch"` attention, with minimal accuracy loss, and automatically stores cached `"icl"` keys and values in 8-bit.
On smaller tables (a few thousand context rows or fewer), `"torch"` (or `"fa3"` on Hopper) is faster due to quantization overhead.

If the configured backend rejects the inputs or attention options, the layer raises a `RuntimeError`.
For quantized keys and values, select a backend that supports their format or explicitly dequantize them before calling attention.
To list registered backends or implement a custom kernel, see {py:class}`~sdm.nn.attention_backend.AttentionBackend`.

### Layer Groups

`attention_backend` accepts either:

- A **backend name or {py:class}`~sdm.nn.attention_backend.AttentionBackend` instance** applied to all attention layers (*e.g.*, `attention_backend="fa3"`).
- A **mapping** from layer group to backend name or instance (*e.g.*, `attention_backend={"icl": "sage"}`). Omitted groups default to `"torch"`, and unknown group names raise a `ValueError`.

Tabular models define two groups (exposed on `model.attention_groups`):

- `"icl"` — in-context attention across rows.
- `"row_embedding"` — attention layers inside the row encoder.

8-bit backends (`"fp8"`, `"fp8_query_scale"`, `"sage"`) only support `"icl"`, so pass them via a mapping such as `{"icl": "fp8"}`.

## Compiled Predictions

An {py:class}`~sdm.models.ICLModel` can run its predictions compiled with {py:func}`torch.compile`.
Compilation is opt-in: call `model.compile()` on the model before predicting (similar to {py:meth}`torch.nn.Module.compile`).

```python
import sdm

model = sdm.models.KumoTabular(device="cuda")
model.compile()
model.fit(x_context, y_context)
model.predict(x_query)  # Compiles on the first call.
```

```{note}
Compiled predictions are experimental.
They are supported by {py:class}`~sdm.models.KumoTabular`, {py:class}`~sdm.models.TabICLv2`, {py:class}`~sdm.models.TabFM`, and {py:class}`~sdm.models.KumoRelational`.
```

### Compile Once, Fit on Any Table

The compiled model does not belong to the table it was compiled with.
Context rows, query rows, columns, and estimator batch sizes are marked dynamic automatically, and the model sees tensors only, not the names of the columns or of the classes.
You can therefore fit the same model on another dataset and predict without compiling again (see [`examples/tabular/compile_predict.py`](https://github.com/NVIDIA/structured-data-models/blob/main/examples/tabular/compile_predict.py)):

```python
model = sdm.models.KumoTabular(device="cuda")
model.compile()

model.fit(x_a, y_a)  # 300 rows, 30 columns, 2 classes
model.predict(x_a_query)  # Compiles.

model.fit(x_b, y_b)  # 100 rows, 13 columns, 3 classes
model.predict(x_b_query)  # Reuses the compiled model.
```

### What Runs Compiled

Only the neural network of a prediction that follows a fit runs compiled:

| Call                                                | Compiled |
| --------------------------------------------------- | -------- |
| {py:meth}`~sdm.models.ICLModel.fit`                 | No       |
| {py:meth}`~sdm.models.ICLModel.predict` after a fit | Yes      |
| `model(x_context, y_context, x_query)`              | No       |
| Training, and any prediction with gradients         | No       |

Within a compiled prediction, preprocessing of the query still runs uncompiled, and queries with zero rows run uncompiled.
For classification with more than 10 classes, {py:class}`~sdm.models.KumoTabular` reuses the compiled model via {py:class}`~sdm.models.ECOC`, whereas {py:class}`~sdm.models.TabICLv2` and {py:class}`~sdm.models.KumoRelational` run hierarchical classification uncompiled ({py:class}`~sdm.models.TabFM` supports at most 10 classes).

### Warm-Up

The first prediction compiles the model, which takes from seconds to minutes.
A later prediction only compiles again when it differs in more than the numbers of rows, columns, or estimator batch size:

- **Another task:** classification and regression each have their own model.
- **Unstacked vs. batched estimators:** `estimator_batch_size=1` passes unstacked 2D tables, whereas `estimator_batch_size > 1` stacks estimators into 3D batches, so the two compile separately (any batched sizes `>= 2` share one compiled model).
- **One column or none:** PyTorch compiles separate code for sizes of zero and one even when a dimension is dynamic; see [The Zero-One Specialization Problem](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/dynamic_shapes_zero_one_specialization.html). Tables of two or more columns share one compiled model, and single-row queries are padded internally so queries of any positive row count share one compiled model.

To keep compilation out of the predictions that matter, run each such case once beforehand on any table.
Compiled code is tuned for the sizes it was compiled with, so warm up with a query of a realistic number of rows.

The [benchmarks](https://github.com/NVIDIA/structured-data-models/tree/main/benchmark) warm up in this way when run with `--compile`.

### Configuration

Pass any {py:func}`torch.compile` keyword arguments (*e.g.*, `mode`, `backend`, or `options`) directly to `model.compile()`:

```python
model = sdm.models.KumoTabular(device="cuda")
model.compile(mode="max-autotune-no-cudagraphs")
```

By default, SDM passes `dynamic=False` (so only the marked row, column, and estimator batch dimensions are dynamic), `isolate_recompiles=True`, and—when using the default Inductor backend without an explicit `mode`—`options={"allow_buffer_reuse": False}`.
