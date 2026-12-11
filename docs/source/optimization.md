# Inference Optimization

By default, an {py:class}`~sdm.models.ICLModel` runs in FP32 using PyTorch's standard scaled dot-product attention so that it works across CPUs and GPUs.
On NVIDIA GPUs, inference latency and memory use can be reduced without changing the [in-context learning](icl) workflow by opting into lower-precision compute and specialized kernels where supported.

## Attention Backends

Pass `attention_backend` when creating a model to choose the kernel that computes attention:

```python
import torch
import sdm

model = sdm.models.KumoTabular(
    device="cuda",
    attention_backend={"icl": "fp8"},
)
with torch.amp.autocast("cuda", torch.float16):
    model.fit(x_context, y_context)
    out = model.predict(x_query)
```

```{note}
`attention_backend` is supported by {py:class}`~sdm.models.KumoTabular`, {py:class}`~sdm.models.TabICLv2`, and {py:class}`~sdm.models.TabFM`.
```

### Built-In Backends

| Backend             | Computation                                                                                          | Requirements                                                                                       |
| ------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `"torch"`           | PyTorch {py:func}`~torch.nn.functional.scaled_dot_product_attention` (default)                       | Any CPU or GPU; supports masks, causal attention, dropout, and gradients.                          |
| `"fa3"`             | FlashAttention-3                                                                                     | Hopper GPUs (SM 9.0), FP16/BF16; no masks, causal attention, or dropout.                           |
| `"fp8"`             | Triton FP8 (E4M3) {math}`QK^\top` and {math}`PV`, computing query scales per call                    | SM 8.9, 9.0, 12.0, or 12.1; head dim in `{32, 64, 128, 256}`; inference only; no masks or padding. |
| `"fp8_query_scale"` | Same Triton FP8 kernel, reusing fitted query scales from `fit` (batch-invariant)                     | Same as `"fp8"`.                                                                                   |
| `"sage"`            | Triton INT8 {math}`QK^\top` and FP8 (E4M3) {math}`PV` (SageAttention2++)                             | Same as `"fp8"`.                                                                                   |

If a layer cannot run with its configured backend, it raises a `RuntimeError` rather than falling back silently.
To list registered backends or implement a custom kernel, see {py:class}`~sdm.nn.attention_backend.AttentionBackend`.

### Layer Groups

`attention_backend` accepts either:

- A **backend name** applied to all attention layers (*e.g.*, `attention_backend="fa3"`).
- A **mapping** from layer group to backend name (*e.g.*, `attention_backend={"icl": "sage"}`). Omitted groups default to `"torch"`, and unknown group names raise a `ValueError`.

Tabular models define two groups (exposed on `model.attention_groups`):

- `"icl"` — in-context attention across rows.
- `"row_embedding"` — attention layers inside the row encoder.

8-bit backends (`"fp8"`, `"fp8_query_scale"`, `"sage"`) only support `"icl"`, so pass them via a mapping such as `{"icl": "fp8"}`.
