# Installation

The `structured-data-models` package is available from Python 3.11 and PyTorch 2.7 onwards.
Install from PyPI:

```bash
pip install structured-data-models
```

Alternatively, install from `main` via:

```bash
pip install git+https://github.com/NVIDIA/structured-data-models.git
```

```{note}
For CUDA workloads, we highly recommend installing [`cudf`](https://docs.rapids.ai/install) as an additional dependency to keep dataframe-style operations on GPU and avoid unnecessary data movement.
```

## AMD GPUs (ROCm)

Models run on AMD GPUs through a [ROCm build of PyTorch](https://pytorch.org/get-started/locally).
Install it before `structured-data-models`, so that `pip` keeps the ROCm build instead of resolving a CUDA one:

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm10.2
pip install structured-data-models
```

ROCm builds of PyTorch expose AMD GPUs under the `"cuda"` device type, so code written for NVIDIA GPUs runs unchanged:

```python
import torch

import sdm

model = sdm.models.KumoTabular(device="cuda")  # AMD GPU on a ROCm build
```

The default `"torch"` attention backend is supported.
The `"fp8"`, `"fp8_query_scale"`, `"sage"`, and `"fa3"` {ref}`attention backends <attention-backends>` and [`cudf`](https://docs.rapids.ai/install) require NVIDIA GPUs.
On consumer AMD GPUs, PyTorch's fused attention kernels are experimental; setting `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` enables them and can speed up inference.

To check your setup, run [`examples/rocm_smoke_test.py`](https://github.com/NVIDIA/structured-data-models/blob/main/examples/rocm_smoke_test.py).
It compares tabular and forecasting predictions on the AMD GPU against the CPU.
