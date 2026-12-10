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

## Optional Dependencies

Install additional dependencies separately for the components you use.
The dataset-quality filters in {py:func}`~sdm.prior.should_drop` require `scikit-learn` when `drop_trivial` or `drop_unlearnable` is enabled:

```bash
pip install scikit-learn
```

```{note}
For CUDA workloads, we highly recommend installing [`cudf`](https://docs.rapids.ai/install) as an additional dependency to keep dataframe-style operations on GPU and avoid unnecessary data movement.
```
