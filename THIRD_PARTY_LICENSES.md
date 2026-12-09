# Third-Party Software

This project contains code or documentation derived from the following third-party projects.
Runtime, test, and documentation dependencies are declared in [`pyproject.toml`](pyproject.toml)/[`uv.lock`](uv.lock), and example/benchmark dependencies are resolved separately and are not bundled with this repository.

## scikit-learn

- Source: https://github.com/scikit-learn/scikit-learn
- License: BSD 3-Clause
- Copyright: Copyright (c) 2007-2026 The scikit-learn developers.
- License terms: https://github.com/scikit-learn/scikit-learn/blob/main/COPYING

`scikit-learn` is an optional dependency installed with `structured-data-models[prior]`; its source code is not bundled with this repository.

## TabICLv2

- Source: https://github.com/soda-inria/tabicl
- License: BSD 3-Clause
- License terms: [`sdm/models/tabiclv2/LICENSE`](sdm/models/tabiclv2/LICENSE)
- Optional pretrained weights: https://huggingface.co/jingang/TabICL

The [`sdm/models/tabiclv2/`](sdm/models/tabiclv2/) and [`sdm/models/kumo/relational`](sdm/models/kumo/relational) implementations contain code derived from [`TabICLv2`](https://github.com/soda-inria/tabicl).

## TabFM

- Source: https://github.com/google-research/tabfm
- Code license: Apache License 2.0
- License terms: [`sdm/models/tabfm/LICENSE`](sdm/models/tabfm/LICENSE)
- Optional pretrained weights: https://huggingface.co/google/tabfm-1.0.0-pytorch
- Weights license: [TabFM Non-Commercial License v1.0](https://huggingface.co/google/tabfm-1.0.0-pytorch/blob/main/LICENSE)

The [`sdm/models/tabfm/`](sdm/models/tabfm/) implementation contains code derived from [`TabFM`](https://github.com/google-research/tabfm).
Its weights are not bundled with this project and may be downloaded only after the user accepts their separate license.

## Chronos-2

- Source: https://github.com/amazon-science/chronos-forecasting
- License: Apache License 2.0
- License terms: [`sdm/models/chronos2/LICENSE`](sdm/models/chronos2/LICENSE)
- Optional pretrained weights: https://huggingface.co/amazon/chronos-2

The [`sdm/models/chronos2/`](sdm/models/chronos2/) implementation contains code derived from [`Chronos2`](https://github.com/amazon-science/chronos-forecasting).

## Chronos-3

- Source: [Chronos Forecasting v3.0.0, commit `e92ce1f`](https://github.com/amazon-science/chronos-forecasting/tree/e92ce1f306e69c4a2f734057178dc33b7d11e218)
- Code and weights license: Apache License 2.0
- License terms: [`sdm/models/chronos3/LICENSE`](sdm/models/chronos3/LICENSE) and [`sdm/models/chronos3/NOTICE`](sdm/models/chronos3/NOTICE)
- Optional pretrained weights: [Tiny](https://huggingface.co/amazon/chronos-3-tiny/tree/2e83f1493447bff4ff28c9e810298afca3d52273), [Mini](https://huggingface.co/amazon/chronos-3-mini/tree/5cb6b99d5bc3d8c2817dd54045e683835aba4746), [Small](https://huggingface.co/amazon/chronos-3-small/tree/807c03969daac1d7048aa2af2b7dadcee11d4747), [Base](https://huggingface.co/amazon/chronos-3-base/tree/82143e8cca0640097599f53020829e66423e1f20), and [Large](https://huggingface.co/amazon/chronos-3-large/tree/7145d9f8c5e26d06b13dd03a26cb3276e22be9f6)

Numerical forecasting code derived from Chronos-3 is in [`sdm/models/chronos3/`](sdm/models/chronos3/).

## TimesFM 3.0

- Source: https://github.com/google-research/timesfm
- Code license: Apache License 2.0
- License terms: [`sdm/models/timesfm3/LICENSE`](sdm/models/timesfm3/LICENSE)
- Optional pretrained weights: https://huggingface.co/google/timesfm-3.0-pytorch
- Weights license: [TimesFM Non-Commercial License v1.0](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE)

The [`sdm/models/timesfm3/`](sdm/models/timesfm3/) implementation contains code derived from [`TimesFM`](https://github.com/google-research/timesfm).
Its weights are not bundled with this project and may be downloaded only after the user accepts their separate license.

## Timestral

- Source: https://github.com/mistralai/timestral
- Code license: Apache License 2.0
- License terms: [`sdm/models/timestral/LICENSE`](sdm/models/timestral/LICENSE)
- Optional pretrained weights: https://huggingface.co/collections/mistralai/timestral
- Weights license: [Modified MIT License](https://huggingface.co/mistralai/Timestral-209M/blob/main/LICENSE)

The [`sdm/models/timestral/`](sdm/models/timestral/) implementation contains code derived from [`Timestral`](https://github.com/mistralai/timestral).

## DPM-Solver

- Source: https://github.com/LuChengTHU/dpm-solver
- License: MIT
- License terms: [`third_party/dpm-solver/LICENSE`](third_party/dpm-solver/LICENSE)

The [`sdm/models/kumo/timeseries/anomaly`](sdm/models/kumo/timeseries/anomaly) implementation contains code derived from [DPM-Solver](https://github.com/LuChengTHU/dpm-solver).

## TabPFN Extensions

- Source: https://github.com/PriorLabs/tabpfn-extensions
- License: Apache License 2.0
- License terms: [`third_party/tabpfn-extensions/LICENSE`](third_party/tabpfn-extensions/LICENSE)

The [`sdm/models/base/ecoc.py`](sdm/models/base/ecoc.py) implementation contains code derived from [`TabPFN Extensions`](https://github.com/PriorLabs/tabpfn-extensions).

## TILE

- Source: https://github.com/soda-inria/tile
- License: BSD 3-Clause License
- License terms: [`third_party/tile/LICENSE`](third_party/tile/LICENSE)

The [`sdm/processing/text/tile.py`](sdm/processing/text/tile.py) implementation contains code derived from [`TILE`](https://github.com/soda-inria/tile).

## SageAttention

- Source: https://github.com/thu-ml/SageAttention
- License: Apache License 2.0
- License terms: [`third_party/sageattention/LICENSE`](third_party/sageattention/LICENSE)

The [`sdm/_kernels/triton/attn_fwd__qk_i8__pv_e4m3__scale_block.py`](sdm/_kernels/triton/attn_fwd__qk_i8__pv_e4m3__scale_block.py) kernel contains code derived from [`SageAttention`](https://github.com/thu-ml/SageAttention).

## PyTorch Contribution Guide

Portions of [`CONTRIBUTING.md`](CONTRIBUTING.md) are adapted from the [PyTorch contribution guide](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md), distributed under the BSD 3-Clause License. The complete copyright notices and license terms are distributed in [`third_party/pytorch/LICENSE`](third_party/pytorch/LICENSE).

## Contributor Covenant

[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) is adapted from [Contributor Covenant version 1.4](https://www.contributor-covenant.org/version/1/4/code-of-conduct/), distributed under the MIT License. The complete copyright notice and license terms are distributed in [`third_party/contributor-covenant/LICENSE`](third_party/contributor-covenant/LICENSE).
