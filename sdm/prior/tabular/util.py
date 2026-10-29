# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import Tensor

from sdm.prior import LogUniform


def random_weight(
    size: torch.Size | tuple[int, ...],
    dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Samples independent random weight vectors of shape ``size``.

        w_i = i^(-q) * exp(sigma * N(0, 1)),   1 <= i <= channels

    with ``q ~ LogUniform(0.1 / log(channels + 1), 6)`` and
    ``sigma ~ LogUniform(1e-4, 10)`` drawn independently per vector. The
    last dim of ``size`` is the channels dim; vectors are scaled to L2 norm
    ``sqrt(channels)`` and independently shuffled along it.

    Args:
        size: Output shape; the last dimension contains each weight vector.
        dtype: Output dtype. Defaults to the default floating-point dtype.
        generator: Pseudorandom generator.
    """
    dtype = dtype or torch.get_default_dtype()
    q = (
        LogUniform(
            low=0.1 / math.log(size[-1] + 1),
            high=6.0,
        )
        .sample_batch(
            size=math.prod(size[:-1]),
            generator=generator,
        )
        .to(dtype)
        .view(*size[:-1], 1)
    )
    sigma = (
        LogUniform(
            low=1e-4,
            high=10.0,
        )
        .sample_batch(
            size=math.prod(size[:-1]),
            generator=generator,
        )
        .to(dtype)
        .view(*size[:-1], 1)
    )

    m = torch.arange(1, size[-1] + 1, dtype=dtype, device="cpu")
    noise = torch.randn(size, dtype=dtype, device="cpu", generator=generator)
    w = m.pow(-q) * (sigma * noise).exp()
    w = w / w.norm(dim=-1, keepdim=True).clamp(min=torch.finfo(dtype).eps)

    perm = torch.argsort(
        input=torch.rand(size, device="cpu", generator=generator),
        dim=-1,
    )
    return math.sqrt(size[-1]) * w.gather(-1, perm)
