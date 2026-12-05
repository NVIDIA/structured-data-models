# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""How the tabular benchmarks compile predictions."""

from torch._inductor.codegen.simd import SIMDScheduling


def use_64bit_indices() -> None:
    """Makes compiled code index tensors with 64 bits.

    PyTorch otherwise compiles again for tensors of 2**31 elements or more.
    """
    SIMDScheduling.can_use_32bit_indexing = staticmethod(  # ty: ignore[invalid-assignment]
        lambda *args, **kwargs: False
    )
