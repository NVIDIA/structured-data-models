# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor


@contextmanager
def _captured_inputs(layer: torch.nn.Module) -> Iterator[list[Tensor]]:
    inputs = []
    hook = layer.register_forward_pre_hook(
        lambda _, args: inputs.append(args[0])
    )
    try:
        yield inputs
    finally:
        # Exceptions are not swallowed, but the hook is removed regardless.
        hook.remove()
