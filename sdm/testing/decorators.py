# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from collections.abc import Callable
from functools import partial
from typing import Any

import torch


def get_devices(  # noqa: D103
    cuda: bool = False,
    mps: bool = False,
) -> list[Any]:
    import pytest

    devices = [pytest.param(torch.device("cpu"), id="cpu")]

    if cuda:
        device = pytest.param(
            torch.device("cuda:0"),
            id="cuda:0",
            marks=[
                pytest.mark.cuda,
                pytest.mark.skipif(
                    not torch.cuda.is_available(),
                    reason="CUDA not available",
                ),
            ],
        )
        devices.append(device)

    if mps:
        device = pytest.param(
            torch.device("mps:0"),
            id="mps:0",
            marks=[
                pytest.mark.mps,
                pytest.mark.skipif(
                    not torch.backends.mps.is_available(),
                    reason="MPS not available",
                ),
            ],
        )
        devices.append(device)

    return devices


def onlyCUDA(func: Callable) -> Callable:
    """Skip the test if CUDA is not available."""
    import pytest

    func = pytest.mark.cuda(func)
    return pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA not available",
    )(func)


def onlyMPS(func: Callable) -> Callable:
    """Skip the test if MPS is not available."""
    import pytest

    func = pytest.mark.mps(func)
    return pytest.mark.skipif(
        not torch.backends.mps.is_available(),
        reason="MPS not available",
    )(func)


def withCUDA(func: Callable) -> Callable:
    """Parametrize the test over ``cpu`` and ``cuda:0``."""
    import pytest

    return pytest.mark.parametrize("device", get_devices(cuda=True))(func)


def withMPS(func: Callable) -> Callable:
    """Parametrize the test over ``cpu`` and ``mps:0``."""
    import pytest

    return pytest.mark.parametrize("device", get_devices(mps=True))(func)


def withDevice(
    func: Callable | None = None,
    *,
    cuda: bool = True,
    mps: bool = True,
) -> Callable:
    """Parametrize the test over the specified devices."""
    if func is None:
        return partial(withDevice, cuda=cuda, mps=mps)

    import pytest

    return pytest.mark.parametrize("device", get_devices(cuda, mps))(func)


def onlyFullTest(func: Callable) -> Callable:
    r"""Skip the test if it is not a full test run."""
    import pytest

    return pytest.mark.skipif(
        os.getenv("FULL_TEST", "0") != "1",
        reason="Fast test run",
    )(func)
