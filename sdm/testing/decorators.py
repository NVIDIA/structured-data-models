# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from collections.abc import Callable
from functools import partial

import torch


def onlyCUDA(func: Callable) -> Callable:
    """Skip the test if CUDA is not available."""
    import pytest

    func = pytest.mark.cuda(func)
    return pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA not available",
    )(func)


def withCUDA(func: Callable) -> Callable:
    """Parametrize the test over ``cpu`` and ``cuda:0``."""
    return withDevices(func, cuda=True)


def withDevices(
    func: Callable | None = None,
    *,
    cuda: bool = False,
    mps: bool = False,
) -> Callable:
    """Parametrize the test over the specified devices."""
    import pytest

    if func is None:
        return partial(withDevices, cuda=cuda, mps=mps)

    devices = [pytest.param(torch.device("cpu"), id="cpu")]
    if cuda:
        devices.append(
            pytest.param(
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
        )
    if mps:
        devices.append(
            pytest.param(
                torch.device("mps"),
                id="mps",
                marks=[
                    pytest.mark.cuda,
                    pytest.mark.skipif(
                        not torch.backends.mps.is_available(),
                        reason="MPS not available",
                    ),
                ],
            )
        )

    return pytest.mark.parametrize("device", devices)(func)


def onlyMPS(func: Callable) -> Callable:
    """Skip the test if MPS is not available."""
    import pytest

    func = pytest.mark.cuda(func)
    return pytest.mark.skipif(
        not torch.backends.mps.is_available(),
        reason="MPS not available",
    )(func)


def onlyFullTest(func: Callable) -> Callable:
    r"""Skip the test if it is not a full test run."""
    import pytest

    return pytest.mark.skipif(
        os.getenv("FULL_TEST", "0") != "1",
        reason="Fast test run",
    )(func)
