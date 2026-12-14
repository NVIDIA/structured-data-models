# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from contextlib import closing
from functools import partial

import pytest
import torch
from torch import Tensor

import sdm.processing as sp
from sdm import CategoricalTensor, Stype, TableTensor
from sdm.cache import Cache
from sdm.models import ICLModel, KumoRelational, KumoTabular, TabFM, TabICLv2
from sdm.models._offload import _HostWorkspace
from sdm.models.kumo.tabular.row_embedding import (
    RowEmbedding as KumoTabularRowEmbedding,
)
from sdm.models.tabfm.row_embedding import RowEmbedding as TabFMRowEmbedding
from sdm.models.tabiclv2.row_embedding import (
    RowEmbedding as TabICLv2RowEmbedding,
)
from sdm.testing import onlyCUDA, withCUDA


def _randomize(module: torch.nn.Module) -> torch.nn.Module:
    # Zero-initialized residual branches would hide the encoder layers.
    for parameter in module.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    return module


def _kumo_tabular(device: torch.device) -> Callable[..., Tensor]:
    module = _randomize(
        KumoTabularRowEmbedding(
            num_classes=3,
            channels=16,
            num_layers=2,
            num_heads=2,
            group_size=3,
            num_frequencies=8,
            num_inducing_points=4,
            num_readout_tokens=2,
            device=device,
        )
    )
    return lambda x, y, **kwargs: module(
        x,
        y,
        torch.zeros(x.size(-1), dtype=torch.bool, device=device),
        **kwargs,
    )


def _tabfm(device: torch.device) -> Callable[..., Tensor]:
    module = _randomize(
        TabFMRowEmbedding(
            num_classes=3,
            channels=16,
            num_layers=2,
            num_repeats=2,
            num_col_heads=2,
            num_row_heads=2,
            group_size=3,
            num_frequencies=8,
            num_inducing_points=4,
            num_readout_tokens=2,
            device=device,
        )
    )
    return lambda x, y, **kwargs: module(
        x,
        y,
        torch.zeros(x.size(-1), dtype=torch.bool, device=device),
        **kwargs,
    )


def _tabiclv2(device: torch.device) -> Callable[..., Tensor]:
    module = _randomize(
        TabICLv2RowEmbedding(
            num_classes=3,
            channels=16,
            num_layers=2,
            num_heads=2,
            group_size=3,
            num_inducing_points=4,
            num_readout_tokens=2,
            norm_bias=True,
            device=device,
        )
    )
    return lambda x, y, **kwargs: module(x, y, num_classes=3, **kwargs)


@onlyCUDA
@pytest.mark.parametrize("build", [_kumo_tabular, _tabfm, _tabiclv2])
@pytest.mark.parametrize("chunk_memory_fraction", ["0.05", "1e-9"])
@pytest.mark.parametrize("dtype", [None, torch.float16, torch.bfloat16])
def test_row_embedding_offload(
    build: Callable[[torch.device], Callable[..., Tensor]],
    chunk_memory_fraction: str,
    dtype: torch.dtype | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_CHUNK_MEMORY_FRACTION", chunk_memory_fraction)
    device = torch.device("cuda")
    embedding = build(device)
    x = torch.randn(1, 40, 5, device=device)
    y = torch.randint(0, 3, (1, 30), device=device)

    outs = []
    with (
        closing(_HostWorkspace(device)) as host,
        torch.no_grad(),
        torch.autocast(device.type, dtype=dtype, enabled=dtype is not None),
    ):
        for workspace in (None, host):
            cache = Cache()
            fit = embedding(x[:, :30], y, cache=cache, workspace=workspace)
            predict = embedding(x[:, 30:], y[:, :0], cache=cache.freeze())
            forward = embedding(x, y, workspace=workspace)
            outs.append((fit, predict, forward))

    # Chunked inducing-point summaries round differently in half precision.
    tol = None if dtype is None else 5e-2
    torch.testing.assert_close(outs[1], outs[0], atol=tol, rtol=tol)


@onlyCUDA
@pytest.mark.parametrize("build", [_kumo_tabular, _tabfm, _tabiclv2])
@pytest.mark.usefixtures("compilation")
def test_row_embedding_offload_compile(
    build: Callable[[torch.device], Callable[..., Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_CHUNK_MEMORY_FRACTION", "1e-9")
    device = torch.device("cuda")
    embedding = build(device)
    x = torch.randn(1, 40, 5, device=device)
    y = torch.randint(0, 3, (1, 30), device=device)

    def fit_predict(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        cache = Cache()
        fit = embedding(x[:, :30], y, cache=cache, workspace=workspace)
        return fit, embedding(x[:, 30:], y[:, :0], cache=cache.freeze())

    with torch.no_grad(), closing(_HostWorkspace(device)) as workspace:
        expected = fit_predict(x, y)
        out = torch.compile(fit_predict, backend="eager")(x, y)

    torch.testing.assert_close(out, expected)


@withCUDA
def test_row_embedding_offload_subsamples_keys(device: torch.device) -> None:
    embedding = _tabiclv2(device)
    x = torch.randn(1, 40, 5, device=device)
    y = torch.randint(0, 3, (1, 30), device=device)

    with torch.no_grad(), closing(_HostWorkspace(device)) as host:
        outs = [
            embedding(
                x,
                y,
                max_keys=10,
                generator=torch.Generator(device).manual_seed(0),
                workspace=workspace,
            )
            for workspace in (None, host)
        ]

    torch.testing.assert_close(outs[1], outs[0])


@pytest.mark.parametrize("build", [_kumo_tabular, _tabfm, _tabiclv2])
def test_row_embedding_grad(
    build: Callable[[torch.device], Callable[..., Tensor]],
) -> None:
    embedding = build(torch.device("cpu"))
    x = torch.randn(1, 40, 5)
    y = torch.randint(0, 3, (1, 30))

    with torch.no_grad():
        expected = embedding(x, y)
    torch.testing.assert_close(embedding(x, y), expected)

    with (
        closing(_HostWorkspace(x.device)) as workspace,
        pytest.raises(RuntimeError, match="disabled gradients"),
    ):
        embedding(x, y, workspace=workspace)


def test_offload_requires_cuda_inputs() -> None:
    model = KumoTabular(task="classification", size="small", pretrained=False)
    x = TableTensor.from_tensor(torch.randn(8, 5))
    y = TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.randint(0, 3, (6, 1)),
            categories=(torch.arange(3),),
        ),
    )

    with pytest.raises(ValueError, match="CUDA"):
        model.fit(x[:6], y, offload="cpu")
    with pytest.raises(ValueError, match="CUDA"):
        model(x[:6], y, x[6:], offload="cpu")


def test_offload_requires_model_support() -> None:
    model = KumoRelational(pretrained=False)
    x = TableTensor.from_tensor(torch.randn(6, 5))
    y = TableTensor.from_tensor(torch.randn(6, 1))

    with pytest.raises(ValueError, match="does not support 'offload'"):
        model.fit(x, y, offload="cpu")


@onlyCUDA
@pytest.mark.parametrize(
    "model_cls",
    [partial(KumoTabular, size="small"), TabFM, TabICLv2],
)
@pytest.mark.parametrize("estimator_batch_size", [1, None])
def test_fit_predict_offload(
    model_cls: Callable[..., ICLModel], estimator_batch_size: int | None
) -> None:
    device = torch.device("cuda")
    model = model_cls(task="classification", pretrained=False, device=device)
    _randomize(model)
    x = TableTensor.from_tensor(torch.randn(48, 5, device=device))
    y = TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.randint(0, 3, (32, 1), device=device),
            categories=(torch.arange(3, device=device),),
        ),
    )
    recipe = sp.Recipe(
        features=[sp.ToNumerical()],
        output=[sp.AverageEstimators()],
    )

    outs = []
    for offload in (None, "cpu"):
        model.fit(
            x=x[:32],
            y=y,
            recipe=recipe,
            num_estimators=2,
            estimator_batch_size=estimator_batch_size,
            offload=offload,
        )
        outs.append(model.predict(x[32:]))

    torch.testing.assert_close(outs[1].numerical, outs[0].numerical)
