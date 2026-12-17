# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Automatic pipeline admission and ownership of failed summary queues."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch

from sdm.cache import Cache
from sdm.distributed._summary_merge import OneTicketQueue
from sdm.distributed.layout import RowPartition
from sdm.models.kumo.tabular.parallel import _ContextParallelKumoTabular
from sdm.nn import InducedTransformerBlock
from sdm.nn.attention_backend import TorchAttentionBackend
from test.distributed._runtime import distributed_session, spawn_workers
from test.distributed.test_column_pipeline import _small_embedding_model


@pytest.fixture
def pipeline():
    return _ContextParallelKumoTabular(
        _small_embedding_model(),
        cast(RowPartition, SimpleNamespace(group=None)),
    )


def _embed(model, cache, dtype=torch.float32):
    return model._embed_rows(
        torch.zeros(1, 1, 4, dtype=dtype),
        torch.zeros(1, 1),
        torch.zeros(1, 4, dtype=torch.bool),
        1,
        cache,
    )


def test_recording_uses_pipeline(pipeline, monkeypatch):
    monkeypatch.setattr(
        pipeline, "_embed_rows_fused_column_pipeline", lambda *a: "pipeline"
    )
    with torch.inference_mode():
        assert _embed(pipeline, Cache()) == "pipeline"


@pytest.mark.parametrize("route", ["half", "autocast", "backend"])
def test_unsupported_recording_falls_back_before_mutation(
    pipeline, monkeypatch, route
):
    def general(*a):
        raise RuntimeError("general path")

    monkeypatch.setattr(pipeline, "_embed_cells", general)
    if route == "backend":
        monkeypatch.setattr(
            pipeline, "_supports_column_pipeline", lambda x: False
        )
    cache = Cache()
    with (
        torch.inference_mode(),
        torch.autocast(
            "cpu", dtype=torch.bfloat16, enabled=route == "autocast"
        ),
        pytest.raises(RuntimeError, match="general path"),
    ):
        _embed(
            pipeline,
            cache,
            torch.float16 if route == "half" else torch.float32,
        )
    assert len(cache) == 0


def test_frozen_cache_uses_native_replay(pipeline, monkeypatch):
    monkeypatch.setattr(
        pipeline.model.row_embedding,
        "forward",
        lambda *a, **k: "native replay",
    )
    with torch.inference_mode():
        assert _embed(pipeline, Cache().freeze()) == "native replay"


@pytest.mark.parametrize("route", ["half", "replay"])
def test_failed_queue_cannot_be_bypassed(pipeline, route):
    queue = OneTicketQueue()
    ticket = object()
    queue.ticket = ticket
    queue.poisoned = True
    pipeline._fused_async_queue = queue
    cache = Cache()
    if route == "replay":
        cache.freeze()
    with (
        torch.inference_mode(),
        pytest.raises(RuntimeError, match="Previous async summary"),
    ):
        _embed(
            pipeline,
            cache,
            torch.float16 if route == "half" else torch.float32,
        )
    assert pipeline._fused_async_queue is queue
    assert queue.ticket is ticket


class NoSummaryBackend(TorchAttentionBackend):
    def supports(self, *args, return_lse, **kwargs):
        return not return_lse and super().supports(
            *args, return_lse=False, **kwargs
        )


def test_declining_summary_backend_is_ineligible(pipeline):
    pipeline.model.row_embedding.col_blocks[
        0
    ].inducing_block.attn.sdpa.backend = NoSummaryBackend()
    with torch.inference_mode():
        assert not pipeline._supports_column_pipeline(torch.zeros(1, 2, 5))


def test_cuda_requires_nccl(pipeline, monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    with patch("torch.distributed.get_backend", return_value="gloo"):
        assert not pipeline._supports_column_pipeline(torch.zeros(1, 2, 5))


def test_cuda_requires_native_efficient_summary_support(pipeline, monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    with (
        patch("torch.distributed.get_backend", return_value="nccl"),
        patch(
            "sdm.nn.attention_backend._supports_efficient", return_value=False
        ),
        torch.inference_mode(),
    ):
        assert not pipeline._supports_column_pipeline(torch.zeros(1, 2, 5))


def _admission_worker(rank, world, path):

    with distributed_session(rank, world, path):
        model = _ContextParallelKumoTabular(
            _small_embedding_model(), RowPartition()
        )
        if rank == 0:
            column = model.model.row_embedding.col_blocks[0]
            assert isinstance(column, InducedTransformerBlock)
            backend = patch.object(
                column.inducing_block.attn.sdpa, "backend", NoSummaryBackend()
            )
        else:
            backend = nullcontext()
        with backend, torch.inference_mode():
            assert not model._supports_column_pipeline(
                torch.zeros(1, rank + 1, 5)
            )


def test_backend_admission_agrees_across_uneven_owners():

    spawn_workers(_admission_worker, 2)


def test_non_fp32_model_parameters_are_ineligible(pipeline):
    pipeline.model.double()
    with torch.inference_mode():
        assert not pipeline._supports_column_pipeline(torch.zeros(1, 2, 5))
