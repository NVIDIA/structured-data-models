# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import cache

import pytest
import torch
from torch import Tensor

from sdm._kernels import cudnn_attention
from sdm.nn import SDPA
from sdm.nn.attention_backend import AttentionBackend, CuDNNAttentionBackend
from sdm.testing import onlyCUDA


def test_cudnn_backend_registry() -> None:
    assert isinstance(
        AttentionBackend.from_registry("cudnn"), CuDNNAttentionBackend
    )
    assert type(SDPA(num_query_heads=2).backend) is not CuDNNAttentionBackend


def test_cudnn_backend_torch_fallback() -> None:
    query = torch.randn(2, 4, 2, 8, requires_grad=True)
    key = torch.randn(2, 7, 2, 8)
    value = torch.randn(2, 7, 2, 5)
    lengths = torch.tensor([0, 6], dtype=torch.int32)
    reference = SDPA(num_query_heads=2, scale=0.5)
    candidate = SDPA(num_query_heads=2, scale=0.5, attention_backend="cudnn")
    expected = reference(query, key, value, seqused_key_value=lengths)
    actual = candidate(query, key, value, seqused_key_value=lengths)
    assert torch.equal(actual, expected)
    (expected_grad,) = torch.autograd.grad(expected.sum(), query)
    (actual_grad,) = torch.autograd.grad(actual.sum(), query)
    assert torch.equal(actual_grad, expected_grad)


def test_cudnn_backend_logsumexp_uses_torch() -> None:
    query = torch.randn(2, 4, 2, 8)
    key = torch.randn(2, 7, 2, 8)
    value = torch.randn(2, 7, 2, 5)
    reference = SDPA(num_query_heads=2)
    candidate = SDPA(num_query_heads=2, attention_backend="cudnn")
    expected = reference(query, key, value, return_lse=True)
    actual = candidate(query, key, value, return_lse=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@onlyCUDA
@pytest.mark.parametrize("fallback", ["missing-frontend", "custom-scale"])
def test_cudnn_backend_cuda_fallback(
    fallback: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    query, key, value, lengths = _inputs(torch.bfloat16)
    if fallback == "missing-frontend":
        monkeypatch.setattr(cudnn_attention, "_frontend", cache(lambda: None))
    scale = 0.5 if fallback == "custom-scale" else None
    reference = SDPA(num_query_heads=8, scale=scale)
    candidate = SDPA(num_query_heads=8, scale=scale, attention_backend="cudnn")
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        expected = reference(query, key, value, seqused_key_value=lengths)
        actual = candidate(query, key, value, seqused_key_value=lengths)
    assert torch.equal(actual, expected)


def _inputs(dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    query = torch.randn(3, 4, 8, 64, device="cuda", dtype=dtype)
    key = torch.randn(3, 33, 8, 64, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    lengths = torch.tensor([0, 17, 1000], device="cuda", dtype=torch.int32)
    return query, key, value, lengths


def _reference(
    query: Tensor, key: Tensor, value: Tensor, lengths: Tensor
) -> Tensor:
    mask = torch.arange(key.size(1), device=key.device)
    mask = mask < lengths[:, None, None, None]
    return torch.nn.functional.scaled_dot_product_attention(
        query.double().transpose(1, 2),
        key.double().transpose(1, 2),
        value.double().transpose(1, 2),
        attn_mask=mask,
    ).transpose(1, 2)


@pytest.fixture
def cudnn_frontend(monkeypatch: pytest.MonkeyPatch) -> None:
    if cudnn_attention._frontend() is None:
        pytest.skip("requires nvidia-cudnn-frontend")
    if torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("native cuDNN test uses an SM90 or newer GPU")
    monkeypatch.setattr(cudnn_attention, "_graphs", {})


@onlyCUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cudnn_backend_native_compile(
    dtype: torch.dtype, cudnn_frontend: None, compilation: None
) -> None:
    query, key, value, lengths = _inputs(dtype)
    candidate = SDPA(num_query_heads=8, attention_backend="cudnn")
    expected = _reference(query, key, value, lengths)
    with torch.inference_mode():
        eager = candidate(query, key, value, seqused_key_value=lengths)
        assert len(cudnn_attention._graphs) == 1
        assert next(iter(cudnn_attention._graphs.values())) is not None
        compiled = torch.compile(candidate, fullgraph=True)
        actual = compiled(query, key, value, seqused_key_value=lengths)
    assert actual.dtype == dtype
    assert torch.equal(actual, eager)
    torch.testing.assert_close(actual.double(), expected, rtol=1e-2, atol=1e-2)


@onlyCUDA
@pytest.mark.parametrize("warm", [False, True])
def test_cudnn_backend_graph_replay(
    warm: bool,
    cudnn_frontend: None,
) -> None:
    query, key, value, lengths = _inputs(torch.bfloat16)
    candidate = SDPA(num_query_heads=8, attention_backend="cudnn")
    reference = SDPA(num_query_heads=8)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.inference_mode():
        if warm:
            candidate(query, key, value, seqused_key_value=lengths)
            assert next(iter(cudnn_attention._graphs.values())) is not None
        else:
            # Warm the Torch fallback without probing cuDNN for this shape.
            reference(query, key, value, seqused_key_value=lengths)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(graph, stream=stream):
            actual = candidate(query, key, value, seqused_key_value=lengths)
        lengths.copy_(lengths.new_tensor([27, -1, 1]))
        graph.replay()
        torch.cuda.synchronize()
        if warm:
            expected = _reference(query, key, value, lengths)
            torch.testing.assert_close(
                actual.double(), expected, rtol=1e-2, atol=1e-2
            )
        else:
            assert cudnn_attention._graphs == {}
            expected = reference(query, key, value, seqused_key_value=lengths)
            assert torch.equal(actual, expected)
