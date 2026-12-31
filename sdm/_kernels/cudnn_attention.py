# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import atexit
import math
import threading
from functools import cache
from importlib import import_module
from typing import Any

import torch
from torch import Tensor

from sdm._kernels.sdpa import sdpa
from sdm._warnings import warn_once


@cache
def _frontend() -> Any:
    try:
        return import_module("cudnn")
    except (ImportError, OSError, RuntimeError):
        return None


def supports_cudnn_padding(
    query: Tensor, key: Tensor, value: Tensor, lengths: Tensor
) -> bool:
    return (
        query.is_cuda
        and query.ndim == key.ndim == value.ndim == 4
        and query.dtype == key.dtype == value.dtype
        and query.dtype in (torch.float16, torch.bfloat16)
        and query.device == key.device == value.device == lengths.device
        and lengths.dtype == torch.int32
        and lengths.shape == (query.size(0),)
        and key.shape == value.shape
        and key.size(0) == query.size(0)
        and key.shape[-2:] == query.shape[-2:]
        and 0 < query.size(0) <= 65_535
        and query.size(1) > 0
        and key.size(1) > 0
        and 0 < query.size(-1) <= 128
        and query.size(-1) % 8 == 0
    )


_lock = threading.Lock()
_graphs: dict[
    tuple[int, int, int, int, int, torch.dtype, torch.device], "_Graph | None"
] = {}
_handles: dict[torch.device, Any] = {}

# Release the frontend's native graph bindings before Python tears them down.
atexit.register(_graphs.clear)


class _Graph:
    def __init__(
        self,
        frontend: Any,
        batch: int,
        heads: int,
        queries: int,
        keys: int,
        channels: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        fe_dtype = (
            frontend.data_type.BFLOAT16
            if dtype == torch.bfloat16
            else frontend.data_type.HALF
        )
        if device not in _handles:
            _handles[device] = frontend.create_handle()
        self.handle = _handles[device]
        graph = frontend.pygraph(
            io_data_type=fe_dtype,
            intermediate_data_type=frontend.data_type.FLOAT,
            compute_data_type=frontend.data_type.FLOAT,
            handle=self.handle,
        )

        def tensor(name: str, rows: int) -> Any:
            # Logical BHSD dimensions over physical BSHD storage.
            return graph.tensor(
                name=name,
                dim=(batch, heads, rows, channels),
                stride=(
                    rows * heads * channels,
                    channels,
                    heads * channels,
                    1,
                ),
                data_type=fe_dtype,
            )

        def length(name: str) -> Any:
            return graph.tensor(
                name=name,
                dim=(batch, 1, 1, 1),
                stride=(1, 1, 1, 1),
                data_type=frontend.data_type.INT32,
            )

        self.q = tensor("q", queries)
        self.k = tensor("k", keys)
        self.v = tensor("v", keys)
        self.seq_q = length("seq_q")
        self.seq_kv = length("seq_kv")
        out, _ = graph.sdpa(
            name="sdpa",
            q=self.q,
            k=self.k,
            v=self.v,
            is_inference=True,
            attn_scale=1.0 / math.sqrt(channels),
            use_padding_mask=True,
            seq_len_q=self.seq_q,
            seq_len_kv=self.seq_kv,
        )
        out.set_output(True).set_dim(
            (batch, heads, queries, channels)
        ).set_stride(
            (queries * heads * channels, channels, heads * channels, 1)
        ).set_data_type(fe_dtype)
        self.out = out
        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([frontend.heur_mode.A])
        graph.check_support()
        graph.build_plans()
        self.graph = graph
        self.workspace_size = max(graph.get_workspace_size(), 1)


def _get_graph(frontend: Any, query: Tensor, key: Tensor) -> _Graph | None:
    batch, queries, heads, channels = query.shape
    signature = (
        batch,
        heads,
        queries,
        key.size(1),
        channels,
        query.dtype,
        query.device,
    )
    if signature not in _graphs:
        # A cold shape cannot build its plan during CUDA graph capture.
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            _graphs[signature] = _Graph(frontend, *signature)
        except Exception as exc:  # noqa: BLE001
            _graphs[signature] = None
            warn_once(
                key=f"cudnn-attention-{signature}",
                message=(
                    f"Using masked attention for unsupported cuDNN shape "
                    f"{signature}: {exc}"
                ),
                stacklevel=2,
            )
    return _graphs[signature]


@torch.library.custom_op("sdm::cudnn_varlen_sdpa", mutates_args=())
def cudnn_varlen_sdpa(
    query: Tensor, key: Tensor, value: Tensor, lengths: Tensor
) -> Tensor:
    """Run native padding attention or its shape-equivalent Torch fallback."""
    if not supports_cudnn_padding(query, key, value, lengths):
        raise ValueError("Incompatible tensors for cuDNN padding attention")
    # The lock covers plan lookup and binding the handle to the current
    # stream. Device buffers are per call and obey the current stream.
    with _lock, torch.cuda.device(query.device):
        frontend = (
            None
            if not _frontend.cache_info().currsize
            and torch.cuda.is_current_stream_capturing()
            else _frontend()
        )
        if frontend is not None:
            graph = _get_graph(frontend, query, key)
            if graph is not None:
                batch, queries = query.shape[:2]
                out = torch.empty_like(
                    query, memory_format=torch.contiguous_format
                )
                workspace = query.new_empty(
                    (graph.workspace_size,), dtype=torch.uint8
                )
                seq_q = lengths.new_full((batch, 1, 1, 1), queries)
                seq_kv = lengths.clamp(min=0, max=key.size(1)).view(
                    batch, 1, 1, 1
                )
                stream = torch.cuda.current_stream(query.device)
                frontend.set_stream(
                    handle=graph.handle, stream=stream.cuda_stream
                )
                graph.graph.execute(
                    {
                        graph.q: query.contiguous(),
                        graph.k: key.contiguous(),
                        graph.v: value.contiguous(),
                        graph.seq_q: seq_q,
                        graph.seq_kv: seq_kv,
                        graph.out: out,
                    },
                    workspace=workspace,
                    handle=graph.handle,
                )
                return out

    # Torch and the cuDNN graph return the same dtype and logical shape.
    index = torch.arange(key.size(1), device=key.device)
    mask = (index < lengths[:, None])[:, None, None, :]
    with torch.autocast(query.device.type, enabled=False):
        return sdpa(
            query=query.transpose(-3, -2),
            key=key.transpose(-3, -2),
            value=value.transpose(-3, -2),
            attn_mask=mask.expand(-1, -1, query.size(1), -1),
            dropout_p=0.0,
            enable_gqa=False,
            is_causal=False,
            scale=None,
        ).contiguous()


@cudnn_varlen_sdpa.register_fake
def _(query: Tensor, key: Tensor, value: Tensor, lengths: Tensor) -> Tensor:
    return query.new_empty(query.shape)
