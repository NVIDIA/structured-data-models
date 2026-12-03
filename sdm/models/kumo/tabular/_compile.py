# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import operator
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypeGuard, cast

import torch
from torch import Tensor
from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
from torch._inductor import config
from torch._inductor.custom_graph_pass import (
    CustomInferenceAwareGraphPass,
    get_hash_for_files,
)
from torch.fx import Graph, Node
from torch.fx.experimental.symbolic_shapes import statically_known_true

try:
    from sdm._kernels.triton.rms_norm_cast import _rms_norm_cast_kernel
    from sdm._kernels.triton.row_residual_rms_norm import row_residual_rms_norm
except ImportError:
    _HAS_TRITON = False
else:
    _HAS_TRITON = True


def _matches(node: object, target: object) -> TypeGuard[Node]:
    return (
        isinstance(node, Node)
        and node.op == "call_function"
        and node.target == target
    )


def _has_bf16_layout(
    node: Node, shape: tuple[int, ...], device: torch.device
) -> bool:
    val = node.meta.get("val")
    return (
        isinstance(val, Tensor)
        and val.dtype == torch.bfloat16
        and val.device == device
        and val.ndim == len(shape)
        and val.is_contiguous()
        and all(
            statically_known_true(a == b)
            for a, b in zip(val.shape, shape, strict=True)
        )
    )


def _body(kernel: object) -> str | None:
    source = getattr(kernel, "src", None)
    if isinstance(source, str):
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef):
                return ast.dump(ast.Module(body=node.body, type_ignores=[]))
    return None


if _HAS_TRITON:

    @torch.library.custom_op(
        "sdm::row_residual_rms_norm",
        mutates_args=(),
        tags=(torch.Tag.needs_contiguous_strides,),
    )
    def _fused_norm(
        attn: Tensor, query: Tensor, mlp: Tensor, weight: Tensor, eps: float
    ) -> Tensor:
        return row_residual_rms_norm(attn, query, mlp, weight, eps)

    @_fused_norm.register_fake
    def _fused_norm_fake(
        attn: Tensor, query: Tensor, mlp: Tensor, weight: Tensor, eps: float
    ) -> Tensor:
        rows, tokens, channels = query.shape
        return query.new_empty((tokens - 4, rows, channels))

    _NORM_BODY = _body(_rms_norm_cast_kernel)


def _is_rms_norm(node: Node) -> bool:
    kernel = kernel_side_table.get_kernel(cast(int, node.kwargs["kernel_idx"]))
    if kernel is _rms_norm_cast_kernel:
        return True
    body = _body(kernel)
    if body is not None:
        return body == _NORM_BODY
    # AOTAutograd can reconstruct the kernel and drop its Python identity.
    trace = node.meta.get("stack_trace") or ""
    return (
        'sdm/_kernels/triton/rms_norm_cast.py", line 122, in rms_norm_cast'
        in trace
    )


def _replace(graph: Graph, norm: Node) -> None:
    aten = torch.ops.aten
    if not _matches(
        norm, torch.ops.higher_order.triton_kernel_wrapper_functional
    ) or not _is_rms_norm(norm):
        return
    args = cast(dict[str, Node], norm.kwargs["kwargs"])
    if set(args) != {"x_ptr", "weight_ptr", "out_ptr", "rows"} or norm.kwargs[
        "tensors_to_clone"
    ] != ["out_ptr"]:
        return
    constants = kernel_side_table.get_constant_args(
        cast(int, norm.kwargs["constant_args_idx"])
    )
    eps = constants.get("eps")
    if not isinstance(eps, float) or constants != {
        "cos_ptr": None,
        "sin_ptr": None,
        "seq_len": 1,
        "num_heads": 1,
        "channels": 256,
        "eps": eps,
        "block_rows": 8,
        "enable_fp_fusion": False,
    }:
        return

    # Only fuse the 256-channel column-query RMSNorm fed by a row block's two
    # residual adds. Other consumers retain the original row expression.
    clone = args["x_ptr"]
    if (
        not _matches(clone, aten.clone.default)
        or clone.kwargs.get("memory_format") != torch.contiguous_format
    ):
        return
    transpose = clone.args[0]
    if not _matches(transpose, aten.permute.default) or transpose.args[1] != [
        1,
        0,
        2,
    ]:
        return
    features = transpose.args[0]
    if not _matches(features, aten.slice.Tensor) or features.args[1:] != (
        1,
        4,
        9223372036854775807,
    ):
        return
    row = features.args[0]
    if (
        not _matches(row, aten.add.Tensor)
        or row.kwargs
        or not _matches(row.args[0], aten.add.Tensor)
    ):
        return
    first, mlp = cast(tuple[Node, Node], row.args)
    if first.kwargs:
        return
    attn, query = cast(tuple[Node, Node], first.args)

    row_val = row.meta.get("val")
    if (
        not isinstance(row_val, Tensor)
        or row_val.ndim != 3
        or not row_val.is_cuda
    ):
        return
    rows, tokens, channels = row_val.shape
    device = row_val.device
    if not statically_known_true(channels == 256) or not all(
        _has_bf16_layout(arg, (rows, tokens, 256), device)
        for arg in (attn, query, mlp)
    ):
        return
    weight = args["weight_ptr"]
    weight_val = weight.meta.get("val")
    if (
        not isinstance(weight_val, Tensor)
        or weight_val.device != device
        or weight_val.shape != (256,)
        or weight_val.dtype != torch.float32
        or not weight_val.is_contiguous()
        or len(norm.users) != 1
    ):
        return
    (out,) = norm.users
    if (
        not _matches(out, operator.getitem)
        or out.args[1] != "out_ptr"
        or not _has_bf16_layout(out, (tokens - 4, rows, 256), device)
        or torch.cuda.get_device_capability(device) != (12, 0)
    ):
        return

    with graph.inserting_before(norm):
        fused = graph.call_function(
            torch.ops.sdm.row_residual_rms_norm.default,
            args=(attn, query, mlp, weight, eps),
        )
        fused.meta.update(out.meta)
    out.replace_all_uses_with(fused)
    graph.erase_node(out)
    graph.erase_node(norm)
    if not clone.users:
        graph.erase_node(clone)
    buffer = args["out_ptr"]
    if not buffer.users and _matches(buffer, aten.empty.memory_format):
        graph.erase_node(buffer)


class _FuseColumnRMSNorm(CustomInferenceAwareGraphPass):
    def uuid(self) -> bytes:
        return get_hash_for_files(
            (__file__, row_residual_rms_norm.__code__.co_filename)
        )

    def __call__(self, graph: Graph, is_inference: bool) -> None:
        if is_inference:
            for node in tuple(graph.nodes):
                _replace(graph, node)


@contextmanager
def fuse_column_rms_norm() -> Iterator[None]:
    if not _HAS_TRITON or config.post_grad_custom_post_pass is not None:
        yield
        return
    with config.patch(post_grad_custom_post_pass=_FuseColumnRMSNorm()):
        yield
