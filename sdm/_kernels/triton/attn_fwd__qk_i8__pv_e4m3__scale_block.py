# Portions derived from SageAttention:
# Copyright (c) 2024 by SageAttention team.
# Licensed under the Apache License, Version 2.0;
# see third_party/sageattention/LICENSE.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra import libdevice


@triton.jit
def _quantize_i8_block_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    n_heads,
    n_rows,
    batch_stride,
    head_stride,
    row_stride,
    head_dim: tl.constexpr,
    block: tl.constexpr,
) -> None:
    """Quantize a block of rows of one head to INT8 with one scale per row."""
    batch_head, row_block = tl.program_id(0), tl.program_id(1)
    offset = batch_head.to(tl.int64) * n_rows * head_dim
    rows = row_block * block + tl.arange(0, block)
    dims = tl.arange(0, head_dim)
    mask = rows[:, None] < n_rows
    x = tl.load(
        x_ptr
        + (batch_head // n_heads).to(tl.int64) * batch_stride
        + (batch_head % n_heads).to(tl.int64) * head_stride
        + rows[:, None].to(tl.int64) * row_stride
        + dims[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 1) / 127.0, 1e-12)  # ty: ignore[invalid-argument-type]
    tl.store(
        out_ptr + offset + rows[:, None] * head_dim + dims[None, :],
        libdevice.rint(x / scale[:, None]).to(tl.int8),
        mask=mask,
    )
    tl.store(scale_ptr + batch_head * n_rows + rows, scale, mask=rows < n_rows)


def _quantize_i8_block(x: Tensor, block: int) -> tuple[Tensor, Tensor]:
    b, h, s, d = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    out = x.new_empty(x.shape, dtype=torch.int8)
    scale = x.new_empty(b, h, s, dtype=torch.float32)
    with torch.cuda.device(x.device):
        cast(Any, _quantize_i8_block_kernel)[(b * h, triton.cdiv(s, block))](  # ty: ignore[invalid-argument-type]
            x,
            out,
            scale,
            n_heads=h,
            n_rows=s,
            batch_stride=x.stride(0),
            head_stride=x.stride(1),
            row_stride=x.stride(2),
            head_dim=d,
            block=block,
            enable_fp_fusion=True,
        )

    return out, scale


@triton.jit
def _attend_tile(
    q,
    q_scale,
    row_max,
    weight_sum,
    acc,
    k_ptr,
    v_ptr,
    k_scale_ptr,
    start,
    n_context,
    context_stride,
    head_dim: tl.constexpr,
    block_q: tl.constexpr,
    block_kv: tl.constexpr,
    masked: tl.constexpr,
):
    """Return the online softmax state after one tile of keys."""
    cols = tl.arange(0, block_kv)
    dims = tl.arange(0, head_dim)
    indices = start * block_kv + cols
    # With a, c < 2 and b < 4, score column 16g + 8a + 2b + c holds key
    # 16g + 4b + 2a + c of 16-key group g, so the FP8 weights in the QK^T
    # accumulator registers feed PV without shuffles.
    group = indices - cols % 16
    keys = group + cols // 2 % 4 * 4 + cols // 8 % 2 * 2 + cols % 2
    k_ptrs = k_ptr + keys[None, :] * head_dim + dims[:, None]
    if masked:
        k = tl.load(k_ptrs, mask=keys[None, :] < n_context, other=0)
    else:
        k = tl.load(k_ptrs)
    score = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32)
    if masked:
        score = tl.where(keys[None, :] < n_context, score, -float("inf"))
    score_scale = q_scale * tl.load(k_scale_ptr + start)
    new_max = tl.maximum(row_max, tl.max(score, 1) * score_scale)  # ty: ignore[invalid-argument-type]
    weights = tl.exp2(score * score_scale[:, None] - (new_max[:, None] - 8.0))
    correction = tl.exp2(row_max - new_max)
    weight_sum = weight_sum * correction + tl.sum(weights, 1)  # ty: ignore[invalid-argument-type]
    v_ptrs = v_ptr + indices[:, None] + dims[None, :] * context_stride
    if masked:
        v = tl.load(v_ptrs, mask=indices[:, None] < n_context, other=0.0)
    else:
        v = tl.load(v_ptrs)
    # Put the weights in key order: [Q, g, a, b, c] -> [Q, g, b, a, c].
    p = weights.to(tl.float8e4nv).reshape(block_q, block_kv // 16, 2, 4, 2)
    p = p.permute(0, 1, 3, 2, 4).reshape(block_q, block_kv)
    # FP16 sums of 64 weights up to 2^8 and values up to 2.25 stay finite:
    tile = tl.dot(p, v, out_dtype=tl.float16)
    return new_max, weight_sum, acc * correction[:, None] + tile.to(tl.float32)


@triton.jit
def _attn_fwd__qk_i8__pv_e4m3__scale_block_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    q_scale_ptr,
    k_scale_ptr,
    v_scale_ptr,
    out_ptr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    n_queries,
    n_context,
    v_batch_stride,
    v_head_stride,
    context_stride,
    head_dim: tl.constexpr,
    attn_scale: tl.constexpr,
    block_q: tl.constexpr,
    block_kv: tl.constexpr,
) -> None:
    """Write attention outputs for one query tile and head per program."""
    query_block, batch_query_head = tl.program_id(0), tl.program_id(1)
    batch = batch_query_head // n_q_heads
    query_head = batch_query_head % n_q_heads
    kv_head = query_head // (n_q_heads // n_kv_heads)
    batch_kv_head = batch * n_kv_heads + kv_head
    q_offset = batch_query_head.to(tl.int64) * n_queries * head_dim
    kv_offset = batch_kv_head.to(tl.int64) * n_context * head_dim
    rows = query_block * block_q + tl.arange(0, block_q)
    dims = tl.arange(0, head_dim)
    q = tl.load(
        q_ptr + q_offset + rows[:, None] * head_dim + dims[None, :],
        mask=rows[:, None] < n_queries,
        other=0,
    )
    q_scale = (
        tl.load(
            q_scale_ptr + batch_query_head * n_queries + rows,
            mask=rows < n_queries,
            other=1.0,
        )
        * attn_scale
        * 1.4426950408889634
    )
    k_ptr += kv_offset
    k_scale_ptr += batch_kv_head * tl.cdiv(n_context, block_kv)  # ty: ignore[invalid-argument-type]
    v_ptr += (
        batch.to(tl.int64) * v_batch_stride
        + kv_head.to(tl.int64) * v_head_stride
    )
    value_scale = tl.load(v_scale_ptr + batch_kv_head * head_dim + dims)
    row_max = tl.full((block_q,), -float("inf"), tl.float32)
    weight_sum = tl.full((block_q,), 0, tl.float32)
    acc = tl.full((block_q, head_dim), 0, tl.float32)
    for start in range(n_context // block_kv):
        row_max, weight_sum, acc = _attend_tile(  # ty: ignore[invalid-argument-type]
            q,
            q_scale,
            row_max,
            weight_sum,
            acc,
            k_ptr,
            v_ptr,
            k_scale_ptr,
            start,
            n_context,
            context_stride,
            head_dim,
            block_q,
            block_kv,
            masked=tl.constexpr(False),
        )
    # Only the last tile of an uneven context has keys to mask.
    if n_context % block_kv:
        row_max, weight_sum, acc = _attend_tile(  # ty: ignore[invalid-argument-type]
            q,
            q_scale,
            row_max,
            weight_sum,
            acc,
            k_ptr,
            v_ptr,
            k_scale_ptr,
            n_context // block_kv,
            n_context,
            context_stride,
            head_dim,
            block_q,
            block_kv,
            masked=tl.constexpr(True),
        )
    out = acc * value_scale[None, :] / weight_sum[:, None]
    tl.store(
        out_ptr + q_offset + rows[:, None] * head_dim + dims[None, :],
        out,
        mask=rows[:, None] < n_queries,
    )


@triton.jit
def _attn_fwd_combine_kernel(
    partial_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    v_scale_ptr,
    out_ptr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    n_queries,
    n_chunks,
    chunk_stride,
    head_dim: tl.constexpr,
    block_q: tl.constexpr,
) -> None:
    """Merge the softmax states of all context chunks for a tile of query
    rows of one head, in chunk order.
    """
    query_block, batch_query_head = tl.program_id(0), tl.program_id(1)
    batch = batch_query_head // n_q_heads
    kv_head = batch_query_head % n_q_heads // (n_q_heads // n_kv_heads)
    rows = query_block * block_q + tl.arange(0, block_q)
    dims = tl.arange(0, head_dim)
    mask = rows < n_queries
    offset = batch_query_head.to(tl.int64) * n_queries + rows
    row_max = tl.full((block_q,), -float("inf"), tl.float32)
    weight_sum = tl.full((block_q,), 0, tl.float32)
    acc = tl.full((block_q, head_dim), 0, tl.float32)
    for chunk in range(n_chunks):
        index = chunk * chunk_stride + offset
        chunk_max = tl.load(partial_max_ptr + index, mask=mask, other=0.0)
        new_max = tl.maximum(row_max, chunk_max)
        scale = tl.exp2(row_max - new_max)
        chunk_scale = tl.exp2(chunk_max - new_max)
        weight_sum = weight_sum * scale + chunk_scale * tl.load(
            partial_sum_ptr + index, mask=mask, other=1.0
        )
        acc = acc * scale[:, None] + chunk_scale[:, None] * tl.load(
            partial_ptr + index[:, None] * head_dim + dims[None, :],
            mask=mask[:, None],
            other=0.0,
        )
        row_max = new_max
    value_scale = tl.load(
        v_scale_ptr + (batch * n_kv_heads + kv_head) * head_dim + dims
    )
    out = acc * value_scale[None, :] / weight_sum[:, None]
    tl.store(
        out_ptr + offset[:, None] * head_dim + dims[None, :],
        out,
        mask=mask[:, None],
    )


@triton.jit
def _attn_fwd_split__qk_i8__pv_e4m3__scale_block_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    k_scale_ptr,
    partial_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    n_queries,
    n_context,
    q_batch_stride,
    q_head_stride,
    q_row_stride,
    v_batch_stride,
    v_head_stride,
    context_stride,
    chunk_tiles,
    chunk_stride,
    head_dim: tl.constexpr,
    attn_scale: tl.constexpr,
    block_q: tl.constexpr,
    block_kv: tl.constexpr,
) -> None:
    """Store the softmax state of one context chunk for a tile of query rows.

    Rows hold all query heads of a K/V head for each query, so that a few
    queries still fill the tile. Each row is quantized to INT8 with its own
    scale.
    """
    query_block, batch_kv_head, chunk = (
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
    )
    batch = batch_kv_head // n_kv_heads
    kv_head = batch_kv_head % n_kv_heads
    group: tl.constexpr = n_q_heads // n_kv_heads
    rows = tl.arange(0, block_q)
    queries = query_block * (block_q // group) + rows // group
    query_heads = kv_head * group + rows % group
    row_mask = (rows < block_q // group * group) & (queries < n_queries)
    batch_query_heads = batch * n_q_heads + query_heads
    offsets = batch_query_heads.to(tl.int64) * n_queries + queries
    dims = tl.arange(0, head_dim)
    q = tl.load(
        q_ptr
        + batch.to(tl.int64) * q_batch_stride
        + query_heads[:, None].to(tl.int64) * q_head_stride
        + queries[:, None].to(tl.int64) * q_row_stride
        + dims[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    q_scale = tl.maximum(tl.max(tl.abs(q), 1) / 127.0, 1e-12)  # ty: ignore[invalid-argument-type]
    q = libdevice.rint(q / q_scale[:, None]).to(tl.int8)
    q_scale = q_scale * attn_scale * 1.4426950408889634
    k_ptr += batch_kv_head.to(tl.int64) * n_context * head_dim
    k_scale_ptr += batch_kv_head * tl.cdiv(n_context, block_kv)  # ty: ignore[invalid-argument-type]
    v_ptr += (
        batch.to(tl.int64) * v_batch_stride
        + kv_head.to(tl.int64) * v_head_stride
    )
    first = chunk * chunk_tiles
    last = tl.minimum(first + chunk_tiles, tl.cdiv(n_context, block_kv))  # ty: ignore[invalid-argument-type]
    row_max = tl.full((block_q,), -float("inf"), tl.float32)
    weight_sum = tl.full((block_q,), 0, tl.float32)
    acc = tl.full((block_q, head_dim), 0, tl.float32)
    for start in range(first, tl.minimum(last, n_context // block_kv)):
        row_max, weight_sum, acc = _attend_tile(  # ty: ignore[invalid-argument-type]
            q,
            q_scale,
            row_max,
            weight_sum,
            acc,
            k_ptr,
            v_ptr,
            k_scale_ptr,
            start,
            n_context,
            context_stride,
            head_dim,
            block_q,
            block_kv,
            masked=tl.constexpr(False),
        )
    # Only the last tile of an uneven context has keys to mask.
    if last * block_kv > n_context:
        row_max, weight_sum, acc = _attend_tile(  # ty: ignore[invalid-argument-type]
            q,
            q_scale,
            row_max,
            weight_sum,
            acc,
            k_ptr,
            v_ptr,
            k_scale_ptr,
            last - 1,
            n_context,
            context_stride,
            head_dim,
            block_q,
            block_kv,
            masked=tl.constexpr(True),
        )
    index = chunk * chunk_stride + offsets
    tl.store(partial_max_ptr + index, row_max, mask=row_mask)
    tl.store(partial_sum_ptr + index, weight_sum, mask=row_mask)
    tl.store(
        partial_ptr + index[:, None] * head_dim + dims[None, :],
        acc,
        mask=row_mask[:, None],
    )


@functools.cache
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _context_chunk_tiles(n_tiles: int, device: torch.device) -> int:
    """Return the number of context tiles per chunk of ``n_tiles``.

    The chunks depend on the context and the GPU only, so each query row's
    output does not depend on the other rows of its call.
    """
    chunks = max(1, min(n_tiles // 16, _num_sms(device) // 8))
    return triton.cdiv(n_tiles, chunks)  # ty: ignore[invalid-argument-type]


def _split_context(programs: int, device: torch.device) -> bool:
    """Whether query rows that take ``programs`` programs per batch element
    attend context chunks in parallel.

    The batch size is left out, so every call with the same query rows, as in
    each batch of estimators of one prediction, takes the same path.
    """
    return 8 * programs < _num_sms(device)


def attn_fwd__qk_i8__pv_e4m3__scale_block(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    ks: Tensor,
    vs: Tensor,
    dtype: torch.dtype,
    scale: float | None = None,
    context_tile: int = 64,
    warps: int = 4,
    stages: int = 4,
) -> Tensor:
    """Returns attention with INT8 QK^T and FP8 (E4M3) PV accumulated in FP16
    from the `"SageAttention2++: A More Efficient Implementation of
    SageAttention2" <https://arxiv.org/abs/2505.21136>`_ paper.

    Queries are quantized to INT8 with one scale per row. Calls with few query
    rows attend chunks of the context in parallel and merge them.

    Args:
        q: Queries with shape ``[B, Hq, Q, C]``.
        k: INT8 keys with shape ``[B, Hkv, KV, C]`` and ``KV > 0``.
        v: FP8 values of magnitude at most 2.25 with shape ``[B, Hkv, C, KV]``
            and contiguous rows, which may be zero-padded.
        ks: Key scales per ``context_tile`` rows with shape
            ``[B, Hkv, ceil(KV / context_tile)]``.
        vs: Value scales per channel with shape ``[B, Hkv, C]``.
        dtype: The output dtype.
        scale: Positive attention score multiplier. ``None`` uses
            ``1 / sqrt(C)``.
        context_tile: The number of context rows per loop step, at most 64
            to keep FP16 sums of weighted values finite.
        warps: The number of warps per program.
        stages: The number of software pipeline stages.
    """
    b, h, m, d = q.shape
    if k.size(1) == 0 or h % k.size(1):
        raise ValueError("The number of K/V heads must divide the query heads")
    if k.size(-2) == 0:
        raise ValueError("Expected at least one key")
    if scale is not None and scale <= 0:
        raise ValueError(f"Expected a positive scale (got {scale})")
    if v.stride(-2) % 16:
        # Rows that aren't 16-byte aligned (copies drop the cache's zero
        # padding) slow down loads, so pad them again:
        context = v.size(-1)
        padded = v.new_zeros(*v.size()[:-1], context - context % -context_tile)
        padded[..., :context] = v
        v = padded
    k, ks, vs = k.contiguous(), ks.contiguous(), vs.contiguous()
    n = k.size(-2)
    n_tiles = triton.cdiv(n, context_tile)  # ty: ignore[invalid-argument-type]
    chunk_tiles = _context_chunk_tiles(n_tiles, q.device)
    query_blocks = triton.cdiv(m, 128 // (h // k.size(1)))  # ty: ignore[invalid-argument-type]
    if n_tiles > chunk_tiles and _split_context(
        query_blocks * k.size(1), q.device
    ):
        return _split_attention(
            q=q,
            k=k,
            v=v,
            ks=ks,
            vs=vs,
            dtype=dtype,
            scale=scale,
            context_tile=context_tile,
            chunks=triton.cdiv(n_tiles, chunk_tiles),  # ty: ignore[invalid-argument-type]
            chunk_tiles=chunk_tiles,
            query_blocks=query_blocks,
            query_tile=128,
            warps=warps,
            stages=stages,
        )
    query_tile = min(128, max(16, triton.next_power_of_2(m)))  # ty: ignore[invalid-argument-type]
    q, qs = _quantize_i8_block(q, block=query_tile)
    output = q.new_empty(q.shape, dtype=dtype)
    batch_tile = 65_535 // h
    with torch.cuda.device(q.device):
        for start in range(0, b, batch_tile):
            batch = slice(start, start + batch_tile)
            grid = (triton.cdiv(m, query_tile), min(batch_tile, b - start) * h)  # ty: ignore[invalid-argument-type]
            cast(Any, _attn_fwd__qk_i8__pv_e4m3__scale_block_kernel)[grid](
                q[batch],
                k[batch],
                v[batch],
                qs[batch],
                ks[batch],
                vs[batch],
                output[batch],
                n_q_heads=h,
                n_kv_heads=k.size(1),
                n_queries=m,
                n_context=n,
                v_batch_stride=v.stride(0),
                v_head_stride=v.stride(1),
                context_stride=v.stride(2),
                head_dim=d,
                attn_scale=d**-0.5 if scale is None else scale,
                block_q=query_tile,
                block_kv=context_tile,
                num_warps=warps,
                num_stages=stages,
                enable_fp_fusion=True,
            )

    return output


def _split_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    ks: Tensor,
    vs: Tensor,
    dtype: torch.dtype,
    scale: float | None,
    context_tile: int,
    chunks: int,
    chunk_tiles: int,
    query_blocks: int,
    query_tile: int,
    warps: int,
    stages: int,
) -> Tensor:
    # Few query rows: attend context chunks in parallel, then merge them.
    b, h, m, d = q.shape
    n, hkv = k.size(-2), k.size(1)
    if q.stride(-1) != 1:
        q = q.contiguous()
    output = q.new_empty(q.shape, dtype=dtype)
    # Per chunk and row: the running maximum, the weight sum, and the
    # unnormalized output, in one allocation.
    rows = chunks * b * h * m
    state = q.new_empty(rows * (d + 2), dtype=torch.float32)
    partial_max = state[:rows].view(chunks, b, h, m)
    partial_sum = state[rows : 2 * rows].view(chunks, b, h, m)
    partial = state[2 * rows :].view(chunks, b, h, m, d)
    batch_tile = 65_535 // h
    with torch.cuda.device(q.device):
        for start in range(0, b, batch_tile):
            batch = slice(start, start + batch_tile)
            batches = min(batch_tile, b - start)
            cast(Any, _attn_fwd_split__qk_i8__pv_e4m3__scale_block_kernel)[
                (query_blocks, batches * hkv, chunks)  # ty: ignore[invalid-argument-type]
            ](
                q[batch],
                k[batch],
                v[batch],
                ks[batch],
                partial[:, batch],
                partial_max[:, batch],
                partial_sum[:, batch],
                n_q_heads=h,
                n_kv_heads=hkv,
                n_queries=m,
                n_context=n,
                q_batch_stride=q.stride(0),
                q_head_stride=q.stride(1),
                q_row_stride=q.stride(2),
                v_batch_stride=v.stride(0),
                v_head_stride=v.stride(1),
                context_stride=v.stride(2),
                chunk_tiles=chunk_tiles,
                chunk_stride=b * h * m,
                head_dim=d,
                attn_scale=d**-0.5 if scale is None else scale,
                block_q=query_tile,
                block_kv=context_tile,
                num_warps=warps,
                num_stages=stages,
                enable_fp_fusion=True,
            )
            cast(Any, _attn_fwd_combine_kernel)[
                (triton.cdiv(m, 64), batches * h)  # ty: ignore[invalid-argument-type]
            ](
                partial[:, batch],
                partial_max[:, batch],
                partial_sum[:, batch],
                vs[batch],
                output[batch],
                n_q_heads=h,
                n_kv_heads=hkv,
                n_queries=m,
                n_chunks=chunks,
                chunk_stride=b * h * m,
                head_dim=d,
                block_q=64,
                enable_fp_fusion=True,
            )

    return output
