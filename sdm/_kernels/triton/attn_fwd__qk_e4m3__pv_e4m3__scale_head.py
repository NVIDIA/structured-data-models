# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

from sdm._kernels.triton.attn_fwd__qk_i8__pv_e4m3__scale_block import (
    _attn_fwd_combine_kernel,
    _num_sms,
)


# References:
# - FlashAttention-2: https://arxiv.org/abs/2307.08691
# - Attention Quantization for Tabular Foundation Models: https://arxiv.org/abs/2609.13031
@triton.jit
def _attn_fwd__qk_e4m3__pv_e4m3__scale_head_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    q_scale_ptr,
    k_scale_ptr,
    v_scale_ptr,
    out_ptr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    shared_kv: tl.constexpr,
    n_queries,
    n_context,
    # V may have zero rows past n_context for aligned loads; partial tiles
    # read them with zero weights.
    v_stride,
    head_dim: tl.constexpr,
    attn_scale: tl.constexpr,
    block_q: tl.constexpr,
    block_kv: tl.constexpr,
    # Whether block_kv divides n_context, so no tile needs bounds masks.
    even_context: tl.constexpr,
    acc_flush_tiles: tl.constexpr,
    scale_weights_in_exp: tl.constexpr,
    fuse_score_scale: tl.constexpr,
) -> None:
    """Write attention outputs for one query tile and head per program.

    Each program keeps a ``[block_q, head_dim]`` query tile and loops over
    context tiles of ``block_kv`` rows. Both matrix multiplications use
    the full head width.
    """
    query_block, batch_query_head = tl.program_id(0), tl.program_id(1)
    batch = batch_query_head // n_q_heads
    query_head = batch_query_head % n_q_heads
    # Grouped-query attention shares K/V heads when n_q_heads > n_kv_heads.
    batch_kv_head = query_head // (n_q_heads // n_kv_heads)
    if not shared_kv:
        batch_kv_head += batch * n_kv_heads
    # Tensors may exceed 2**31 elements, so widen per-head offsets to int64.
    q_offset = batch_query_head.to(tl.int64) * n_queries * head_dim
    k_offset = batch_kv_head.to(tl.int64) * n_context * head_dim
    v_offset = batch_kv_head.to(tl.int64) * v_stride * head_dim
    rows = query_block * block_q + tl.arange(0, block_q)
    cols = tl.arange(0, block_kv)
    dims = tl.arange(0, head_dim)
    q = tl.load(
        q_ptr + q_offset + rows[:, None] * head_dim + dims[None, :],
        mask=rows[:, None] < n_queries,
        other=0.0,
    )
    # Restore Q/K magnitudes and convert natural-exponential scores to base 2.
    score_scale = (
        tl.load(q_scale_ptr + batch_query_head)
        * tl.load(k_scale_ptr + batch_kv_head)
        * attn_scale
        * 1.4426950408889634
    )
    value_scale = tl.load(v_scale_ptr + batch_kv_head)
    row_max = tl.full((block_q,), -float("inf"), tl.float32)
    weight_sum = tl.full((block_q,), 0, tl.float32)
    acc = tl.full((block_q, head_dim), 0, tl.float32)
    if acc_flush_tiles > 0:
        outer_acc = tl.full((block_q, head_dim), 0, tl.float32)
        outer_max = tl.full((block_q,), -float("inf"), tl.float32)
    k_ptrs = k_ptr + k_offset + cols[None, :] * head_dim + dims[:, None]
    v_ptrs = v_ptr + v_offset + cols[:, None] + dims[None, :] * v_stride
    # A trip count known to be positive saves registers.
    n_tiles = tl.maximum(tl.cdiv(n_context, block_kv), 1)  # ty: ignore[invalid-argument-type]
    for start in range(n_tiles):
        # 1. Tiled QK^T: reduce over channels to get [block_q, block_kv].
        indices = start * block_kv + cols
        if even_context:
            k = tl.load(k_ptrs)
        else:
            k = tl.load(k_ptrs, mask=indices[None, :] < n_context, other=0.0)
        score = tl.dot(q, k, max_num_imprecise_acc=32)

        # 2. Online softmax: update row maxima and weight sums across tiles.
        if fuse_score_scale and attn_scale > 0:
            if not even_context:
                score = tl.where(
                    indices[None, :] < n_context, score, -float("inf")
                )
            new_max = tl.maximum(row_max, tl.max(score, 1) * score_scale)  # ty: ignore[invalid-argument-type]
            shift = new_max - 8.0 if scale_weights_in_exp else new_max
            weights = tl.exp2(score * score_scale - shift[:, None])
        else:
            score *= score_scale
            # Only the last tile of an uneven context has columns to mask.
            if not even_context:  # noqa: SIM102 - constexpr guard.
                if start + 1 == n_tiles:
                    score = tl.where(
                        indices[None, :] < n_context, score, -float("inf")
                    )
            new_max = tl.maximum(row_max, tl.max(score, 1))  # ty: ignore[invalid-argument-type]
            if scale_weights_in_exp:
                weights = tl.exp2(score - (new_max[:, None] - 8.0))
            else:
                weights = tl.exp2(score - new_max[:, None])
        correction = tl.exp2(row_max - new_max)
        weight_sum = weight_sum * correction + tl.sum(weights, 1)  # ty: ignore[invalid-argument-type]
        acc *= correction[:, None]

        # 3. Tiled weights-V: reduce over context to get [block_q, head_dim].
        if even_context:
            v = tl.load(v_ptrs)
        else:
            v = tl.load(v_ptrs, mask=indices[:, None] < v_stride, other=0.0)
        acc = tl.dot(
            (weights if scale_weights_in_exp else weights * 256.0).to(
                tl.float8e4nv
            ),
            v,
            acc,
            max_num_imprecise_acc=32,
        )
        k_ptrs += block_kv * head_dim
        v_ptrs += block_kv
        # Periodically flush the dot accumulator to FP32 for long L4 contexts.
        if acc_flush_tiles > 0:  # noqa: SIM102 - constexpr guard avoids modulo zero.
            if ((start + 1) % acc_flush_tiles == 0) | (  # ty: ignore[unsupported-operator]
                start + 1 == n_tiles
            ):
                outer_acc = (
                    outer_acc * tl.exp2(outer_max - new_max)[:, None] + acc
                )
                outer_max = new_max
                acc = tl.full((block_q, head_dim), 0, tl.float32)
        row_max = new_max
    if acc_flush_tiles > 0:
        acc = outer_acc
    # After all tiles, divide accumulated weighted values by the weight sum.
    out = acc * value_scale / weight_sum[:, None]
    if not scale_weights_in_exp:
        out *= 1.0 / 256.0
    tl.store(
        out_ptr + q_offset + rows[:, None] * head_dim + dims[None, :],
        out,
        mask=rows[:, None] < n_queries,
    )


@triton.jit
def _attend_tile(
    q,
    score_scale,
    row_max,
    weight_sum,
    acc,
    k_ptr,
    v_ptr,
    start,
    n_context,
    v_stride,
    head_dim: tl.constexpr,
    block_kv: tl.constexpr,
    masked: tl.constexpr,
):
    """Return the online softmax state after one tile of keys."""
    cols = tl.arange(0, block_kv)
    indices = start * block_kv + cols
    dims = tl.arange(0, head_dim)
    k_ptr += start.to(tl.int64) * block_kv * head_dim
    k_ptrs = k_ptr + cols[None, :] * head_dim + dims[:, None]
    v_ptrs = v_ptr + indices[:, None] + dims[None, :] * v_stride
    if masked:
        k = tl.load(k_ptrs, mask=indices[None, :] < n_context, other=0.0)
        v = tl.load(v_ptrs, mask=indices[:, None] < n_context, other=0.0)
    else:
        k = tl.load(k_ptrs)
        v = tl.load(v_ptrs)
    score = tl.dot(q, k, max_num_imprecise_acc=32)
    if masked:
        score = tl.where(indices[None, :] < n_context, score, -float("inf"))
    new_max = tl.maximum(row_max, tl.max(score, 1) * score_scale)  # ty: ignore[invalid-argument-type]
    weights = tl.exp2(score * score_scale[:, None] - (new_max[:, None] - 8.0))
    correction = tl.exp2(row_max - new_max)
    weight_sum = weight_sum * correction + tl.sum(weights, 1)  # ty: ignore[invalid-argument-type]
    tile = tl.dot(weights.to(tl.float8e4nv), v, max_num_imprecise_acc=32)
    return new_max, weight_sum, acc * correction[:, None] + tile


@triton.jit
def _attn_fwd_split__qk_e4m3__pv_e4m3__scale_head_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    q_scale_ptr,
    k_scale_ptr,
    partial_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    shared_kv: tl.constexpr,
    n_queries,
    n_context,
    v_stride,
    chunk_tiles,
    chunk_stride,
    head_dim: tl.constexpr,
    attn_scale: tl.constexpr,
    block_q: tl.constexpr,
    block_kv: tl.constexpr,
) -> None:
    """Store one context chunk's softmax state for a tile of query rows."""
    batch_kv_head, query_block, chunk = (
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
    )
    batch = batch_kv_head // n_kv_heads
    kv_head = batch_kv_head % n_kv_heads
    cache_head = kv_head if shared_kv else batch_kv_head
    group: tl.constexpr = n_q_heads // n_kv_heads
    rows = tl.arange(0, block_q)
    queries = query_block * (block_q // group) + rows // group
    query_heads = kv_head * group + rows % group
    row_mask = (rows < block_q // group * group) & (queries < n_queries)
    batch_query_heads = batch * n_q_heads + query_heads
    offsets = batch_query_heads.to(tl.int64) * n_queries + queries
    dims = tl.arange(0, head_dim)
    q = tl.load(
        q_ptr + offsets[:, None] * head_dim + dims[None, :],
        mask=row_mask[:, None],
        other=0.0,
    )
    score_scale = (
        tl.load(q_scale_ptr + batch_query_heads, mask=row_mask, other=1.0)
        * tl.load(k_scale_ptr + cache_head)
        * attn_scale
        * 1.4426950408889634
    )
    k_ptr += cache_head.to(tl.int64) * n_context * head_dim
    v_ptr += cache_head.to(tl.int64) * v_stride * head_dim
    first = chunk * chunk_tiles
    last = tl.minimum(first + chunk_tiles, tl.cdiv(n_context, block_kv))  # ty: ignore[invalid-argument-type]
    row_max = tl.full((block_q,), -float("inf"), tl.float32)
    weight_sum = tl.full((block_q,), 0, tl.float32)
    acc = tl.full((block_q, head_dim), 0, tl.float32)
    for start in range(first, tl.minimum(last, n_context // block_kv)):
        row_max, weight_sum, acc = _attend_tile(  # ty: ignore[invalid-argument-type]
            q,
            score_scale,
            row_max,
            weight_sum,
            acc,
            k_ptr,
            v_ptr,
            start,
            n_context,
            v_stride,
            head_dim,
            block_kv,
            masked=tl.constexpr(False),
        )
    if last * block_kv > n_context:
        row_max, weight_sum, acc = _attend_tile(  # ty: ignore[invalid-argument-type]
            q,
            score_scale,
            row_max,
            weight_sum,
            acc,
            k_ptr,
            v_ptr,
            last - 1,
            n_context,
            v_stride,
            head_dim,
            block_kv,
            masked=tl.constexpr(True),
        )
    index = chunk.to(tl.int64) * chunk_stride + offsets
    tl.store(partial_max_ptr + index, row_max, mask=row_mask)
    tl.store(partial_sum_ptr + index, weight_sum, mask=row_mask)
    tl.store(
        partial_ptr + index[:, None] * head_dim + dims[None, :],
        acc,
        mask=row_mask[:, None],
    )


def attn_fwd__qk_e4m3__pv_e4m3__scale_head(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    qs: Tensor,
    ks: Tensor,
    vs: Tensor,
    dtype: torch.dtype,
    query_tile: int,
    scale: float | None = None,
    context_tile: int = 64,
    warps: int = 4,
    stages: int = 2,
    accumulation_chunk: int = 0,
    scale_weights_in_exp: bool = False,
    fuse_score_scale: bool = False,
) -> Tensor:
    b, h, m, d = q.shape
    if k.size(1) == 0 or h % k.size(1):
        raise ValueError("The number of K/V heads must divide the query heads")
    kv_batch = k.size(0)
    if kv_batch not in (1, b) or any(
        tensor.size(0) != kv_batch for tensor in (v, ks, vs)
    ):
        raise ValueError("K/V batch size must match the query batch or be one")
    shared_kv = kv_batch == 1 and b != 1
    n = k.size(-2)
    # Calls with at most one query block per SM split the context into chunks.
    hkv = k.size(1)
    split_tile = (
        32 if d == 256 else min(128, 16 * triton.next_power_of_2(h // hkv))  # ty: ignore[invalid-argument-type]
    )
    n_tiles = triton.cdiv(n, context_tile)  # ty: ignore[invalid-argument-type]
    sms = _num_sms(q.device)
    chunks = max(1, min(n_tiles // 16, sms // 8))
    blocks_per_batch = triton.cdiv(m, query_tile) * h  # ty: ignore[invalid-argument-type]
    scratch_per_batch = h * m * (d + 2) * 4
    scratch_limit = 1 << 30
    if shared_kv and h // hkv <= split_tile and 0 < blocks_per_batch <= sms:
        single_chunks = min(chunks, scratch_limit // scratch_per_batch)
        if single_chunks > 1:
            # Keep the split and its FP8 rounding identical to one query batch.
            batch_limit = min(
                sms // blocks_per_batch,
                scratch_limit // (scratch_per_batch * single_chunks),
            )
            if b > batch_limit:
                return torch.cat(
                    [
                        attn_fwd__qk_e4m3__pv_e4m3__scale_head(
                            batch_queries,
                            k,
                            v,
                            batch_scales,
                            ks,
                            vs,
                            dtype,
                            query_tile,
                            scale,
                            context_tile=context_tile,
                            warps=warps,
                            stages=stages,
                            accumulation_chunk=accumulation_chunk,
                            scale_weights_in_exp=scale_weights_in_exp,
                            fuse_score_scale=fuse_score_scale,
                        )
                        for batch_queries, batch_scales in zip(
                            q.split(batch_limit),
                            qs.split(batch_limit),
                            strict=True,
                        )
                    ]
                )

    # Q/K are [batch, heads, sequence, channels]; V is transposed.
    output = q.new_empty(q.shape, dtype=dtype)
    # Cap the split scratch at 1 GiB:
    chunks = min(chunks, scratch_limit // max(1, b * scratch_per_batch))
    if chunks > 1 and h // hkv <= split_tile and b * blocks_per_batch <= sms:
        query_blocks = triton.cdiv(m, split_tile // (h // hkv))  # ty: ignore[invalid-argument-type]
        chunk_tiles = triton.cdiv(n_tiles, chunks)  # ty: ignore[invalid-argument-type]
        chunks = triton.cdiv(n_tiles, chunk_tiles)  # ty: ignore[invalid-argument-type]
        # Each chunk's unnormalized outputs, running maxima and weight sums:
        rows = chunks * b * h * m
        state = q.new_empty(rows * (d + 2), dtype=torch.float32)
        partial = state[: rows * d].view(chunks, b, h, m, d)
        partial_max = state[rows * d : rows * (d + 1)].view(chunks, b, h, m)
        partial_sum = state[rows * (d + 1) :].view(chunks, b, h, m)
        with torch.cuda.device(q.device):
            cast(Any, _attn_fwd_split__qk_e4m3__pv_e4m3__scale_head_kernel)[
                (b * hkv, query_blocks, chunks)
            ](
                q,
                k,
                v,
                qs,
                ks,
                partial,
                partial_max,
                partial_sum,
                n_q_heads=h,
                n_kv_heads=hkv,
                shared_kv=shared_kv,
                n_queries=m,
                n_context=n,
                v_stride=v.size(-1),
                chunk_tiles=chunk_tiles,
                chunk_stride=b * h * m,
                head_dim=d,
                attn_scale=d**-0.5 if scale is None else scale,
                block_q=split_tile,
                block_kv=context_tile,
                num_warps=warps,
                num_stages=stages,
                enable_fp_fusion=True,
            )
            combine_tile = 32 if d == 256 else 64
            cast(Any, _attn_fwd_combine_kernel)[
                (b * h, triton.cdiv(m, combine_tile))  # ty: ignore[invalid-argument-type]
            ](
                partial,
                partial_max,
                partial_sum,
                # The combine kernel reads one value scale per channel.
                vs.view(kv_batch, hkv, 1).expand(b, hkv, d).contiguous(),
                output,
                n_q_heads=h,
                n_kv_heads=hkv,
                n_queries=m,
                n_chunks=chunks,
                chunk_stride=b * h * m,
                head_dim=d,
                block_q=combine_tile,
                enable_fp_fusion=True,
            )

        return output
    # CUDA grids allow at most 65,535 programs along the batch-head axis.
    batch_tile = 65_535 // h
    with torch.cuda.device(q.device):
        for start in range(0, b, batch_tile):
            batch = slice(start, start + batch_tile)
            kv = slice(None) if shared_kv else batch
            grid = (triton.cdiv(m, query_tile), min(batch_tile, b - start) * h)  # ty: ignore[invalid-argument-type]
            cast(Any, _attn_fwd__qk_e4m3__pv_e4m3__scale_head_kernel)[grid](
                q[batch],
                k[kv],
                v[kv],
                qs[batch],
                ks[kv],
                vs[kv],
                output[batch],
                n_q_heads=h,
                n_kv_heads=k.size(1),
                shared_kv=shared_kv,
                n_queries=m,
                n_context=n,
                v_stride=v.size(-1),
                head_dim=d,
                attn_scale=d**-0.5 if scale is None else scale,
                block_q=query_tile,
                block_kv=context_tile,
                # An empty context runs one masked tile.
                even_context=n > 0 and n % context_tile == 0,
                # Contexts of at most one chunk need no flush.
                acc_flush_tiles=accumulation_chunk
                if n > accumulation_chunk * context_tile
                else 0,
                scale_weights_in_exp=scale_weights_in_exp,
                fuse_score_scale=fuse_score_scale,
                num_warps=warps,
                num_stages=stages,
                enable_fp_fusion=True,
            )

    return output
