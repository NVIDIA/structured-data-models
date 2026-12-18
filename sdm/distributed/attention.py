# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import dataclass
from functools import partial
from typing import Literal, cast, overload

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup

from sdm._memory import chunk_memory_limit
from sdm.cache import KVCacheEntry
from sdm.nn import SDPA, Attention, TransformerBlock


def _partial_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    # Q: [B, Hkv, G, Q, D], KV: [B, Hkv, 1, K, D].
    with torch.autocast(query.device.type, enabled=False):
        scores = query.float() @ key.float().transpose(-1, -2)
        scores.mul_(scale)
        if mask is not None:
            scores.masked_fill_(mask, -math.inf)
        maximum = scores.amax(-1)
        safe_max = maximum.masked_fill(maximum.isneginf(), 0)
        weights = (scores - safe_max.unsqueeze(-1)).exp()
        return maximum, weights.sum(-1), weights @ value.float()


def _gather_key_value_tile(
    key: Tensor,
    value: Tensor,
    lengths: list[int],
    rank: int,
    group: ProcessGroup | None,
    batch_start: int,
    batch_end: int,
) -> tuple[Tensor, Tensor]:
    """Assemble one bounded batch tile in group-rank key order."""
    batch = batch_end - batch_start
    keys = key.new_empty((batch, sum(lengths), *key.shape[-2:]))
    values = value.new_empty((batch, sum(lengths), *value.shape[-2:]))
    if batch == 1 and min(lengths) == max(lengths):
        # A single batch lets each rank write directly into its sequence
        # interval. PyTorch versions before the rename use the older API.
        gather = getattr(
            dist, "all_gather_single", dist.all_gather_into_tensor
        )
        gather(keys[0], key[batch_start].contiguous(), group=group)
        gather(values[0], value[batch_start].contiguous(), group=group)
        return keys, values

    offset = 0
    for source, length in enumerate(lengths):
        if not length:
            continue
        source_rank = (
            dist.get_global_rank(group, source)
            if group is not None
            else source
        )
        if rank == source:
            k = key[batch_start:batch_end].contiguous()
            v = value[batch_start:batch_end].contiguous()
        else:
            k = key.new_empty((batch, length, *key.shape[-2:]))
            v = value.new_empty((batch, length, *value.shape[-2:]))
        dist.broadcast(k, src=source_rank, group=group)
        dist.broadcast(v, src=source_rank, group=group)
        keys[:, offset : offset + length].copy_(k)
        values[:, offset : offset + length].copy_(v)
        offset += length
        del k, v
    return keys, values


@torch.inference_mode()
def sharded_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    group: ProcessGroup | None = None,
    scale: float | None = None,
    seqused_key_value: Tensor | None = None,
    replicated_query: bool = False,
    uniform_shards: bool = False,
    query_chunk_size: int = 128,
    key_chunk_size: int = 256,
    batch_chunk_size: int = 16,
) -> Tensor:
    """Attend local queries with bounded distributed KV and score tiles.

    All group members must call this function in the same order, with the
    same broadcastable batch shape, head counts, dtypes and chunk sizes.
    Query and key sequence lengths may differ between ranks, including zero.
    Global key order is group-rank order followed by local sequence order.
    Each KV chunk is broadcast once and merged with online softmax statistics
    in float32. For non-replicated FP32 queries whose global key length fits
    one key chunk, native SDPA consumes a gathered KV batch tile instead.
    There is no dropout or gradient support.

    Args:
        query: Local queries of shape ``[..., Q, Hq, D]``.
        key: Local keys of shape ``[..., K, Hkv, D]``.
        value: Local values of shape ``[..., K, Hkv, Dv]``.
        group: Group sharing KV shards; ``None`` uses the default group when
            initialized, or executes locally when distributed is uninitialized.
        scale: Score multiplier; defaults to ``1 / sqrt(D)``.
        seqused_key_value: Valid global key prefix lengths, shape ``[...]``.
        replicated_query: Queries are identical on every group member. Merge
            partial statistics with reductions instead of broadcasting KV.
        uniform_shards: All ranks have the same local query length and the
            same local key length. Skip exchanging lengths when the caller
            can guarantee both conditions.
        query_chunk_size: Maximum queries in a score block.
        key_chunk_size: Maximum keys in a broadcast and score block.
        batch_chunk_size: Maximum flattened batch entries per broadcast.

    Returns:
        Local query outputs of shape ``[..., Q, Hq, Dv]``, in query dtype.
        Queries without valid keys produce zeros.
    """
    distributed = dist.is_initialized()
    world_size = dist.get_world_size(group) if distributed else 1
    rank = dist.get_rank(group) if distributed else 0
    lengths = [key.size(-3)]
    query_lengths = [query.size(-3)]
    if uniform_shards:
        lengths *= world_size
        query_lengths *= world_size
    elif world_size > 1:
        length = torch.tensor(
            [lengths[0], query_lengths[0]],
            dtype=torch.int64,
            device=key.device,
        )
        gathered = [torch.empty_like(length) for _ in range(world_size)]
        dist.all_gather(gathered, length, group=group)
        # The small metadata exchange is an explicit scheduling boundary.
        lengths = [int(item[0].item()) for item in gathered]
        query_lengths = [int(item[1].item()) for item in gathered]

    batch_shapes = [query.shape[:-3], key.shape[:-3], value.shape[:-3]]
    if seqused_key_value is not None:
        batch_shapes.append(seqused_key_value.shape)
    batch_shape = torch.broadcast_shapes(*batch_shapes)
    batch_size = math.prod(batch_shape)
    q_len, q_heads, channels = query.shape[-3:]
    kv_heads = key.size(-2)
    if q_heads % kv_heads:
        raise ValueError("Query head count must be divisible by KV head count")
    groups = q_heads // kv_heads
    value_channels = value.size(-1)
    if not batch_size or not sum(lengths) or not sum(query_lengths):
        return query.new_zeros((*batch_shape, q_len, q_heads, value_channels))
    out = query.new_zeros((*batch_shape, q_len, q_heads, value_channels))

    query = query.expand(*batch_shape, *query.shape[-3:]).reshape(
        batch_size, q_len, q_heads, channels
    )
    key = key.expand(*batch_shape, *key.shape[-3:]).reshape(
        batch_size, key.size(-3), kv_heads, channels
    )
    value = value.expand(*batch_shape, *value.shape[-3:]).reshape(
        batch_size, value.size(-3), kv_heads, value_channels
    )
    out_flat = out.reshape(batch_size, q_len, q_heads, value_channels)
    valid_lengths = (
        None
        if seqused_key_value is None
        else seqused_key_value.expand(batch_shape).reshape(batch_size)
    )
    scale = channels**-0.5 if scale is None else scale

    native = (
        SDPA(
            num_query_heads=q_heads, num_key_value_heads=kv_heads, scale=scale
        )
        if world_size == 1 and key.size(-3) <= key_chunk_size
        else None
    )

    short_global = (
        world_size > 1
        and not replicated_query
        and sum(lengths) <= key_chunk_size
        and query.dtype == key.dtype == value.dtype == torch.float32
    )
    short_native = (
        SDPA(
            num_query_heads=q_heads, num_key_value_heads=kv_heads, scale=scale
        )
        if short_global
        else None
    )

    for batch_start in range(0, batch_size, batch_chunk_size):
        batch_end = min(batch_start + batch_chunk_size, batch_size)
        b = batch_end - batch_start
        if short_native is not None:
            # Even ranks with no local queries must supply and receive KV.
            keys, values = _gather_key_value_tile(
                key, value, lengths, rank, group, batch_start, batch_end
            )
            mask = None
            if valid_lengths is not None:
                indices = torch.arange(sum(lengths), device=key.device)
                mask = indices < valid_lengths[batch_start:batch_end, None]
                mask = mask[:, None, None, :]
            for query_start in range(0, q_len, query_chunk_size):
                query_end = min(query_start + query_chunk_size, q_len)
                with torch.autocast(query.device.type, enabled=False):
                    out_flat[batch_start:batch_end, query_start:query_end] = (
                        short_native(
                            query[
                                batch_start:batch_end, query_start:query_end
                            ],
                            keys,
                            values,
                            attn_mask=mask,
                        )
                    )
            del keys, values
            continue
        if native is not None:
            mask = None
            if valid_lengths is not None:
                indices = torch.arange(key.size(-3), device=key.device)
                mask = indices < valid_lengths[batch_start:batch_end, None]
                mask = mask[:, None, None, :]
            for query_start in range(0, q_len, query_chunk_size):
                query_end = min(query_start + query_chunk_size, q_len)
                query_slice = slice(query_start, query_end)
                out_flat[batch_start:batch_end, query_slice] = native(
                    query[batch_start:batch_end, query_start:query_end],
                    key[batch_start:batch_end],
                    value[batch_start:batch_end],
                    attn_mask=mask,
                )
            continue
        # [B, Hkv, G, Q, D]; KV heads broadcast across GQA groups.
        q = (
            query[batch_start:batch_end]
            .reshape(b, q_len, kv_heads, groups, channels)
            .permute(0, 2, 3, 1, 4)
        )
        maximum = q.new_full(
            (b, kv_heads, groups, q_len), -math.inf, dtype=torch.float32
        )
        normalizer = torch.zeros_like(maximum)
        numerator = q.new_zeros(
            (b, kv_heads, groups, q_len, value_channels), dtype=torch.float32
        )
        key_offset = 0
        for source, length in enumerate(lengths):
            if replicated_query and source != rank:
                key_offset += length
                continue
            source_rank = (
                dist.get_global_rank(group, source)
                if group is not None
                else source
            )
            for key_start in range(0, length, key_chunk_size):
                key_end = min(key_start + key_chunk_size, length)
                k_len = key_end - key_start
                if rank == source:
                    k = key[
                        batch_start:batch_end, key_start:key_end
                    ].contiguous()
                    v = value[
                        batch_start:batch_end, key_start:key_end
                    ].contiguous()
                else:
                    k = key.new_empty((b, k_len, kv_heads, channels))
                    v = value.new_empty((b, k_len, kv_heads, value_channels))
                if world_size > 1 and not replicated_query:
                    dist.broadcast(k, src=source_rank, group=group)
                    dist.broadcast(v, src=source_rank, group=group)
                k = k.permute(0, 2, 1, 3).unsqueeze(2)
                v = v.permute(0, 2, 1, 3).unsqueeze(2)
                mask = None
                if valid_lengths is not None:
                    indices = torch.arange(
                        key_offset + key_start,
                        key_offset + key_end,
                        device=query.device,
                    )
                    mask = indices.unsqueeze(0) >= valid_lengths[
                        batch_start:batch_end
                    ].unsqueeze(-1)
                    mask = mask[:, None, None, None, :]
                for query_start in range(0, q_len, query_chunk_size):
                    query_end = min(query_start + query_chunk_size, q_len)
                    index = (..., slice(query_start, query_end))
                    block_max, block_sum, block_value = _partial_attention(
                        query=q[..., query_start:query_end, :],
                        key=k,
                        value=v,
                        mask=mask,
                        scale=scale,
                    )
                    merged_max = torch.maximum(maximum[index], block_max)
                    # Empty/all-masked blocks have max=-inf. Subtract zero
                    # there so masked exponentials are zero, never NaN.
                    safe_max = merged_max.masked_fill(merged_max.isneginf(), 0)
                    old_weight = (maximum[index] - safe_max).exp()
                    block_weight = (block_max - safe_max).exp()
                    normalizer[index] = (
                        normalizer[index] * old_weight
                        + block_sum * block_weight
                    )
                    numerator[..., query_start:query_end, :] = numerator[
                        ..., query_start:query_end, :
                    ] * old_weight.unsqueeze(
                        -1
                    ) + block_value * block_weight.unsqueeze(-1)
                    maximum[index] = merged_max
            key_offset += length
        if replicated_query and world_size > 1 and q_len:
            global_max = maximum.clone()
            dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=group)
            safe_max = global_max.masked_fill(global_max.isneginf(), 0)
            weight = (maximum - safe_max).exp()
            normalizer.mul_(weight)
            numerator.mul_(weight.unsqueeze(-1))
            dist.all_reduce(normalizer, group=group)
            dist.all_reduce(numerator, group=group)
        result = numerator / normalizer.clamp_min(
            torch.finfo(torch.float32).tiny
        ).unsqueeze(-1)
        out_flat[batch_start:batch_end] = result.permute(
            0, 3, 1, 2, 4
        ).reshape(b, q_len, q_heads, value_channels)
    return out


@overload
def distributed_transformer_block(
    block: TransformerBlock,
    query: Tensor,
    key_value: Tensor | KVCacheEntry | None = None,
    *,
    group: ProcessGroup | None,
    global_key_length: int,
    query_positions: Tensor | None = None,
    key_positions: Tensor | None = None,
    return_key_value: Literal[False] = False,
    seqused_key_value: Tensor | None = None,
    replicated_query: bool = False,
    uniform_shards: bool = False,
    query_chunk_size: int = 128,
    key_chunk_size: int = 256,
    batch_chunk_size: int = 16,
    projection_batch_size: int | Literal["auto"] = "auto",
) -> Tensor: ...


@overload
def distributed_transformer_block(
    block: TransformerBlock,
    query: Tensor,
    key_value: Tensor | KVCacheEntry | None = None,
    *,
    group: ProcessGroup | None,
    global_key_length: int,
    query_positions: Tensor | None = None,
    key_positions: Tensor | None = None,
    return_key_value: Literal[True],
    seqused_key_value: Tensor | None = None,
    replicated_query: bool = False,
    uniform_shards: bool = False,
    query_chunk_size: int = 128,
    key_chunk_size: int = 256,
    batch_chunk_size: int = 16,
    projection_batch_size: int | Literal["auto"] = "auto",
) -> tuple[Tensor, KVCacheEntry]: ...


@overload
def distributed_transformer_block(
    block: TransformerBlock,
    query: Tensor,
    key_value: Tensor | KVCacheEntry | None = None,
    *,
    group: ProcessGroup | None,
    global_key_length: int,
    query_positions: Tensor | None = None,
    key_positions: Tensor | None = None,
    return_key_value: bool,
    seqused_key_value: Tensor | None = None,
    replicated_query: bool = False,
    uniform_shards: bool = False,
    query_chunk_size: int = 128,
    key_chunk_size: int = 256,
    batch_chunk_size: int = 16,
    projection_batch_size: int | Literal["auto"] = "auto",
) -> Tensor | tuple[Tensor, KVCacheEntry]: ...


@torch.inference_mode()
def distributed_transformer_block(
    block: TransformerBlock,
    query: Tensor,
    key_value: Tensor | KVCacheEntry | None = None,
    *,
    group: ProcessGroup | None,
    global_key_length: int,
    query_positions: Tensor | None = None,
    key_positions: Tensor | None = None,
    return_key_value: bool = False,
    seqused_key_value: Tensor | None = None,
    replicated_query: bool = False,
    uniform_shards: bool = False,
    query_chunk_size: int = 128,
    key_chunk_size: int = 256,
    batch_chunk_size: int = 16,
    projection_batch_size: int | Literal["auto"] = "auto",
) -> Tensor | tuple[Tensor, KVCacheEntry]:
    """Run an inference transformer block with sequence-sharded KV.

    Parameters follow :class:`sdm.nn.TransformerBlock`. ``global_key_length``
    is used for query scaling, and positions refer to the unsharded sequence.
    All ranks participate even when their local query sequence is empty.
    Set ``uniform_shards=True`` only when query lengths are identical across
    ranks and key lengths are also identical across ranks.
    Returned KV contains only this rank's transformed key/value projections.
    ``projection_batch_size="auto"`` uses the block's native memory budget
    for projection, output and MLP work over independent batch entries. This
    is separate from score chunking. Full output and requested cache storage
    remain allocated. When returning K/V with a shared broadcast batch, the
    block runs without projection chunking to retain its original cache shape.
    """
    if isinstance(key_value, KVCacheEntry) and (
        not isinstance(key_value.key, Tensor)
        or not isinstance(key_value.value, Tensor)
        or key_value.query_scale is not None
    ):
        raise ValueError("Context-parallel attention requires unquantized K/V")
    batch_shapes = [query.shape[:-2]]
    if isinstance(key_value, Tensor):
        batch_shapes.append(key_value.shape[:-2])
    elif isinstance(key_value, KVCacheEntry):
        batch_shapes.extend(
            [key_value.key.size()[:-3], key_value.value.size()[:-3]]
        )
    if seqused_key_value is not None:
        batch_shapes.append(seqused_key_value.shape)
    for positions in (query_positions, key_positions):
        if positions is not None:
            batch_shapes.append(positions.shape[:-1])
    batch_shape = torch.broadcast_shapes(*batch_shapes)
    batch_size = math.prod(batch_shape)
    if projection_batch_size == "auto":
        element_size = (
            torch.get_autocast_dtype(query.device.type).itemsize
            if torch.is_autocast_enabled(query.device.type)
            else query.element_size()
        )
        local_key_length = (
            key_value.key.size(-3)
            if isinstance(key_value, KVCacheEntry)
            else query.size(-2)
            if key_value is None
            else key_value.size(-2)
        )
        projection_batch_size = block.auto_batch_size_limit(
            device=query.device,
            element_size=element_size,
            query_length=query.size(-2),
            key_value_length=local_key_length,
        )
        world_size = dist.get_world_size(group) if dist.is_initialized() else 1
        if query.is_cuda and world_size > 1:
            projection_bytes = block.peak_bytes_per_example(
                element_size=element_size,
                query_length=query.size(-2),
                key_value_length=local_key_length,
            )
            # Explicit float32 score, shifted score and softmax weights may
            # coexist. Score batches are bounded independently of projections.
            score_bytes = (
                3
                * 4
                * block.attn.num_query_heads
                * min(query.size(-2), query_chunk_size)
                * min(
                    local_key_length
                    if replicated_query
                    else global_key_length,
                    key_chunk_size,
                )
            )
            if (
                not replicated_query
                and global_key_length <= key_chunk_size
                and element_size == 4
                and query.dtype == torch.float32
            ):
                # Gathered KV plus one owner tile, bounded by global KV size.
                kv_bytes = (
                    2
                    * 4
                    * global_key_length
                    * block.attn.num_key_value_heads
                    * block.attn.head_dim
                )
                score_bytes += 2 * kv_bytes
                if (
                    block.attn.num_query_heads
                    != block.attn.num_key_value_heads
                ):
                    # MATH GQA may expand both K and V to the query head count.
                    score_bytes += (
                        2
                        * 4
                        * global_key_length
                        * block.attn.num_query_heads
                        * block.attn.head_dim
                    )
            memory_limit = chunk_memory_limit(query.device)
            score_limit = score_bytes * batch_chunk_size
            if (
                memory_limit
                <= (projection_bytes + score_bytes) * batch_chunk_size
            ):
                limit = memory_limit // max(projection_bytes + score_bytes, 1)
            else:
                limit = (memory_limit - score_limit) // max(
                    projection_bytes, 1
                )
            projection_batch_size = min(projection_batch_size, max(limit, 1))
        if (
            batch_size > 1
            and dist.is_initialized()
            and dist.get_world_size(group) > 1
        ):
            limit = torch.tensor(
                projection_batch_size, device=query.device, dtype=torch.int64
            )
            dist.all_reduce(limit, op=dist.ReduceOp.MIN, group=group)
            projection_batch_size = int(limit.item())
    # Preserve the cache's original batch shape when queries broadcast it.
    cache_batch_shape = (
        key_value.key.size()[:-3]
        if isinstance(key_value, KVCacheEntry)
        else query.shape[:-2]
        if key_value is None
        else key_value.shape[:-2]
    )
    policy = _ShardedAttentionCall(
        attn=block.attn,
        group=group,
        global_key_length=global_key_length,
        replicated_query=replicated_query,
        uniform_shards=uniform_shards,
        query_chunk_size=query_chunk_size,
        key_chunk_size=key_chunk_size,
        batch_chunk_size=batch_chunk_size,
    )
    if batch_size <= projection_batch_size or (
        return_key_value and batch_shape != cache_batch_shape
    ):
        return _transformer_block_forward(
            block,
            query,
            key_value,
            query_positions=query_positions,
            key_positions=key_positions,
            seqused_key_value=seqused_key_value,
            policy=policy,
            return_key_value=return_key_value,
        )
    flat_output: Tensor | None = None
    flat_key: Tensor | None = None
    flat_value: Tensor | None = None
    for start in range(0, batch_size, projection_batch_size):
        end = min(start + projection_batch_size, batch_size)
        result = _transformer_block_forward(
            block,
            query=_chunk(query, batch_shape, 2, start, end),
            key_value=_chunk(key_value, batch_shape, 2, start, end),
            query_positions=(
                query_positions
                if query_positions is None or query_positions.dim() == 1
                else _chunk(query_positions, batch_shape, 1, start, end)
            ),
            key_positions=(
                key_positions
                if key_positions is None or key_positions.dim() == 1
                else _chunk(key_positions, batch_shape, 1, start, end)
            ),
            seqused_key_value=_chunk(
                seqused_key_value, batch_shape, 0, start, end
            ),
            policy=policy,
            return_key_value=return_key_value,
        )
        if isinstance(result, tuple):
            chunk, cache = result
            key, value = cast(Tensor, cache.key), cast(Tensor, cache.value)
            if flat_key is None:
                flat_key = key.new_empty(batch_size, *key.shape[-3:])
                flat_value = value.new_empty(batch_size, *value.shape[-3:])
            flat_key[start:end] = key
            assert flat_value is not None
            flat_value[start:end] = value
            del cache
        else:
            chunk = result
        if flat_output is None:
            flat_output = chunk.new_empty(batch_size, *chunk.shape[-2:])
        flat_output[start:end] = chunk
        del chunk, result
    assert flat_output is not None
    output = flat_output.reshape(*batch_shape, *flat_output.shape[-2:])
    if return_key_value:
        assert flat_key is not None
        assert flat_value is not None
        return output, KVCacheEntry(
            flat_key.reshape(*batch_shape, *flat_key.shape[-3:]),
            flat_value.reshape(*batch_shape, *flat_value.shape[-3:]),
        )
    return output


@dataclass(frozen=True)
class _ShardedAttentionCall:
    attn: Attention
    group: ProcessGroup | None
    global_key_length: int
    replicated_query: bool = False
    uniform_shards: bool = False
    query_chunk_size: int = 128
    key_chunk_size: int = 256
    batch_chunk_size: int = 16

    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        seqused_key_value: Tensor | None,
        attn_mask: Tensor | None,
        is_causal: bool,
        return_key_value: bool | Literal["temporary"],
    ) -> tuple[Tensor, KVCacheEntry | None]:
        if attn_mask is not None or is_causal:
            raise ValueError(
                "Sharded attention requires global prefix lengths"
            )
        if self.attn.query_scaling is not None:
            key_len = (
                self.global_key_length
                if seqused_key_value is None
                else seqused_key_value.unsqueeze(-1)
            )
            query = self.attn.query_scaling(query, key_len=key_len)
        out = sharded_attention(
            query=query,
            key=key,
            value=value,
            group=self.group,
            scale=self.attn.sdpa.scale,
            seqused_key_value=seqused_key_value,
            replicated_query=self.replicated_query,
            uniform_shards=self.uniform_shards,
            query_chunk_size=self.query_chunk_size,
            key_chunk_size=self.key_chunk_size,
            batch_chunk_size=self.batch_chunk_size,
        )
        entry = (
            KVCacheEntry(key.to(value.dtype).contiguous(), value.contiguous())
            if return_key_value
            else None
        )
        return out, entry


@torch.inference_mode()
def _transformer_block_forward(
    block: TransformerBlock,
    query: Tensor,
    key_value: Tensor | KVCacheEntry | None,
    *,
    policy: _ShardedAttentionCall,
    query_positions: Tensor | None,
    key_positions: Tensor | None,
    return_key_value: bool,
    seqused_key_value: Tensor | None,
) -> Tensor | tuple[Tensor, KVCacheEntry]:
    return TransformerBlock._forward(
        self=block,
        query=query,
        key_value=key_value,
        query_pos=query_positions,
        key_pos=key_positions,
        seqused_key_value=seqused_key_value,
        return_key_value=return_key_value,
        attention=partial(
            Attention._forward,
            block.attn,
            _attention=policy,
            _query_norm=block.query_norm,
            _key_value_norm=block.key_value_norm,
        ),
    )


@overload
def _chunk(
    tensor: Tensor,
    batch_shape: torch.Size,
    trailing_dims: int,
    start: int,
    end: int,
) -> Tensor: ...


@overload
def _chunk(
    tensor: KVCacheEntry,
    batch_shape: torch.Size,
    trailing_dims: int,
    start: int,
    end: int,
) -> KVCacheEntry: ...


@overload
def _chunk(
    tensor: None,
    batch_shape: torch.Size,
    trailing_dims: int,
    start: int,
    end: int,
) -> None: ...


def _chunk(
    tensor: Tensor | KVCacheEntry | None,
    batch_shape: torch.Size,
    trailing_dims: int,
    start: int,
    end: int,
) -> Tensor | KVCacheEntry | None:

    if tensor is None:
        return None

    if isinstance(tensor, KVCacheEntry):
        return KVCacheEntry(
            key=_chunk(cast(Tensor, tensor.key), batch_shape, 3, start, end),
            value=_chunk(
                cast(Tensor, tensor.value), batch_shape, 3, start, end
            ),
        )

    trailing_shape = tensor.size()[-trailing_dims:] if trailing_dims else ()
    tensor = tensor.expand(batch_shape + trailing_shape)
    if len(batch_shape) == 1:
        return tensor[start:end]

    flat_index = torch.arange(start, end, device=tensor.device)
    batch_indices: list[Tensor] = []
    for size in reversed(batch_shape):
        batch_indices.append(flat_index % size)
        flat_index = flat_index // size
    return tensor[tuple(reversed(batch_indices))]
