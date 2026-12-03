# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention modules for structured tensor models."""

import math
from typing import Any, Literal, NamedTuple, overload

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear

from sdm._memory import chunk_memory_limit
from sdm.cache import (
    KVCacheDType,
    KVCacheEntry,
    QuantizedTensor,
    Unquantized,
    _fp8_scale,
)
from sdm.nn import QueryScaling
from sdm.nn.attention_backend import (
    AttentionBackend,
    TorchAttentionBackend,
    _output_dtype,
)


class AttentionState(NamedTuple):
    r"""Attention over a subset of keys, merged as in the online softmax of
    the `"Online Normalizer Calculation for Softmax"
    <https://arxiv.org/abs/1805.02867>`_ paper.

    :meth:`merge` combines the states of disjoint key subsets into the state
    of their union, so attention over many keys can be computed one chunk of
    keys at a time.

    Args:
        out: The attention output over the keys with shape ``[..., Q, H, C]``
            and :external+torch:ref:`torch.float32 <dtype-doc>` dtype.
        lse: The log-sum-exp of the scaled attention logits over the keys
            with shape ``[..., Q, H]`` and
            :external+torch:ref:`torch.float32 <dtype-doc>` dtype.
            It is ``-inf`` without keys, where ``out`` is zero.
    """  # noqa: D205

    out: Tensor
    lse: Tensor

    def merge(self, other: "AttentionState") -> "AttentionState":
        r"""Returns the state of attention over the keys of both states.

        Merging is, up to rounding, commutative and associative. Merging
        with a state over no keys returns the other state.

        Args:
            other: The state over a disjoint set of keys with the same shape.
        """
        lse = self.lse.logaddexp(other.lse)  # [..., Q, H]
        # Rows without keys in either state get zero weights instead of NaN:
        shift = lse.masked_fill(lse.isneginf(), 0.0)
        weight = (self.lse - shift).exp().unsqueeze(-1)  # [..., Q, H, 1]
        other_weight = (other.lse - shift).exp().unsqueeze(-1)
        out = self.out * weight  # [..., Q, H, C]
        out.addcmul_(other.out, other_weight)
        return AttentionState(out=out, lse=lse)


class SDPA(torch.nn.Module):
    r"""Scaled Dot-Product Attention (SDPA).

    This module wraps :func:`torch.nn.functional.scaled_dot_product_attention`
    and extends it by arbitrary batch dimensions, optional inference-time
    batch chunking, and padding support for key/value pairs.

    Args:
        num_query_heads: The number of query attention heads.
        num_key_value_heads: The number of key/value attention heads.
            Setting this below ``num_query_heads`` enables grouped-query
            attention (GQA); setting it to ``1`` enables multi-query attention
            (MQA). Must divide ``num_query_heads``. Defaults to
            ``num_query_heads`` (standard multi-head attention).
        scale: Scaling factor passed to
            :func:`torch.nn.functional.scaled_dot_product_attention`.
            ``None`` uses the default value of ``1 / sqrt(channels)``.
        dropout: Attention dropout probability.
        attention_backend: The attention backend, or its name: ``"torch"``
            (default), ``"fa3"`` for FlashAttention-3 on Hopper with FP16/BF16
            inputs, ``"fp8"`` for FP8 attention on keys and values quantized
            with one scale per head, ``"fp8_dynamic"`` for ``"fp8"`` with
            query scales computed per call, or ``"sage"`` for INT8/FP8
            attention on keys and values quantized as
            ``"int8_key_fp8_value"``.
    """

    def __init__(
        self,
        num_query_heads: int,
        num_key_value_heads: int | None = None,
        scale: float | None = None,
        dropout: float = 0.0,
        attention_backend: str | AttentionBackend = "torch",
    ) -> None:
        super().__init__()
        if num_key_value_heads is None:
            num_key_value_heads = num_query_heads
        if num_query_heads % num_key_value_heads != 0:
            raise ValueError(
                f"`num_query_heads` ({num_query_heads}) must be divisible by "
                f"`num_key_value_heads` ({num_key_value_heads})"
            )

        self.num_query_heads = num_query_heads
        self.num_key_value_heads = num_key_value_heads
        self.scale = scale
        self.dropout = dropout

        self.backend = (
            attention_backend
            if isinstance(attention_backend, AttentionBackend)
            else AttentionBackend.from_registry(attention_backend)
        )

    def forward(
        self,
        query: Tensor,  # [..., Q, Hq, C]
        key: Tensor | QuantizedTensor,  # [..., KV, Hkv, C]
        value: Tensor | QuantizedTensor,  # [..., KV, Hkv, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        *,
        is_causal: bool = False,
        query_scale: Tensor | None = None,  # [..., 1, Hq, 1]
    ) -> Tensor:  # [..., Q, Hq, C]
        r"""The forward pass.

        Args:
            query: The query tensor with shape ``[..., Q, Hq, C]``.
                ``Q`` is the query sequence length, ``Hq`` is the number of
                query attention heads (``num_query_heads``), and ``C`` is the
                channels per head.
            key: The key tensor with shape ``[..., KV, Hkv, C]``.
                ``KV`` is the key/value sequence length and ``Hkv`` is the
                number of key/value heads (``num_key_value_heads``).
            value: The value tensor with shape ``[..., KV, Hkv, C]``.
            seqused_key_value: Valid key/value lengths with shape ``[...]`` and
                :external+torch:ref:`torch.int32 <dtype-doc>` dtype.
            attn_mask: Attention mask with shape ``[..., Hq, Q, KV]``.
                For boolean masks, entries set to ``True`` participate in
                attention. Floating-point masks act as additive bias.
            is_causal: Apply an upper-left causal attention mask.
            query_scale: Scales with shape ``[..., 1, Hq, 1]`` for backends
                with ``use_query_scale`` set.

        Returns:
            Tensor with shape ``[..., Q, Hq, C]``.
        """
        if query.numel() == 0:
            return query

        if attn_mask is not None and seqused_key_value is not None:
            raise ValueError(
                "Cannot pass both `attn_mask` and `seqused_key_value`"
            )

        if (
            seqused_key_value is not None
            and seqused_key_value.dtype != torch.int32
        ):
            raise ValueError("`seqused_key_value` must have dtype torch.int32")

        batch_shapes = [query.size()[:-3], key.size()[:-3], value.size()[:-3]]
        if seqused_key_value is not None:
            batch_shapes.append(seqused_key_value.size())
        if attn_mask is not None:
            batch_shapes.append(attn_mask.size()[:-3])
        batch_shape = torch.broadcast_shapes(*batch_shapes)

        # Broadcast and flatten batch dimensions => [B, S, H, C].
        query_size = query.size()[-3:]
        key_size = key.size()[-3:]
        value_size = value.size()[-3:]

        # FlashAttention rejects empty batches before PyTorch 2.10.
        if key_size[0] == 0 or 0 in batch_shape:
            out = query.new_zeros(
                batch_shape + query_size[:-1] + value_size[-1:]
            )
            if torch.is_grad_enabled():
                assert isinstance(key, Tensor), "Quantization not supported"
                assert isinstance(value, Tensor), "Quantization not supported"
                # Summing an empty slice gives zero and keeps backward working.
                for tensor in (query, key, value, attn_mask):
                    if tensor is not None and tensor.requires_grad:
                        out = out + tensor[..., :0, :, :].sum()
            return out

        if (  # Softmax over a single key is one, so skip SDPA:
            key_size[0] == 1
            and not isinstance(value, QuantizedTensor)
            and (attn_mask is None or attn_mask.dtype == torch.bool)
            and seqused_key_value is None
            and not torch.is_grad_enabled()
            and (not self.training or self.dropout == 0.0)
        ):
            out = value
            if query_size[-2] != value_size[-2]:
                out = out.repeat_interleave(
                    query_size[-2] // value_size[-2],
                    dim=-2,
                )
            out = out.expand(batch_shape + query_size[:-1] + value_size[-1:])
            if attn_mask is not None:
                out = out.masked_fill(~attn_mask.transpose(-3, -2), 0.0)
            return out

        query = _flatten(query, batch_shape)
        key = _flatten(key, batch_shape)
        value = _flatten(value, batch_shape)
        if query_scale is not None:
            query_scale = _flatten(query_scale, batch_shape)
        if attn_mask is not None:
            attn_mask = attn_mask.expand(batch_shape + attn_mask.size()[-3:])
            attn_mask = attn_mask.reshape(-1, *attn_mask.size()[-3:])
        if seqused_key_value is not None:
            seqused_key_value = seqused_key_value.expand(batch_shape).reshape(
                -1
            )

        kwargs: dict[str, Any] = {
            "attn_mask": attn_mask,  # [B, Hq, Q, KV]
            "seqused_key_value": seqused_key_value,  # [B]
            "is_causal": is_causal,
            "dropout_p": self.dropout if self.training else 0.0,
            "scale": self.scale,
        }
        backend = self.backend
        if not backend.supports(query, key, value, **kwargs):
            dtype = _output_dtype(query)
            if isinstance(key, QuantizedTensor):
                key = key.dequantize(dtype)
            if isinstance(value, QuantizedTensor):
                value = value.dequantize(dtype)
            if not backend.supports(query, key, value, **kwargs):
                raise RuntimeError(
                    f"{type(backend).__name__} does not support "
                    "this SDPA call."
                )

        out = backend.forward(
            query=query,
            key=key,
            value=value,
            query_scale=query_scale,  # [B, 1, Hq, 1]
            **kwargs,
        )
        return out.view(batch_shape + out.size()[-3:])  # [..., Q, Hq, C]


class Attention(torch.nn.Module):
    r"""Multi-head attention layer with grouped-query attention support.

    This module owns the query, key, value, and output projections.
    It performs self-attention when ``key_value`` is omitted and
    cross-attention when ``key_value`` is given.

    Args:
        channels: The number of input and output channels.
        num_query_heads: The number of query attention heads.
            ``channels`` must be divisible by ``num_query_heads``.
        num_key_value_heads: The number of key/value attention heads.
            Setting this below ``num_query_heads`` enables grouped-query
            attention (GQA); setting it to ``1`` enables multi-query attention
            (MQA). Must divide ``num_query_heads``. Defaults to
            ``num_query_heads`` (standard multi-head attention).
        query_transform: Transformation applied to projected query heads before
            scaled dot-product attention.
        key_transform: Transformation applied to projected key heads before
            scaled dot-product attention.
        query_scaling: Query scaling module to scale projected query heads
            before scaled dot-product attention, *e.g.*, :class:`QASSMax`.
        gate: Multiplicative output gate computed from unprojected queries.
        scale: Scaling factor passed to
            :func:`torch.nn.functional.scaled_dot_product_attention`.
            ``None`` uses ``1 / sqrt(channels_per_head)``.
        dropout: Attention dropout probability.
        bias: If set to ``False``, the module will not learn an additive bias.
        attention_backend: The attention backend of :class:`SDPA`, or its name.
        device: The device.
        dtype: The dtype.
    """

    def __init__(
        self,
        channels: int,
        num_query_heads: int,
        num_key_value_heads: int | None = None,
        query_transform: torch.nn.Module | None = None,
        key_transform: torch.nn.Module | None = None,
        query_scaling: QueryScaling | None = None,
        gate: torch.nn.Module | None = None,
        scale: float | None = None,
        dropout: float = 0.0,
        bias: bool = True,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if num_key_value_heads is None:
            num_key_value_heads = num_query_heads
        if channels % num_query_heads != 0:
            raise ValueError(
                f"`channels` ({channels}) must be divisible by "
                f"`num_query_heads` ({num_query_heads})"
            )

        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.num_query_heads = num_query_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = channels // num_query_heads
        # Query projection spans all channels; key/value span fewer heads.
        self.q_dim = num_query_heads * self.head_dim  # == channels
        self.kv_dim = num_key_value_heads * self.head_dim

        self.qkv_lin = Linear(
            channels, self.q_dim + 2 * self.kv_dim, bias=bias, **factory_kwargs
        )
        self.query_transform = query_transform
        self.key_transform = key_transform
        self.query_scaling = query_scaling
        self.sdpa = SDPA(
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            scale=scale,
            dropout=dropout,
            attention_backend=attention_backend,
        )
        self.gate = gate
        self.out_lin = Linear(channels, channels, bias=bias, **factory_kwargs)

        torch.nn.init.zeros_(self.out_lin.weight)
        if self.out_lin.bias is not None:
            torch.nn.init.zeros_(self.out_lin.bias)

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[False] = False,
        kv_cache_dtype: KVCacheDType | None = None,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[True],
        kv_cache_dtype: KVCacheDType | None = None,
    ) -> tuple[Tensor, KVCacheEntry]: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool,
        kv_cache_dtype: KVCacheDType | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]: ...

    def forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool = False,
        kv_cache_dtype: KVCacheDType | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:  # [..., Q, C]
        r"""The forward pass.

        Args:
            query: The query tensor with shape ``[..., Q, C]``.
                ``Q`` is the query sequence length, ``C`` is the number of
                channels.
            key_value: The key/value tensor with shape ``[..., KV, C]`` or
                precomputed key/value projections as a
                :class:`~sdm.cache.KVCacheEntry`.
                ``KV`` is the key/value sequence length.
                If omitted, ``query`` is used for self-attention.
            seqused_key_value: Valid key/value lengths with shape ``[...]`` and
                :external+torch:ref:`torch.int32 <dtype-doc>` dtype.
            attn_mask: Attention mask with shape ``[..., Hq, Q, KV]``.
                ``Hq`` is the number of query heads.
                For boolean masks, entries set to ``True`` participate in
                attention. Floating-point masks act as additive bias.
            query_pos: Query positions with shape ``[..., Q]`` passed to
                ``query_transform``.
            key_pos: Key positions with shape ``[..., KV]`` passed to
                ``key_transform``.
            is_causal: Apply an upper-left causal attention mask.
            return_key_value: Whether to return the key and value projections
                alongside the attention output. A
                :class:`~sdm.cache.KVCacheEntry` ``key_value`` is returned as
                is.
            kv_cache_dtype: The storage dtype of the computed key and value
                projections. Attention uses the stored values, as when
                replaying them.

        Returns:
            Tensor with shape ``[..., Q, C]`` when ``return_key_value`` is
            ``False``.
            Otherwise, a tuple of the output tensor and a
            :class:`~sdm.cache.KVCacheEntry`.
        """
        gate = self.gate(query) if self.gate is not None else None

        if key_value is None and key_pos is None:
            key_pos = query_pos

        if isinstance(key_value, KVCacheEntry):
            query = self._project_query(query)
            for tensor in (key_value.key, key_value.value):
                if isinstance(tensor, Tensor) and tensor.dtype != query.dtype:
                    raise ValueError(
                        f"Key/value projections were cached under dtype "
                        f"'{tensor.dtype}' but the query has dtype "
                        f"'{query.dtype}'"
                    )
        elif key_value is None:
            query, key, value = self.qkv_lin(query).split(
                [self.q_dim, self.kv_dim, self.kv_dim], dim=-1
            )
        else:
            query = self._project_query(query)
            key, value = self._project_key_value(key_value)

        # [..., S, C] -> [..., S, H, C // H], with separate query/kv heads.
        query = self._transform_query(query, query_pos=query_pos)
        if not isinstance(key_value, KVCacheEntry):
            key = key.unflatten(-1, [self.num_key_value_heads, self.head_dim])
            value = value.unflatten(
                -1, [self.num_key_value_heads, self.head_dim]
            )

        if (
            not isinstance(key_value, KVCacheEntry)
            and self.key_transform is not None
        ):
            if key_pos is None:
                key = self.key_transform(key)
            else:
                key = self.key_transform(key, pos=key_pos)

        if isinstance(key_value, KVCacheEntry):
            entry = key_value
        elif return_key_value:
            # CUDA autocast runs RMSNorm in fp32, so cast explicitly before
            # caching: https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/autocast_mode.h#L875
            entry = KVCacheEntry(key=key.to(value.dtype), value=value)
            entry = (kv_cache_dtype or Unquantized()).quantize(entry)
        else:
            entry = KVCacheEntry(key=key, value=value)
        key, value = entry.key, entry.value

        if self.query_scaling is not None:
            if attn_mask is not None and attn_mask.dtype != torch.bool:
                raise ValueError(
                    "Query scaling requires boolean attention mask"
                )
            if attn_mask is not None and attn_mask.size(-3) != 1:
                raise ValueError(
                    "Per-head `attn_mask` is not supported with query scaling"
                )
            if seqused_key_value is not None:
                key_len = seqused_key_value.unsqueeze(-1)
            elif attn_mask is not None and attn_mask.size(-1) > 1:
                key_len = attn_mask.sum(dim=-1).squeeze(-2)
            else:
                key_len = key.size(-3)
            query = self.query_scaling(query, key_len=key_len)

        # TODO: Take the scale from the context rows only once forward
        # quantizes keys and values in one call with the test rows.
        if (
            isinstance(key, QuantizedTensor)
            and not isinstance(key_value, KVCacheEntry)
            and self.sdpa.backend.use_query_scale
            and query.size()[:-3] == key.size()[:-3]
            and query.numel() > 0
        ):
            entry = entry._replace(
                query_scale=_fp8_scale(query, dim=(-3, -1)).float()
            )

        out = self.sdpa(
            query=query,  # [..., Q, Hq, C // Hq]
            key=key,  # [..., KV, Hkv, C // Hq]
            value=value,  # [..., KV, Hkv, C // Hq]
            seqused_key_value=seqused_key_value,  # [...]
            attn_mask=attn_mask,  # [..., Hq, Q, KV]
            is_causal=is_causal,
            query_scale=entry.query_scale,  # [..., 1, Hq, 1]
        )  # [..., Q, Hq, C // Hq]

        out = self._project_out(out, gate=gate)  # [..., Q, C]
        if return_key_value:
            return out, entry
        return out

    def partial(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor,  # [..., KV, C]
        state: AttentionState | None = None,  # [..., Q, Hq, C // Hq]
        *,
        key_len: int | Tensor,  # [..., 1] or [..., Q] or scalar
        query_pos: Tensor | None = None,  # [..., Q]
        key_pos: Tensor | None = None,  # [..., KV]
    ) -> AttentionState:  # [..., Q, Hq, C // Hq]
        r"""Attends from ``query`` to one chunk of keys and merges the result
        into ``state``.

        Folding this method over the chunks of a key/value sequence and
        passing the final state to :meth:`finish` gives the output of
        :meth:`forward` over the whole sequence, so long sequences can be
        attended to one chunk at a time.
        Every query attends to every key, without masks, padding, causal
        masking or attention dropout.

        Args:
            query: The query tensor with shape ``[..., Q, C]``.
                ``Q`` is the query sequence length, ``C`` is the number of
                channels.
            key_value: One chunk of the key/value tensor with shape
                ``[..., KV, C]``.
                ``KV`` is the number of key/value elements in the chunk.
            state: The :class:`AttentionState` over the previous chunks.
                ``None`` starts from no keys.
            key_len: The number of keys over all chunks, which
                ``query_scaling`` scales the query for. An ``int`` or a
                tensor with shape ``[..., 1]`` or ``[..., Q]``.
            query_pos: Query positions with shape ``[..., Q]`` passed to
                ``query_transform``.
            key_pos: Positions of this chunk's keys with shape ``[..., KV]``
                passed to ``key_transform``.

        Returns:
            The :class:`AttentionState` over the keys of ``state`` and
            ``key_value``, with output shape ``[..., Q, Hq, C // Hq]``, where
            ``Hq`` is the number of query heads.
        """  # noqa: D205
        query = self._scaled_query(query, key_len=key_len, query_pos=query_pos)
        key, value = self._project_key_value(key_value)

        # [..., KV, C] -> [..., KV, Hkv, C // Hq]
        key = key.unflatten(-1, [self.num_key_value_heads, self.head_dim])
        value = value.unflatten(-1, [self.num_key_value_heads, self.head_dim])
        if self.key_transform is not None:
            if key_pos is None:
                key = self.key_transform(key)
            else:
                key = self.key_transform(key, pos=key_pos)

        chunk_state = _sdpa_with_lse(
            query=query,  # [..., Q, Hq, C // Hq]
            key=key,  # [..., KV, Hkv, C // Hq]
            value=value,  # [..., KV, Hkv, C // Hq]
            backend=self.sdpa.backend,
            scale=self.sdpa.scale,
        )  # [..., Q, Hq, C // Hq]
        return chunk_state if state is None else state.merge(chunk_state)

    def finish(
        self,
        query: Tensor,  # [..., Q, C]
        state: AttentionState,  # [..., Q, Hq, C // Hq]
    ) -> Tensor:  # [..., Q, C]
        r"""Returns the attention output from an :class:`AttentionState`
        built by :meth:`partial`.

        Args:
            query: The query tensor with shape ``[..., Q, C]`` passed to
                :meth:`partial`.
            state: The :class:`AttentionState` over all keys, with output
                shape ``[..., Q, Hq, C // Hq]``.

        Returns:
            Tensor with shape ``[..., Q, C]``.
        """  # noqa: D205
        gate = self.gate(query) if self.gate is not None else None
        out = state.out.to(_output_dtype(query))  # [..., Q, Hq, C // Hq]
        return self._project_out(out, gate=gate)  # [..., Q, C]

    def _project_key_value(
        self,
        key_value: Tensor,  # [..., KV, C]
    ) -> tuple[Tensor, Tensor]:  # [..., KV, Hkv * C // Hq] each
        bias = self.qkv_lin.bias
        key, value = F.linear(
            key_value,
            weight=self.qkv_lin.weight[self.q_dim :],
            bias=None if bias is None else bias[self.q_dim :],
        ).chunk(2, dim=-1)
        return key, value

    def _project_out(
        self,
        out: Tensor,  # [..., Q, Hq, C // Hq]
        gate: Tensor | None,  # [..., Q, C]
    ) -> Tensor:  # [..., Q, C]
        out = out.flatten(-2, -1)  # [..., Q, C]
        if gate is not None:
            out = out * gate
        return self.out_lin(out)

    def _query_scale(
        self,
        query: Tensor,  # [..., Q, C]
        key_len: Tensor | int,
    ) -> Tensor:  # [..., 1, Hq, 1]
        query = self._scaled_query(query, key_len=key_len)
        return _fp8_scale(query, dim=(-3, -1)).float()

    def _scaled_query(
        self,
        query: Tensor,  # [..., Q, C]
        key_len: Tensor | int,
        query_pos: Tensor | None = None,  # [..., Q]
    ) -> Tensor:  # [..., Q, Hq, C // Hq]
        # The query heads that attend to `key_len` keys.
        query = self._project_query(query)
        query = self._transform_query(query, query_pos=query_pos)
        if self.query_scaling is not None:
            query = self.query_scaling(query, key_len=key_len)
        return query

    def _project_query(self, query: Tensor) -> Tensor:  # [..., Q, C]
        return F.linear(
            query,
            weight=self.qkv_lin.weight[: self.q_dim],
            bias=self.qkv_lin.bias[: self.q_dim]
            if self.qkv_lin.bias is not None
            else None,
        )

    def _transform_query(
        self,
        query: Tensor,  # [..., Q, C]
        query_pos: Tensor | None,
    ) -> Tensor:  # [..., Q, Hq, C // Hq]
        query = query.unflatten(-1, [self.num_query_heads, self.head_dim])
        if self.query_transform is None:
            return query
        if query_pos is None:
            return self.query_transform(query)
        return self.query_transform(query, pos=query_pos)


class TransformerBlock(torch.nn.Module):
    r"""Transformer block with normalization and feedforward residual modules.

    Args:
        channels: The number of input and output channels.
        num_query_heads: The number of query attention heads.
        mlp: Feedforward module applied to each token after the attention
            residual.
        num_key_value_heads: The number of key/value attention heads.
            Defaults to ``num_query_heads`` (standard multi-head attention).
        query_norm: Normalization applied to query inputs before attention.
        key_value_norm: Normalization applied to key/value inputs before
            attention.
        post_attn_norm: Normalization applied to the attention output before
            its residual addition.
        query_transform: Transformation applied to projected query heads before
            scaled dot-product attention.
        key_transform: Transformation applied to projected key heads before
            scaled dot-product attention.
        query_scaling: Query scaling module to scale projected query heads
            before scaled dot-product attention, *e.g.*, :class:`QASSMax`.
        gate: Multiplicative output gate computed from unprojected queries.
        scale: Scaling factor passed to
            :func:`torch.nn.functional.scaled_dot_product_attention`.
            ``None`` uses ``1 / sqrt(channels_per_head)``.
        dropout: Attention dropout probability.
        bias: If set to ``False``, the module will not learn an additive bias.
        attention_backend: The attention backend of :class:`SDPA`, or its name.
        device: The device.
        dtype: The dtype.
    """

    def __init__(
        self,
        channels: int,
        num_query_heads: int,
        mlp: torch.nn.Module | None,
        num_key_value_heads: int | None = None,
        query_norm: torch.nn.Module | None = None,
        key_value_norm: torch.nn.Module | None = None,
        post_attn_norm: torch.nn.Module | None = None,
        query_transform: torch.nn.Module | None = None,
        key_transform: torch.nn.Module | None = None,
        query_scaling: QueryScaling | None = None,
        gate: torch.nn.Module | None = None,
        scale: float | None = None,
        dropout: float = 0.0,
        bias: bool = True,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.mlp = mlp
        self.query_norm = query_norm
        self.key_value_norm = key_value_norm
        self.post_attn_norm = post_attn_norm

        self.attn = Attention(
            channels=channels,
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            query_transform=query_transform,
            key_transform=key_transform,
            query_scaling=query_scaling,
            gate=gate,
            scale=scale,
            dropout=dropout,
            bias=bias,
            attention_backend=attention_backend,
            **factory_kwargs,
        )

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[False] = False,
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[True],
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> tuple[Tensor, KVCacheEntry]: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool,
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]: ...

    def forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool = False,
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:  # [..., Q, C]
        r"""The forward pass.

        Args:
            query: The query tensor with shape ``[..., Q, C]``.
                ``Q`` is the query sequence length, ``C`` is the number of
                channels.
            key_value: The key/value tensor with shape ``[..., KV, C]`` or
                precomputed key/value projections as a
                :class:`~sdm.cache.KVCacheEntry`.
                ``KV`` is the key/value sequence length.
                If omitted, ``query`` is used for self-attention.
            seqused_key_value: Valid key/value lengths with shape ``[...]`` and
                :external+torch:ref:`torch.int32 <dtype-doc>` dtype.
            attn_mask: Attention mask with shape ``[..., Hq, Q, KV]``.
                ``Hq`` is the number of query heads.
                For boolean masks, entries set to ``True`` participate in
                attention. Floating-point masks act as additive bias.
            query_pos: Query positions with shape ``[..., Q]`` passed to
                ``query_transform``.
            key_pos: Key positions with shape ``[..., KV]`` passed to
                ``key_transform``.
            is_causal: Apply an upper-left causal attention mask.
            return_key_value: Whether to return the computed key and value
                projections alongside the block output.
            kv_cache_dtype: The storage dtype of the returned key and value
                projections. Attention uses the stored values, as when
                replaying them.
            batch_size_limit: Maximum number of batch elements processed at
                once. Only an integer limit applies in compiled code, which
                would otherwise recompile when the number of chunks changes.
            out: The output tensor.

        Returns:
            Tensor with shape ``[..., Q, C]`` when ``return_key_value`` is
            ``False``.
            Otherwise, a tuple of the output tensor and a
            :class:`~sdm.cache.KVCacheEntry`.
        """
        if isinstance(key_value, KVCacheEntry):
            key_pos = None

        if out is not None and torch.is_grad_enabled():
            raise RuntimeError(
                "'out' is only supported when gradients are disabled"
            )
        if return_key_value and isinstance(key_value, KVCacheEntry):
            raise ValueError(
                "'return_key_value=True' is not supported when 'key_value' is "
                "already cached"
            )

        if torch.is_grad_enabled() or (
            not isinstance(batch_size_limit, int)
            and torch.compiler.is_dynamo_compiling()
        ):
            return self._forward(
                query=query,
                key_value=key_value,
                seqused_key_value=seqused_key_value,
                attn_mask=attn_mask,
                query_pos=query_pos,
                key_pos=key_pos,
                is_causal=is_causal,
                return_key_value=return_key_value,
                kv_cache_dtype=kv_cache_dtype,
                out=out,
            )

        key_value_length: int | None = None
        if isinstance(key_value, Tensor):
            key_value_length = key_value.size(-2)
        elif isinstance(key_value, KVCacheEntry):
            key_value_length = key_value.key.size(-3)
        batch_size_limit = self._batch_size_limit(
            batch_size_limit,
            query=query,
            key_value_length=key_value_length,
        )

        batch_shape = _batch_shape(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            attn_mask=attn_mask,
            query_pos=query_pos,
            key_pos=key_pos,
        )
        batch_size = math.prod(batch_shape)
        batch_size_limit = batch_size_limit or batch_size

        disable_chunking = False
        if batch_size <= batch_size_limit or query.size(-2) == 0:
            disable_chunking = True
        if return_key_value:
            assert not isinstance(key_value, KVCacheEntry)
            if batch_shape != (
                query.size()[:-2]
                if key_value is None
                else key_value.size()[:-2]
            ):
                disable_chunking = True

        if disable_chunking:
            return self._forward(
                query=query,
                key_value=key_value,
                seqused_key_value=seqused_key_value,
                attn_mask=attn_mask,
                query_pos=query_pos,
                key_pos=key_pos,
                is_causal=is_causal,
                return_key_value=return_key_value,
                kv_cache_dtype=kv_cache_dtype,
                out=out,
            )

        flat_out: Tensor | None = None
        flat_kv: KVCacheEntry | None = None

        if out is not None and (out.dim() <= 3 or out.is_contiguous()):
            flat_out = out.view(batch_size, *query.size()[-2:])

        for start in range(0, batch_size, batch_size_limit):
            end = min(start + batch_size_limit, batch_size)

            result = self._forward(
                query=_chunk(query, batch_shape, 2, start, end),
                key_value=_chunk(key_value, batch_shape, 2, start, end),
                seqused_key_value=_chunk(
                    seqused_key_value,
                    batch_shape,
                    trailing_dims=0,
                    start=start,
                    end=end,
                ),
                attn_mask=_chunk(attn_mask, batch_shape, 3, start, end),
                query_pos=_chunk(query_pos, batch_shape, 1, start, end),
                key_pos=_chunk(key_pos, batch_shape, 1, start, end),
                is_causal=is_causal,
                return_key_value=return_key_value,
                kv_cache_dtype=kv_cache_dtype,
                out=flat_out[start:end] if flat_out is not None else None,
            )

            if isinstance(result, tuple):
                chunk, chunk_kv = result

                if flat_kv is None:
                    flat_kv = chunk_kv._apply_tensor(
                        lambda t: _new_like(t, batch_size)
                    )
                for flat, kv in zip(
                    flat_kv._tensors(), chunk_kv._tensors(), strict=True
                ):
                    flat[start:end] = kv

                del chunk_kv

            else:
                chunk = result

            if flat_out is None and out is not None:
                flat_index = torch.arange(start, end, device=out.device)
                batch_indices: list[Tensor] = []
                for size in reversed(batch_shape):
                    batch_indices.append(flat_index % size)
                    flat_index = flat_index // size
                out[tuple(reversed(batch_indices))] = chunk.to(out.dtype)
            elif flat_out is None:
                flat_out = chunk.new_empty((batch_size, *query.size()[-2:]))
                flat_out[start:end] = chunk

            del chunk, result

        if out is None:
            assert flat_out is not None
            out = flat_out.view(*batch_shape, *query.size()[-2:])

        if not return_key_value:
            return out

        assert flat_kv is not None
        return out, flat_kv._apply_tensor(
            lambda t: t.view(*batch_shape, *t.size()[-3:])
        )

    def _forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool = False,
        kv_cache_dtype: KVCacheDType | None = None,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:  # [..., Q, C]

        if key_value is None and key_pos is None:
            key_pos = query_pos

        if self.key_value_norm is None:
            pass
        elif key_value is None and self.key_value_norm is not self.query_norm:
            key_value = self.key_value_norm(query)
        elif isinstance(key_value, Tensor):
            key_value = self.key_value_norm(key_value)

        result = self.attn(
            query=query if self.query_norm is None else self.query_norm(query),
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            attn_mask=attn_mask,
            query_pos=query_pos,
            key_pos=key_pos,
            is_causal=is_causal,
            return_key_value=return_key_value,
            kv_cache_dtype=kv_cache_dtype,
        )
        del key_value

        if return_key_value:
            attn_out, kv = result
        else:
            attn_out = result

        out = self._residual(query, attn_out=attn_out, out=out)
        return (out, kv) if return_key_value else out

    def partial(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor,  # [..., KV, C]
        state: AttentionState | None = None,  # [..., Q, Hq, C // Hq]
        *,
        key_len: int | Tensor,  # [..., 1] or [..., Q] or scalar
        query_pos: Tensor | None = None,  # [..., Q]
        key_pos: Tensor | None = None,  # [..., KV]
        batch_size_limit: int | Literal["auto"] | None = None,
    ) -> AttentionState:  # [..., Q, Hq, C // Hq]
        r"""Attends from ``query`` to one chunk of keys and merges the result
        into ``state``.

        Folding this method over the chunks of a key/value sequence and
        passing the final state to :meth:`finish` gives the output of
        :meth:`forward` over the whole sequence, so long sequences can be
        attended to one chunk at a time.
        See :meth:`Attention.partial` for the supported attention.

        Args:
            query: The query tensor with shape ``[..., Q, C]``.
                ``Q`` is the query sequence length, ``C`` is the number of
                channels.
            key_value: One chunk of the key/value tensor with shape
                ``[..., KV, C]``.
                ``KV`` is the number of key/value elements in the chunk.
            state: The :class:`AttentionState` over the previous chunks.
                ``None`` starts from no keys.
            key_len: The number of keys over all chunks, which
                ``query_scaling`` scales the query for. An ``int`` or a
                tensor with shape ``[..., 1]`` or ``[..., Q]``.
            query_pos: Query positions with shape ``[..., Q]`` passed to
                ``query_transform``.
            key_pos: Positions of this chunk's keys with shape ``[..., KV]``
                passed to ``key_transform``.
            batch_size_limit: Maximum number of batch elements processed at
                once. Only an integer limit applies in compiled code.

        Returns:
            The :class:`AttentionState` over the keys of ``state`` and
            ``key_value``, with output shape ``[..., Q, Hq, C // Hq]``, where
            ``Hq`` is the number of query heads.
        """  # noqa: D205
        if torch.is_grad_enabled() or (
            not isinstance(batch_size_limit, int)
            and torch.compiler.is_dynamo_compiling()
        ):
            return self._partial(
                query,
                key_value,
                state,
                key_len=key_len,
                query_pos=query_pos,
                key_pos=key_pos,
            )

        batch_size_limit = self._batch_size_limit(
            batch_size_limit,
            query=query,
            key_value_length=key_value.size(-2),
        )
        batch_shapes = [query.size()[:-2], key_value.size()[:-2]]
        if state is not None:
            batch_shapes.append(state.lse.size()[:-2])
        for tensor in (key_len, query_pos, key_pos):
            if isinstance(tensor, Tensor):
                batch_shapes.append(tensor.size()[:-1])
        batch_shape = torch.broadcast_shapes(*batch_shapes)
        batch_size = math.prod(batch_shape)
        batch_size_limit = batch_size_limit or batch_size

        if batch_size <= batch_size_limit:
            return self._partial(
                query,
                key_value,
                state,
                key_len=key_len,
                query_pos=query_pos,
                key_pos=key_pos,
            )

        flat_state: AttentionState | None = None  # [B, Q, Hq, C // Hq]
        for start in range(0, batch_size, batch_size_limit):
            end = min(start + batch_size_limit, batch_size)

            chunk_state = self._partial(
                query=_chunk(query, batch_shape, 2, start, end),
                key_value=_chunk(key_value, batch_shape, 2, start, end),
                state=None
                if state is None
                else AttentionState(
                    out=_chunk(state.out, batch_shape, 3, start, end),
                    lse=_chunk(state.lse, batch_shape, 2, start, end),
                ),
                key_len=_chunk(key_len, batch_shape, 1, start, end)
                if isinstance(key_len, Tensor)
                else key_len,
                query_pos=_chunk(query_pos, batch_shape, 1, start, end),
                key_pos=_chunk(key_pos, batch_shape, 1, start, end),
            )

            if flat_state is None:
                flat_state = AttentionState._make(
                    t.new_empty(batch_size, *t.size()[1:]) for t in chunk_state
                )
            flat_state.out[start:end] = chunk_state.out
            flat_state.lse[start:end] = chunk_state.lse
            del chunk_state

        assert flat_state is not None
        return AttentionState._make(
            t.view(*batch_shape, *t.size()[1:]) for t in flat_state
        )

    def finish(
        self,
        query: Tensor,  # [..., Q, C]
        state: AttentionState,  # [..., Q, Hq, C // Hq]
        *,
        out: Tensor | None = None,
    ) -> Tensor:  # [..., Q, C]
        r"""Returns the block output from an :class:`AttentionState` built
        by :meth:`partial`.

        Args:
            query: The query tensor with shape ``[..., Q, C]`` passed to
                :meth:`partial`.
            state: The :class:`AttentionState` over all keys, with output
                shape ``[..., Q, Hq, C // Hq]``.
            out: The output tensor.

        Returns:
            Tensor with shape ``[..., Q, C]``.
        """  # noqa: D205
        attn_out = self.attn.finish(
            query=query if self.query_norm is None else self.query_norm(query),
            state=state,
        )
        return self._residual(query, attn_out=attn_out, out=out)

    def _partial(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor,  # [..., KV, C]
        state: AttentionState | None,  # [..., Q, Hq, C // Hq]
        *,
        key_len: int | Tensor,  # [..., 1] or [..., Q] or scalar
        query_pos: Tensor | None = None,  # [..., Q]
        key_pos: Tensor | None = None,  # [..., KV]
    ) -> AttentionState:  # [..., Q, Hq, C // Hq]
        if self.key_value_norm is not None:
            key_value = self.key_value_norm(key_value)
        return self.attn.partial(
            query=query if self.query_norm is None else self.query_norm(query),
            key_value=key_value,
            state=state,
            key_len=key_len,
            query_pos=query_pos,
            key_pos=key_pos,
        )

    def _residual(
        self,
        query: Tensor,  # [..., Q, C]
        attn_out: Tensor,  # [..., Q, C]
        out: Tensor | None,  # [..., Q, C]
    ) -> Tensor:  # [..., Q, C]
        # Adds the attention output to `query`, then the MLP output.
        if self.post_attn_norm is not None:
            attn_out = self.post_attn_norm(attn_out)

        if out is not None and torch.compiler.is_compiling():
            tmp = (attn_out + query).to(out.dtype)
            if self.mlp is not None:
                # On a 2-D tensor: with a dynamic size, Inductor copies the
                # hidden layer to view it as 2-D.
                tmp += self.mlp(tmp.flatten(0, -2)).view_as(tmp)
            out.copy_(tmp)
            return out

        tmp = torch.add(attn_out, query, out=out)
        if self.mlp is not None:
            tmp = torch.add(tmp, self.mlp(tmp), out=out)
        return tmp

    def _batch_size_limit(
        self,
        batch_size_limit: int | Literal["auto"] | None,
        query: Tensor,  # [..., Q, C]
        key_value_length: int | None,
    ) -> int | None:
        if batch_size_limit != "auto":
            return batch_size_limit
        return self.auto_batch_size_limit(
            device=query.device,
            element_size=_output_dtype(query).itemsize,
            query_length=query.size(-2),
            key_value_length=key_value_length,
        )

    def _query_scale(
        self,
        query: Tensor,  # [..., Q, C]
        key_len: Tensor | int,
    ) -> Tensor | None:  # [..., 1, Hq, 1]
        if not self.attn.sdpa.backend.use_query_scale:
            return None
        if self.query_norm is not None:
            query = self.query_norm(query)
        return self.attn._query_scale(query, key_len=key_len)

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        return 0

    def auto_batch_size_limit(
        self,
        device: torch.device,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        if device.type != "cuda":
            return 65_535
        bytes_per_example = self.peak_bytes_per_example(
            element_size=element_size,
            query_length=query_length,
            key_value_length=key_value_length,
        )
        limit = chunk_memory_limit(device) // max(bytes_per_example, 1)
        return max(limit, 1)


def _new_like(tensor: Tensor, batch_size: int) -> Tensor:
    if tensor.is_contiguous():
        return tensor.new_empty(batch_size, *tensor.size()[1:])
    # Keep the memory layout of quantized keys and values, zero padding
    # included.
    batch_stride = max(
        size * stride
        for size, stride in zip(tensor.size()[1:], tensor.stride()[1:])
    )
    return tensor.new_zeros(batch_size * batch_stride).as_strided(
        size=(batch_size, *tensor.size()[1:]),
        stride=(batch_stride, *tensor.stride()[1:]),
    )


def _flatten(tensor: Tensor | QuantizedTensor, batch_shape: torch.Size) -> Any:
    if isinstance(tensor, QuantizedTensor):
        return tensor._apply_tensor(lambda t: _flatten(t, batch_shape))
    size = tensor.size()[-3:]
    return tensor.expand(batch_shape + size).reshape(-1, *size)


def _sdpa_with_lse(
    query: Tensor,  # [..., Q, Hq, C]
    key: Tensor,  # [..., KV, Hkv, C]
    value: Tensor,  # [..., KV, Hkv, Cv]
    *,
    backend: AttentionBackend,
    scale: float | None,
) -> AttentionState:
    r"""Returns the state of attention from every query to all keys.

    It uses ``backend`` if it supports the call and the torch backend
    otherwise.
    """
    batch_shape = torch.broadcast_shapes(
        query.size()[:-3], key.size()[:-3], value.size()[:-3]
    )
    size = batch_shape + query.size()[-3:-1] + value.size()[-1:]
    if key.size(-3) == 0 or math.prod(size[:-1]) == 0:  # No keys.
        return AttentionState(
            out=query.new_zeros(size, dtype=torch.float32),
            lse=query.new_full(size[:-1], -math.inf, dtype=torch.float32),
        )

    query = _flatten(query, batch_shape)  # [B, Q, Hq, C]
    key = _flatten(key, batch_shape)  # [B, KV, Hkv, C]
    value = _flatten(value, batch_shape)  # [B, KV, Hkv, Cv]
    if not backend.supports_with_lse(query, key, value, scale=scale):
        backend = TorchAttentionBackend()
    out, lse = backend.forward_with_lse(query, key, value, scale=scale)
    return AttentionState(
        out=out.float().view(size),  # [..., Q, Hq, Cv]
        lse=lse.view(size[:-1]),  # [..., Q, Hq]
    )


def _batch_shape(
    query: Tensor,
    key_value: Tensor | KVCacheEntry | None,
    seqused_key_value: Tensor | None,
    attn_mask: Tensor | None,
    query_pos: Tensor | None,
    key_pos: Tensor | None,
) -> torch.Size:
    shapes = [query.size()[:-2]]
    if isinstance(key_value, Tensor):
        shapes.append(key_value.size()[:-2])
    elif isinstance(key_value, KVCacheEntry):
        shapes += [key_value.key.size()[:-3], key_value.value.size()[:-3]]
    if seqused_key_value is not None:
        shapes.append(seqused_key_value.size())
    if attn_mask is not None:
        shapes.append(attn_mask.size()[:-3])
    for pos in (query_pos, key_pos):
        if pos is not None:
            shapes.append(pos.size()[:-1])
    return torch.broadcast_shapes(*shapes)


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
        return tensor._apply_tensor(
            lambda t: _chunk(t, batch_shape, 3, start, end)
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
