# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention modules for structured tensor models."""

import itertools
import math
from typing import Any, Literal, overload

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear

from sdm._memory import chunk_memory_limit
from sdm.cache import (
    KVCacheEntry,
    QuantizedTensor,
    _fp8_scale,
)
from sdm.nn import QueryScaling
from sdm.nn.attention_backend import AttentionBackend, _output_dtype
from sdm.nn.rope import Rotation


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
            inputs, ``"fp8"`` or ``"fp8_query_scale"`` for FP8 attention
            on keys and values quantized with one scale per head, or
            ``"sage"`` for INT8/FP8 attention on keys and values quantized as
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

    @overload
    def forward(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        *,
        is_causal: bool = False,
        query_scale: Tensor | None = None,
        return_lse: Literal[False] = False,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        *,
        is_causal: bool = False,
        query_scale: Tensor | None = None,
        return_lse: Literal[True],
    ) -> tuple[Tensor, Tensor]: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        *,
        is_causal: bool = False,
        query_scale: Tensor | None = None,
        return_lse: bool,
    ) -> Tensor | tuple[Tensor, Tensor]: ...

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
        return_lse: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:  # [..., Q, Hq, C], [..., Q, Hq]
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
            return_lse: Whether to also return the log-sum-exp of the scaled
                attention logits over the keys.

        Returns:
            Tensor with shape ``[..., Q, Hq, C]``. With ``return_lse``, also
            the log-sum-exp with shape ``[..., Q, Hq]`` and
            :external+torch:ref:`torch.float32 <dtype-doc>` dtype, which is
            ``-inf`` for queries without keys.
        """
        if query.numel() == 0:
            if return_lse:
                return query.new_empty(
                    query.size()[:-1] + value.size()[-1:]
                ), query.new_full(
                    query.size()[:-1], -math.inf, dtype=torch.float32
                )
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
            if return_lse:
                return out, out.new_full(
                    out.size()[:-1], -math.inf, dtype=torch.float32
                )
            return out

        if (  # Softmax over a single key is one, so skip SDPA:
            key_size[0] == 1
            and not return_lse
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
            "return_lse": return_lse,
        }
        backend = self.backend
        if not backend.supports(query, key, value, **kwargs):
            device = query.device.type
            dtype = (
                torch.get_autocast_dtype(device)
                if torch.is_autocast_enabled(device)
                else query.dtype
            )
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
        if isinstance(out, tuple):
            out, lse = out
            return (
                out.view(batch_shape + out.size()[-3:]),  # [..., Q, Hq, C]
                lse.view(batch_shape + lse.size()[-2:]),  # [..., Q, Hq]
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
        query_head_norm: Normalization applied to each projected query head
            before ``query_transform``, *e.g.*, an :class:`~sdm.nn.RMSNorm`
            QK-norm that precedes rotary embeddings. Normalizations after
            rotary embeddings belong in ``query_transform``.
        key_head_norm: Normalization applied to each projected key head before
            ``key_transform``.
        query_transform: Transformation applied to projected query heads before
            scaled dot-product attention. It receives ``query_pos`` as ``pos``
            if given, *e.g.*, :class:`~sdm.nn.RotaryEmbedding`.
        key_transform: Transformation applied to projected key heads before
            scaled dot-product attention. It receives ``key_pos`` as ``pos``
            if given.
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
        query_head_norm: torch.nn.Module | None = None,
        key_head_norm: torch.nn.Module | None = None,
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
        self.query_head_norm = query_head_norm
        self.key_head_norm = key_head_norm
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
        query_pos: Tensor | Rotation | None = None,
        key_pos: Tensor | Rotation | None = None,
        key_len: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[False] = False,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | Rotation | None = None,
        key_pos: Tensor | Rotation | None = None,
        key_len: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[True, "temporary"],
    ) -> tuple[Tensor, KVCacheEntry]: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | Rotation | None = None,
        key_pos: Tensor | Rotation | None = None,
        key_len: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool | Literal["temporary"],
    ) -> Tensor | tuple[Tensor, KVCacheEntry]: ...

    def forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_pos: Tensor | Rotation | None = None,
        key_pos: Tensor | Rotation | None = None,
        key_len: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool | Literal["temporary"] = False,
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
            query_pos: Query positions with shape ``[..., Q]``, or a
                :class:`~sdm.nn.Rotation` with shape ``[..., Q, Hq or 1, R]``,
                passed to ``query_transform``, *e.g.*,
                :class:`~sdm.nn.RotaryEmbedding`.
            key_pos: Key positions with shape ``[..., KV]``, or a
                :class:`~sdm.nn.Rotation` with shape
                ``[..., KV, Hkv or 1, R]``, passed to ``key_transform``. If
                ``key_value`` is omitted, defaults to ``query_pos``. Ignored
                for cached keys.
            key_len: Key lengths passed to ``query_scaling`` with shape
                ``[..., Q]`` or ``[..., 1]``. Defaults to the number of
                attended keys.
            is_causal: Apply an upper-left causal attention mask.
            return_key_value: Whether to return the key and value projections
                alongside the attention output. ``True`` uses the backend's
                cache format. Use ``"temporary"`` for unquantized projections
                reused within the current call. An existing
                :class:`~sdm.cache.KVCacheEntry` is returned as is.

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
            key = _transform(
                key,
                norm=self.key_head_norm,
                transform=self.key_transform,
                pos=key_pos,
            )

        if isinstance(key_value, KVCacheEntry):
            entry = key_value
        elif return_key_value:
            # CUDA autocast runs RMSNorm in fp32, so cast explicitly before
            # caching: https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/autocast_mode.h#L875
            entry = KVCacheEntry(key=key.to(value.dtype), value=value)
            kv_cache_format = self.sdpa.backend.kv_cache_format
            if return_key_value is True and kv_cache_format is not None:
                entry = kv_cache_format.quantize(entry)
        else:
            entry = KVCacheEntry(key=key, value=value)
        key, value = entry.key, entry.value

        if self.query_scaling is not None:
            num_keys: Tensor | int
            if key_len is not None:
                num_keys = key_len
            elif attn_mask is not None and attn_mask.dtype != torch.bool:
                raise ValueError(
                    "Query scaling requires boolean attention mask"
                )
            elif attn_mask is not None and attn_mask.size(-3) != 1:
                raise ValueError(
                    "Per-head `attn_mask` is not supported with query scaling"
                )
            elif seqused_key_value is not None:
                num_keys = seqused_key_value.unsqueeze(-1)
            elif attn_mask is not None and attn_mask.size(-1) > 1:
                num_keys = attn_mask.sum(dim=-1).squeeze(-2)
            else:
                num_keys = key.size(-3)
            query = self.query_scaling(query, key_len=num_keys)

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

        out = self._output(out, gate)  # [..., Q, C]
        if return_key_value:
            return out, entry
        return out

    def partial(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor,  # [..., KV, C]
        *,
        key_len: int,
    ) -> tuple[Tensor, Tensor]:  # [..., Q, Hq, C // Hq], [..., Q, Hq]
        r""":meta private:"""  # noqa: D415
        query = self._scaled_query(query, key_len=key_len)
        key, value = self._project_key_value(key_value)
        key = key.unflatten(-1, [self.num_key_value_heads, self.head_dim])
        value = value.unflatten(-1, [self.num_key_value_heads, self.head_dim])
        if self.key_transform is not None:
            key = self.key_transform(key)
        return self.sdpa(query=query, key=key, value=value, return_lse=True)

    def finish(
        self,
        query: Tensor,  # [..., Q, C]
        out: Tensor,  # [..., Q, Hq, C // Hq]
    ) -> Tensor:  # [..., Q, C]
        r""":meta private:"""  # noqa: D415
        gate = self.gate(query) if self.gate is not None else None
        return self._output(out.to(_output_dtype(query)), gate)

    def _output(
        self,
        out: Tensor,  # [..., Q, Hq, C // Hq]
        gate: Tensor | None,  # [..., Q, C]
    ) -> Tensor:  # [..., Q, C]
        out = out.flatten(-2, -1)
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
    ) -> Tensor:  # [..., Q, Hq, C // Hq]
        query = self._project_query(query)
        query = self._transform_query(query, query_pos=None)
        if self.query_scaling is not None:
            query = self.query_scaling(query, key_len=key_len)
        return query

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
        query_pos: Tensor | Rotation | None,
    ) -> Tensor:  # [..., Q, Hq, C // Hq]
        query = query.unflatten(-1, [self.num_query_heads, self.head_dim])
        return _transform(
            query,
            norm=self.query_head_norm,
            transform=self.query_transform,
            pos=query_pos,
        )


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
        query_head_norm: Normalization applied to each projected query head
            before ``query_transform``, *e.g.*, an :class:`~sdm.nn.RMSNorm`
            QK-norm that precedes rotary embeddings. Normalizations after
            rotary embeddings belong in ``query_transform``.
        key_head_norm: Normalization applied to each projected key head before
            ``key_transform``.
        query_transform: Transformation applied to projected query heads before
            scaled dot-product attention. It receives ``query_pos`` as ``pos``
            if given, *e.g.*, :class:`~sdm.nn.RotaryEmbedding`.
        key_transform: Transformation applied to projected key heads before
            scaled dot-product attention. It receives ``key_pos`` as ``pos``
            if given.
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
        query_head_norm: torch.nn.Module | None = None,
        key_head_norm: torch.nn.Module | None = None,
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
            query_head_norm=query_head_norm,
            key_head_norm=key_head_norm,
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
        query_pos: Tensor | Rotation | None = None,
        key_pos: Tensor | Rotation | None = None,
        key_len: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[False] = False,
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
        query_pos: Tensor | Rotation | None = None,
        key_pos: Tensor | Rotation | None = None,
        key_len: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[True, "temporary"],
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
        query_pos: Tensor | Rotation | None = None,
        key_pos: Tensor | Rotation | None = None,
        key_len: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool | Literal["temporary"],
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]: ...

    def forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_pos: Tensor | Rotation | None = None,
        key_pos: Tensor | Rotation | None = None,
        key_len: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool | Literal["temporary"] = False,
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
            query_pos: Query positions with shape ``[..., Q]``, or a
                :class:`~sdm.nn.Rotation` with shape ``[..., Q, Hq or 1, R]``,
                passed to ``query_transform``, *e.g.*,
                :class:`~sdm.nn.RotaryEmbedding`.
            key_pos: Key positions with shape ``[..., KV]``, or a
                :class:`~sdm.nn.Rotation` with shape
                ``[..., KV, Hkv or 1, R]``, passed to ``key_transform``. If
                ``key_value`` is omitted, defaults to ``query_pos``. Ignored
                for cached keys.
            key_len: Key lengths passed to ``query_scaling`` with shape
                ``[..., Q]`` or ``[..., 1]``. Defaults to the number of
                attended keys.
            is_causal: Apply an upper-left causal attention mask.
            return_key_value: Whether to return the computed key and value
                projections alongside the block output. ``True`` uses the
                backend's cache format. Use ``"temporary"`` for unquantized
                projections reused within the current call.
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
                key_len=key_len,
                is_causal=is_causal,
                return_key_value=return_key_value,
                out=out,
            )

        if batch_size_limit == "auto":
            key_value_length: int | None = None
            if isinstance(key_value, Tensor):
                key_value_length = key_value.size(-2)
            elif isinstance(key_value, KVCacheEntry):
                key_value_length = key_value.key.size(-3)

            batch_size_limit = self.auto_batch_size_limit(
                device=query.device,
                element_size=torch.get_autocast_dtype(
                    query.device.type
                ).itemsize
                if torch.is_autocast_enabled(query.device.type)
                else query.element_size(),
                query_length=query.size(-2),
                key_value_length=key_value_length,
            )

        batch_shape = _batch_shape(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            attn_mask=attn_mask,
            query_pos=query_pos,
            key_pos=key_pos,
            key_len=key_len,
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
                key_len=key_len,
                is_causal=is_causal,
                return_key_value=return_key_value,
                out=out,
            )

        # Validate rotations before flattening batch dimensions, which would
        # hide a missing head dimension. RotaryEmbedding checks each chunk
        # again: a few integer comparisons that keep direct and unchunked
        # callers safe.
        key_source = key_value if isinstance(key_value, Tensor) else query
        for pos, source, heads in (
            (query_pos, query, self.attn.num_query_heads),
            (key_pos, key_source, self.attn.num_key_value_heads),
        ):
            if isinstance(pos, Rotation) and not torch.compiler.is_compiling():
                pos.check(torch.Size((*source.size()[:-1], heads, 1)))

        entries: KVCacheEntry | None = None
        for index in _batch_chunks(batch_shape, batch_size_limit):
            result = self._forward(
                query=_chunk(query, batch_shape, 2, index),
                key_value=_chunk(key_value, batch_shape, 2, index),
                seqused_key_value=_chunk(
                    seqused_key_value, batch_shape, 0, index
                ),
                attn_mask=_chunk(attn_mask, batch_shape, 3, index),
                query_pos=_chunk_pos(query_pos, batch_shape, index),
                key_pos=_chunk_pos(key_pos, batch_shape, index),
                key_len=_chunk(key_len, batch_shape, 1, index),
                is_causal=is_causal,
                return_key_value=return_key_value,
                out=None if out is None else out[index],
            )

            if isinstance(result, tuple):
                chunk, chunk_kv = result
                if entries is None:
                    entries = _new_entry_like(chunk_kv, batch_shape)
                for full, part in zip(
                    entries._tensors(), chunk_kv._tensors(), strict=True
                ):
                    full[index] = part
                del chunk_kv
            else:
                chunk = result

            if out is None:
                out = chunk.new_empty(batch_shape + query.size()[-2:])
                out[index] = chunk

            del chunk, result

        assert out is not None
        if not return_key_value:
            return out

        assert entries is not None
        return out, entries

    def _forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_pos: Tensor | Rotation | None = None,
        key_pos: Tensor | Rotation | None = None,
        key_len: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool | Literal["temporary"] = False,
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
            key_len=key_len,
            is_causal=is_causal,
            return_key_value=return_key_value,
        )
        del key_value

        if return_key_value:
            attn_out, kv = result
        else:
            attn_out = result

        out = self._residual(query, attn_out, out=out)
        return (out, kv) if return_key_value else out

    def partial(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor,  # [..., KV, C]
        *,
        key_len: int,
        batch_size_limit: int | Literal["auto"] | None = None,
    ) -> tuple[Tensor, Tensor]:  # [..., Q, Hq, C // Hq], [..., Q, Hq]
        r"""Attention over one chunk of a longer key/value sequence.

        Returns the attention output over the chunk, before the output
        projection, together with the log-sum-exp of its attention logits.
        :meth:`finish` completes the block from outputs merged over all
        chunks.

        Args:
            query: The query tensor with shape ``[..., Q, C]``.
            key_value: The key/value chunk with shape ``[..., KV, C]``.
            key_len: The length of the whole key/value sequence.
            batch_size_limit: Maximum number of batch elements processed at
                once.
        """
        if batch_size_limit == "auto":
            batch_size_limit = self.auto_batch_size_limit(
                device=query.device,
                element_size=_output_dtype(query).itemsize,
                query_length=query.size(-2),
                key_value_length=key_value.size(-2),
            )
        batch_shape = torch.broadcast_shapes(
            query.size()[:-2], key_value.size()[:-2]
        )

        def compute(q: Tensor, kv: Tensor) -> tuple[Tensor, Tensor]:
            return self.attn.partial(
                query=q if self.query_norm is None else self.query_norm(q),
                key_value=kv
                if self.key_value_norm is None
                else self.key_value_norm(kv),
                key_len=key_len,
            )

        batch_size = math.prod(batch_shape)
        if batch_size_limit is None or batch_size <= batch_size_limit:
            return compute(query, key_value)

        out: Tensor | None = None
        lse: Tensor | None = None
        for index in _batch_chunks(batch_shape, batch_size_limit):
            chunk_out, chunk_lse = compute(
                q=_chunk(query, batch_shape, 2, index),
                kv=_chunk(key_value, batch_shape, 2, index),
            )
            if out is None or lse is None:
                out = chunk_out.new_empty(batch_shape + chunk_out.size()[-3:])
                lse = chunk_lse.new_empty(batch_shape + chunk_lse.size()[-2:])
            out[index] = chunk_out
            lse[index] = chunk_lse
        assert out is not None
        assert lse is not None
        return out, lse

    def finish(
        self,
        query: Tensor,  # [..., Q, C]
        out: Tensor,  # [..., Q, Hq, C // Hq]
    ) -> Tensor:  # [..., Q, C]
        r"""Complete the block from attention outputs merged over chunks.

        Args:
            query: The query tensor passed to :meth:`partial`.
            out: The attention output over the whole key/value sequence.
        """
        attn_out = self.attn.finish(
            query=query if self.query_norm is None else self.query_norm(query),
            out=out,
        )
        return self._residual(query, attn_out)

    def _residual(
        self,
        query: Tensor,  # [..., Q, C]
        attn_out: Tensor,  # [..., Q, C]
        out: Tensor | None = None,
    ) -> Tensor:  # [..., Q, C]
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


def _new_entry_like(
    entry: KVCacheEntry, batch_shape: tuple[int, ...]
) -> KVCacheEntry:
    dense = isinstance(entry.key, Tensor) and isinstance(entry.value, Tensor)

    def allocate(tensor: Tensor) -> Tensor:
        if dense:
            return tensor.new_empty(*batch_shape, *tensor.size()[-3:])
        flat = _new_like(tensor.flatten(0, -4), math.prod(batch_shape))
        return flat.unflatten(0, batch_shape)

    return entry._apply_tensor(allocate)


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


def _batch_chunks(
    batch_shape: torch.Size,
    batch_size_limit: int,
) -> list[tuple[int | slice, ...]]:
    # Slice batch dimension `dim` and take later batch dimensions whole,
    # so that every chunk is a view of up to `batch_size_limit` elements.
    dim, inner = len(batch_shape) - 1, 1
    while inner * batch_shape[dim] <= batch_size_limit:
        inner *= batch_shape[dim]
        dim -= 1
    step = batch_size_limit // inner
    return [
        (*index, slice(start, min(start + step, batch_shape[dim])))
        for index in itertools.product(*map(range, batch_shape[:dim]))
        for start in range(0, batch_shape[dim], step)
    ]


def _batch_shape(
    query: Tensor,
    key_value: Tensor | KVCacheEntry | None,
    seqused_key_value: Tensor | None,
    attn_mask: Tensor | None,
    query_pos: Tensor | Rotation | None,
    key_pos: Tensor | Rotation | None,
    key_len: Tensor | None,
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
        if isinstance(pos, Rotation):
            shapes.append(pos.cos.size()[:-3])
        elif pos is not None:
            shapes.append(pos.size()[:-1])
    if key_len is not None:
        shapes.append(key_len.size()[:-1])
    return torch.broadcast_shapes(*shapes)


@overload
def _chunk(
    tensor: Tensor,
    batch_shape: torch.Size,
    trailing_dims: int,
    index: tuple[int | slice, ...],
) -> Tensor: ...


@overload
def _chunk(
    tensor: KVCacheEntry,
    batch_shape: torch.Size,
    trailing_dims: int,
    index: tuple[int | slice, ...],
) -> KVCacheEntry: ...


@overload
def _chunk(
    tensor: None,
    batch_shape: torch.Size,
    trailing_dims: int,
    index: tuple[int | slice, ...],
) -> None: ...


def _chunk(
    tensor: Tensor | KVCacheEntry | None,
    batch_shape: torch.Size,
    trailing_dims: int,
    index: tuple[int | slice, ...],
) -> Tensor | KVCacheEntry | None:

    if tensor is None:
        return None

    if isinstance(tensor, KVCacheEntry):
        return tensor._apply_tensor(lambda t: _chunk(t, batch_shape, 3, index))

    trailing_shape = tensor.size()[-trailing_dims:] if trailing_dims else ()
    return tensor.expand(batch_shape + trailing_shape)[index]


def _chunk_pos(
    pos: Tensor | Rotation | None,
    batch_shape: torch.Size,
    index: tuple[int | slice, ...],
) -> Tensor | Rotation | None:
    if isinstance(pos, Rotation):
        return Rotation(
            cos=_chunk(pos.cos, batch_shape, 3, index),
            sin=_chunk(pos.sin, batch_shape, 3, index),
        )
    return _chunk(pos, batch_shape, 1, index)


def _transform(
    x: Tensor,  # [..., S, H, C]
    norm: torch.nn.Module | None,
    transform: torch.nn.Module | None,
    pos: Tensor | Rotation | None,
) -> Tensor:  # [..., S, H, C]
    if norm is not None:
        x = norm(x)
    if transform is None:
        return x
    if pos is None:
        return transform(x)
    return transform(x, pos=pos)
