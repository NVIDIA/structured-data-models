# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc
from collections.abc import Callable, Mapping
from typing import ClassVar, TypeVar, cast

import torch
from torch import Tensor

from sdm._kernels.flash_attention import flash_attention
from sdm._kernels.fp8_attention import _triton_fp8_attention, fp8_attention
from sdm._kernels.sage_attention import (
    _triton_sage_attention,
    sage_attention,
)
from sdm._kernels.sdpa import sdpa
from sdm.cache import (
    Float8PerHead,
    Float8Tensor,
    Int8KeyFloat8Value,
    Int8Tensor,
    KVCacheFormat,
    QuantizedTensor,
)

T = TypeVar("T", bound="AttentionBackend")
V = TypeVar("V")


class AttentionBackend(abc.ABC):
    r"""Base class for attention kernels of an attention layer.

    Attributes:
        kv_cache_format: Storage format for cached key and value projections.
            ``None`` keeps the projections as computed.
        use_query_scale: Whether fit stores a query scale for this layer and
            :meth:`forward` uses it.
    """

    kv_cache_format: KVCacheFormat | None = None
    use_query_scale: bool = False
    _registry: ClassVar[dict[str, type["AttentionBackend"]]] = {}

    @staticmethod
    def register(name: str) -> Callable[[type[T]], type[T]]:
        r"""Registers a subclass under ``name`` for :meth:`from_registry`.

        Args:
            name: The name of the attention backend.
        """

        def decorator(subclass: type[T]) -> type[T]:
            AttentionBackend._registry[name] = subclass
            return subclass

        return decorator

    @staticmethod
    def from_registry(name: str) -> "AttentionBackend":
        r"""Returns the attention backend registered under ``name``.

        Args:
            name: The name of the attention backend.
        """
        if name not in AttentionBackend._registry:
            raise ValueError(f"Unsupported attention backend '{name}'")
        return AttentionBackend._registry[name]()

    @staticmethod
    def list_registry() -> list[str]:
        r"""Returns the names of the registered attention backends."""
        return list(AttentionBackend._registry)

    @abc.abstractmethod
    def supports(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> bool:
        r"""Returns whether this backend can compute the attention call.

        Args:
            query: Queries with shape ``[B, Q, Hq, C]``.
            key: Keys with shape ``[B, KV, Hkv, C]``.
            value: Values with shape ``[B, KV, Hkv, Cv]``.
            attn_mask: Boolean or additive attention mask broadcastable to
                ``[B, Hq, Q, KV]``. ``None`` if ``seqused_key_value`` is given.
            seqused_key_value: Valid key/value lengths with shape ``[B]``.
            is_causal: Whether to apply an upper-left causal mask.
            dropout_p: Attention dropout probability.
            scale: Attention score multiplier. ``None`` uses
                ``1 / sqrt(C)``.
        """

    @abc.abstractmethod
    def forward(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
        query_scale: Tensor | None,
    ) -> Tensor:
        r"""Returns the attention output with shape ``[B, Q, Hq, Cv]``.

        Backends with ``use_query_scale`` set use ``query_scale`` with shape
        ``[B, 1, Hq, 1]`` as their scales if given.
        """


@AttentionBackend.register("torch")
class TorchAttentionBackend(AttentionBackend):
    r"""Attention backend using PyTorch's scaled dot-product attention."""

    def supports(  # noqa: D102
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> bool:
        return isinstance(key, Tensor) and isinstance(value, Tensor)

    def forward(  # noqa: D102
        self,
        query: Tensor,  # [B, Q, Hq, C]
        key: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        value: Tensor | QuantizedTensor,  # [B, KV, Hkv, Cv]
        *,
        attn_mask: Tensor | None,  # [B, Hq, Q, KV]
        seqused_key_value: Tensor | None,  # [B]
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
        query_scale: Tensor | None,
    ) -> Tensor:  # [B, Q, Hq, Cv]
        key, value = cast(Tensor, key), cast(Tensor, value)
        if seqused_key_value is not None:
            key_index = torch.arange(key.size(-3), device=key.device)
            attn_mask = key_index < seqused_key_value[:, None]  # [B, KV]
            attn_mask = attn_mask[:, None, None, :].expand(
                -1, -1, query.size(-3), -1
            )  # [B, 1, Q, KV]

        enable_gqa = False
        if query.size(-2) != key.size(-2):
            enable_gqa = True

        return sdpa(
            query=query.transpose(-3, -2),  # [B, Hq, Q, C]
            key=key.transpose(-3, -2),  # [B, Hkv, KV, C]
            value=value.transpose(-3, -2),  # [B, Hkv, KV, Cv]
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            enable_gqa=enable_gqa,
            is_causal=is_causal,
            scale=scale,
        )


@AttentionBackend.register("fa3")
class FlashAttention3Backend(AttentionBackend):
    r"""Attention backend using FlashAttention-3 on Hopper GPUs.

    It requires FP16/BF16 inputs and declines general masks, causal
    attention, and attention dropout.
    """

    def supports(  # noqa: D102
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> bool:
        return (
            isinstance(key, Tensor)
            and isinstance(value, Tensor)
            and attn_mask is None
            and not is_causal
            and dropout_p == 0.0
        )

    def forward(  # noqa: D102
        self,
        query: Tensor,  # [B, Q, Hq, C]
        key: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        value: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,  # [B]
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
        query_scale: Tensor | None,
    ) -> Tensor:  # [B, Q, Hq, C]
        return flash_attention(
            query=query,
            key=cast(Tensor, key),
            value=cast(Tensor, value),
            lengths=seqused_key_value,
            scale=scale,
        )


def _supports_quantized(
    query: Tensor,
    key: QuantizedTensor,
    value: QuantizedTensor,
    *,
    attn_mask: Tensor | None,
    seqused_key_value: Tensor | None,
    is_causal: bool,
    dropout_p: float,
) -> bool:
    return (
        query.is_cuda
        and torch.cuda.get_device_capability(query.device)
        in {(8, 9), (9, 0), (12, 0), (12, 1)}
        and value.size(-1) == query.size(-1)
        and attn_mask is None
        and seqused_key_value is None
        and not is_causal
        and dropout_p == 0.0
        and not (
            torch.is_grad_enabled()
            and (
                query.requires_grad
                or key.qdata.requires_grad
                or key.scale.requires_grad
                or value.qdata.requires_grad
                or value.scale.requires_grad
            )
        )
    )


def _output_dtype(query: Tensor) -> torch.dtype:
    device = query.device.type
    if torch.is_autocast_enabled(device):
        return torch.get_autocast_dtype(device)
    return query.dtype


@AttentionBackend.register("fa3_fp8")
class FlashAttention3FP8Backend(AttentionBackend):
    r"""FlashAttention-3 FP8 (E4M3) inference on Hopper GPUs.

    Requires the optional ``flash-attn-3`` package. It quantizes dense inputs
    per call and can read keys and values stored as ``fp8_per_head``. Queries
    sharing a key/value head share a dynamic quantization scale. It supports
    key/value lengths and equal head dimensions up to 256 divisible by 16.
    It declines general masks, causal attention, dropout, and gradients.
    """

    def supports(  # noqa: D102
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> bool:
        channels = query.size(-1)
        if (
            not query.is_cuda
            or torch.cuda.get_device_capability(query.device) != (9, 0)
            or not 0 < channels <= 256
            or channels % 16 != 0
            or key.size(-1) != channels
            or value.size(-1) != channels
            or attn_mask is not None
            or is_causal
            or dropout_p != 0.0
            or (torch.is_grad_enabled() and query.requires_grad)
            or query.dtype
            not in {torch.float16, torch.bfloat16, torch.float32}
        ):
            return False
        if isinstance(key, Tensor) and isinstance(value, Tensor):
            return not (
                torch.is_grad_enabled()
                and (key.requires_grad or value.requires_grad)
            )
        return (
            isinstance(key, Float8Tensor)
            and isinstance(value, Float8Tensor)
            and key.scale.size() == (key.size(0), 1, key.size(-2), 1)
            and value.scale.size() == (value.size(0), 1, value.size(-2), 1)
            and not (
                torch.is_grad_enabled()
                and (key.scale.requires_grad or value.scale.requires_grad)
            )
        )

    def forward(  # noqa: D102
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
        query_scale: Tensor | None,
    ) -> Tensor:
        # [B, Q, Hkv, G, C], since FA3 uses one query descale per KV head.
        grouped_query = query.unflatten(-2, (key.size(-2), -1))
        fp8_query = Float8Tensor.quantize(grouped_query, dim=(1, 3, 4))
        if isinstance(key, Tensor) and isinstance(value, Tensor):
            if seqused_key_value is not None:
                valid = torch.arange(key.size(1), device=key.device)
                valid = valid < seqused_key_value[:, None]  # [B, KV]
                key = key.masked_fill(~valid[..., None, None], 0)
                value = value.masked_fill(~valid[..., None, None], 0)
            key = Float8Tensor.quantize(key, dim=(-3, -1))
            value = Float8Tensor.quantize(value, dim=(-3, -1))
        key, value = cast(Float8Tensor, key), cast(Float8Tensor, value)
        return flash_attention(
            query=fp8_query.qdata.flatten(2, 3),
            key=key.qdata,
            value=value.qdata,
            lengths=seqused_key_value,
            scale=scale,
            descales=(
                fp8_query.scale[:, 0, :, 0, 0],
                key.scale[:, 0, :, 0],
                value.scale[:, 0, :, 0],
            ),
        ).to(_output_dtype(query))


@AttentionBackend.register("fp8")
class FP8AttentionBackend(AttentionBackend):
    r"""Attention backend with FP8 (E4M3) matrix multiplications.

    It reads keys and values quantized with ``Float8PerHead``. It runs on
    GPUs with compute capability 8.9, 9.0, 12.0 or 12.1 and 32, 64, 128 or
    256 channels per head, and declines masks, padding, causal attention,
    dropout and gradients.
    """

    kv_cache_format = Float8PerHead()

    def supports(  # noqa: D102
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> bool:
        return (
            _triton_fp8_attention is not None
            and isinstance(key, Float8Tensor)
            and isinstance(value, Float8Tensor)
            and _supports_quantized(
                query,
                key,
                value,
                attn_mask=attn_mask,
                seqused_key_value=seqused_key_value,
                is_causal=is_causal,
                dropout_p=dropout_p,
            )
            and key.scale.size() == (*key.size()[:-3], 1, key.size(-2), 1)
            and value.scale.size()
            == (*value.size()[:-3], 1, value.size(-2), 1)
            and query.size(-1) in {32, 64, 128, 256}
        )

    def forward(  # noqa: D102
        self,
        query: Tensor,  # [B, Q, Hq, C]
        key: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        value: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
        query_scale: Tensor | None,
    ) -> Tensor:  # [B, Q, Hq, C]
        key, value = cast(Float8Tensor, key), cast(Float8Tensor, value)
        out = fp8_attention(
            query=query,
            query_scale=query_scale if self.use_query_scale else None,
            key=key.qdata,
            key_scale=key.scale,
            value=value.qdata,
            value_scale=value.scale,
            scale=scale,
            dtype=_output_dtype(query),
        )  # [B, Hq, Q, C]
        return out.transpose(1, 2)


@AttentionBackend.register("fp8_query_scale")
class FP8QueryScaleAttentionBackend(FP8AttentionBackend):
    r"""FP8 attention with fitted query scales from
    `"Attention Quantization for Tabular Foundation Models"
    <https://arxiv.org/abs/2609.13031>`_.

    Reusing per-head scales from context rows keeps query quantization
    independent of how prediction rows are batched. If no fitted scales are
    available, compute them per call.
    """  # noqa: D205

    use_query_scale = True


@AttentionBackend.register("sage")
class SageAttentionBackend(AttentionBackend):
    r"""Attention backend with INT8 QK^T and FP8 (E4M3) PV from the
    `"SageAttention2++: A More Efficient Implementation of SageAttention2"
    <https://arxiv.org/abs/2505.21136>`_ paper.

    It reads keys and values quantized with ``Int8KeyFloat8Value`` and
    quantizes each query row with its own scale. It runs on GPUs with compute
    capability 8.9, 9.0, 12.0 or 12.1 and 32, 64, 128 or 256 channels per
    head, and declines masks, padding, causal attention, dropout and
    gradients.
    """  # noqa: D205

    kv_cache_format = Int8KeyFloat8Value()

    def supports(  # noqa: D102
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> bool:
        return (
            _triton_sage_attention is not None
            and isinstance(key, Int8Tensor)
            and isinstance(value, Float8Tensor)
            and _supports_quantized(
                query,
                key,
                value,
                attn_mask=attn_mask,
                seqused_key_value=seqused_key_value,
                is_causal=is_causal,
                dropout_p=dropout_p,
            )
            and key.block_size == Int8KeyFloat8Value.block_size
            and key.scale.size()
            == (
                *key.size()[:-3],
                -(-key.size(-3) // key.block_size),
                key.size(-2),
                1,
            )
            and value.scale.size()
            == (*value.size()[:-3], 1, *value.size()[-2:])
            and value.qdata.stride(-3) == 1
            and query.size(-1) in {32, 64, 128, 256}
        )

    def forward(  # noqa: D102
        self,
        query: Tensor,  # [B, Q, Hq, C]
        key: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        value: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
        query_scale: Tensor | None,
    ) -> Tensor:  # [B, Q, Hq, C]
        key, value = cast(Int8Tensor, key), cast(Float8Tensor, value)
        out = sage_attention(
            q=query.transpose(1, 2),  # [B, Hq, Q, C]
            k=key.qdata.transpose(1, 2),  # [B, Hkv, KV, C]
            v=value.qdata.permute(0, 2, 3, 1),  # [B, Hkv, C, KV]
            ks=key.scale[..., 0].transpose(1, 2),  # [B, Hkv, KV / 64]
            vs=value.scale[:, 0],  # [B, Hkv, C]
            dtype=_output_dtype(query),
            scale=scale,
            context_tile=key.block_size,
        )  # [B, Hq, Q, C]
        return out.transpose(1, 2)


def _per_group(
    value: V | Mapping[str, V],
    groups: tuple[str, ...],
    default: V,
) -> dict[str, V]:
    if not isinstance(value, Mapping):
        return dict.fromkeys(groups, value)
    unknown = set(value).difference(groups)
    if unknown:
        raise ValueError(
            f"Unknown attention layer groups {sorted(unknown)}. Valid groups "
            f"are {list(groups)}."
        )
    return {group: cast(V, value.get(group, default)) for group in groups}
