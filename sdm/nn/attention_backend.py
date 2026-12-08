# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc
from collections.abc import Callable, Mapping
from typing import ClassVar, TypeVar, cast

import torch
from torch import Tensor

from sdm._kernels.flash_attention import flash_attention
from sdm._kernels.sdpa import sdpa
from sdm.cache import (
    Float8Tensor,
    Int8KeyFloat8Value,
    Int8Tensor,
    QuantizedTensor,
)

_attn_fwd__qk_e4m3__pv_e4m3__scale_head: Callable[..., Tensor] | None = None
_attn_fwd__qk_i8__pv_e4m3__scale_block: Callable[..., Tensor] | None = None
try:
    from sdm._kernels.triton.attn_fwd__qk_e4m3__pv_e4m3__scale_head import (
        attn_fwd__qk_e4m3__pv_e4m3__scale_head as _attn_fwd_impl,
    )
    from sdm._kernels.triton.attn_fwd__qk_i8__pv_e4m3__scale_block import (
        attn_fwd__qk_i8__pv_e4m3__scale_block as _i8_attn_fwd_impl,
    )
except ImportError:
    pass
else:
    _attn_fwd__qk_e4m3__pv_e4m3__scale_head = _attn_fwd_impl
    _attn_fwd__qk_i8__pv_e4m3__scale_block = _i8_attn_fwd_impl

T = TypeVar("T", bound="AttentionBackend")
V = TypeVar("V")


class AttentionBackend(abc.ABC):
    r"""Base class for attention kernels of an attention layer.

    Attributes:
        use_query_scale: Whether fit stores a query scale for this layer and
            :meth:`forward` uses it.
    """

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


@AttentionBackend.register("fp8")
class FP8AttentionBackend(AttentionBackend):
    r"""Attention backend with FP8 (E4M3) matrix multiplications.

    It reads keys and values quantized with ``Float8PerHead`` and quantizes
    queries with one scale per batch element and head, taken from
    ``query_scale`` or computed per call. It runs on GPUs with compute
    capability 8.9, 9.0, 12.0 or 12.1 and 32, 64, 128 or 256 channels per
    head, and declines masks, padding, causal attention, dropout, gradients,
    and ``torch.compile``.

    Args:
        use_query_scale: Whether to use supplied query scales when available.
            Reusing per-head scales from context rows keeps query quantization
            independent of which prediction rows are batched together. See the
            `"Attention Quantization for Tabular Foundation Models"
            <https://arxiv.org/abs/2609.13031>`_ paper.
    """

    def __init__(self, use_query_scale: bool = True) -> None:
        self.use_query_scale = use_query_scale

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
            _attn_fwd__qk_e4m3__pv_e4m3__scale_head is not None
            and not torch.compiler.is_compiling()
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
        assert _attn_fwd__qk_e4m3__pv_e4m3__scale_head is not None
        key, value = cast(Float8Tensor, key), cast(Float8Tensor, value)
        fp8_query = Float8Tensor.quantize(
            tensor=query,
            dim=(-3, -1),
            scale=query_scale if self.use_query_scale else None,
        )

        # Launch settings measured to avoid register spills:
        channels, context = query.size(-1), key.size(-3)
        wide = channels == 256 or (channels == 128 and context >= 32768)
        capability = torch.cuda.get_device_capability(query.device)
        blackwell = capability in {(12, 0), (12, 1)}
        blackwell_64 = channels == 64 and blackwell
        blackwell_256 = channels == 256 and blackwell

        v = value.qdata.permute(0, 2, 3, 1)  # [B, Hkv, C, KV]
        if context % 16:
            # Zero-pad V rows to a multiple of 16 for aligned loads.
            padded = v.new_empty(*v.shape[:-1], context + 16 - context % 16)
            padded[..., context:].zero_()
            padded[..., :context].copy_(v)
            v = padded

        out = _attn_fwd__qk_e4m3__pv_e4m3__scale_head(
            q=fp8_query.qdata.transpose(1, 2).contiguous(),  # [B, Hq, Q, C]
            k=key.qdata.transpose(1, 2).contiguous(),  # [B, Hkv, KV, C]
            v=v.contiguous(),  # [B, Hkv, C, KV']
            qs=fp8_query.scale.transpose(1, 2).contiguous(),  # [B, Hq, 1, 1]
            ks=key.scale.transpose(1, 2).contiguous(),  # [B, Hkv, 1, 1]
            vs=value.scale.transpose(1, 2).contiguous(),  # [B, Hkv, 1, 1]
            dtype=_output_dtype(query),
            query_tile=32 if blackwell_256 else 64 if channels == 256 else 128,
            scale=scale,
            context_tile=64
            if wide or blackwell_64 or context < 32768
            else 128,
            warps=8 if wide and not blackwell_256 else 4,
            stages=4 if blackwell_64 else 3 if blackwell_256 else 2,
            accumulation_chunk=0 if blackwell_64 else 16,
            scale_weights_in_exp=blackwell_64,
            fuse_score_scale=blackwell_64,
        )  # [B, Hq, Q, C]
        return out.transpose(1, 2)


@AttentionBackend.register("fp8_dynamic")
class FP8DynamicAttentionBackend(FP8AttentionBackend):
    r"""``FP8AttentionBackend`` with ``use_query_scale=False``."""

    def __init__(self) -> None:
        super().__init__(use_query_scale=False)


@AttentionBackend.register("sage")
class SageAttentionBackend(AttentionBackend):
    r"""Attention backend with INT8 QK^T and FP8 (E4M3) PV from the
    `"SageAttention2++: A More Efficient Implementation of SageAttention2"
    <https://arxiv.org/abs/2505.21136>`_ paper.

    It reads keys and values quantized with ``Int8KeyFloat8Value`` and
    quantizes each query row with its own scale. It runs on GPUs with compute
    capability 8.9, 9.0, 12.0 or 12.1 and 32, 64, 128 or 256 channels per
    head, and declines masks, padding, causal attention, dropout, gradients,
    and ``torch.compile``.
    """  # noqa: D205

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
            _attn_fwd__qk_i8__pv_e4m3__scale_block is not None
            and not torch.compiler.is_compiling()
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
        assert _attn_fwd__qk_i8__pv_e4m3__scale_block is not None
        key, value = cast(Int8Tensor, key), cast(Float8Tensor, value)
        out = _attn_fwd__qk_i8__pv_e4m3__scale_block(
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


def _per_layer(
    value: V | Mapping[str, V],
    groups: tuple[str, ...],
    layers: Mapping[str, int],
    default: V,
) -> dict[str, V]:
    values = (
        cast(Mapping[str, V], value)
        if isinstance(value, Mapping)
        else dict.fromkeys(groups, cast(V, value))
    )
    out = {group: values.get(group, default) for group in groups}
    out.update(
        (f"{group}.{i}", values.get(f"{group}.{i}", out[group]))
        for group, num_layers in layers.items()
        for i in range(num_layers)
    )
    unknown = set(values).difference(out)
    if unknown:
        valid = [repr(group) for group in groups] + [
            f"'{group}.0' to '{group}.{num_layers - 1}'"
            for group, num_layers in layers.items()
        ]
        raise ValueError(
            f"Unknown attention layer groups or layers {sorted(unknown)}. "
            f"Valid keys are {', '.join(valid)}."
        )
    return out
