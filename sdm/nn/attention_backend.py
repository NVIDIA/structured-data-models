# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc
from collections.abc import Callable, Mapping
from typing import ClassVar, TypeVar, cast

import torch
from torch import Tensor

from sdm._kernels.cudnn_attention import (
    cudnn_varlen_sdpa,
    supports_cudnn_padding,
)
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
        return_lse: bool,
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
            return_lse: Whether to also return the log-sum-exp of the scaled
                attention logits.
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
        return_lse: bool,
    ) -> Tensor | tuple[Tensor, Tensor]:
        r"""Returns the attention output with shape ``[B, Q, Hq, Cv]`` in the
        attention compute dtype.

        With ``return_lse``, also returns the log-sum-exp of the scaled
        attention logits over the keys that take part with shape
        ``[B, Q, Hq]`` and :external+torch:ref:`torch.float32 <dtype-doc>`
        dtype, which is ``-inf`` where no key takes part. Backends with
        ``use_query_scale`` set use ``query_scale`` with shape
        ``[B, 1, Hq, 1]`` as their scales if given.
        """  # noqa: D205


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
        return_lse: bool,
    ) -> bool:
        if not isinstance(key, Tensor) or not isinstance(value, Tensor):
            return False
        if not return_lse:
            return True
        return (
            attn_mask is None
            and seqused_key_value is None
            and not is_causal
            and dropout_p == 0.0
            and not (
                torch.is_grad_enabled()
                and (
                    query.requires_grad
                    or key.requires_grad
                    or value.requires_grad
                )
            )
            and (not query.is_cuda or _supports_efficient(query, key, value))
        )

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
        return_lse: bool,
    ) -> Tensor | tuple[Tensor, Tensor]:  # [B, Q, Hq, Cv], [B, Q, Hq]
        key, value = cast(Tensor, key), cast(Tensor, value)
        if return_lse and query.is_cuda:
            return _efficient_attention(query, key, value, scale=scale)
        if return_lse:
            return _math_attention(query, key, value, scale=scale)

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


@AttentionBackend.register("cudnn")
class CuDNNAttentionBackend(TorchAttentionBackend):
    r"""cuDNN padding attention for FP16/BF16 CUDA inference.

    Uses the optional cuDNN frontend when the call supplies key/value
    lengths and an execution plan is available. Other calls use Torch.
    Each native shape has a cached plan. Warm the shape before CUDA graph
    capture to record the native path.
    """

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
        return_lse: bool,
    ) -> Tensor | tuple[Tensor, Tensor]:
        key, value = cast(Tensor, key), cast(Tensor, value)
        if (
            seqused_key_value is not None
            and attn_mask is None
            and not is_causal
            and not return_lse
            and dropout_p == 0.0
            and scale is None
            and not torch.is_grad_enabled()
            and supports_cudnn_padding(query, key, value, seqused_key_value)
            and (
                not torch.is_autocast_enabled(query.device.type)
                or query.dtype == torch.get_autocast_dtype(query.device.type)
            )
        ):
            return cudnn_varlen_sdpa(query, key, value, seqused_key_value)
        return super().forward(
            query,
            key,
            value,
            attn_mask=attn_mask,
            seqused_key_value=seqused_key_value,
            is_causal=is_causal,
            dropout_p=dropout_p,
            scale=scale,
            query_scale=query_scale,
            return_lse=return_lse,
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
        return_lse: bool,
    ) -> bool:
        return (
            isinstance(key, Tensor)
            and isinstance(value, Tensor)
            and attn_mask is None
            and not is_causal
            and dropout_p == 0.0
            and not return_lse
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
        return_lse: bool,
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


_MAX_BATCH_SIZE = 65_535


def _supports_efficient(query: Tensor, key: Tensor, value: Tensor) -> bool:
    dtype = _output_dtype(query)
    batch_size = min(query.size(0), _MAX_BATCH_SIZE)
    q, k, v = (
        tensor.new_empty(tensor.size(-1), dtype=dtype).expand(
            batch_size, query.size(-2), tensor.size(-3), tensor.size(-1)
        )
        for tensor in (query, key, value)
    )  # [B, Hq, S, C]
    params = torch.backends.cuda.SDPAParams(
        q,
        k,
        v,
        None,  # attn_mask
        0.0,  # dropout_p
        False,  # is_causal
        False,  # enable_gqa
    )
    return torch.backends.cuda.can_use_efficient_attention(params)


def _efficient_attention(
    query: Tensor,  # [B, Q, Hq, C]
    key: Tensor,  # [B, KV, Hkv, C]
    value: Tensor,  # [B, KV, Hkv, Cv]
    scale: float | None,
) -> tuple[Tensor, Tensor]:  # [B, Q, Hq, Cv], [B, Q, Hq]
    # Autocast does not apply to private operators:
    dtype = _output_dtype(query)
    query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
    if query.size(-2) != key.size(-2):
        groups = query.size(-2) // key.size(-2)
        key = key.repeat_interleave(groups, dim=-2)  # [B, KV, Hq, C]
        value = value.repeat_interleave(groups, dim=-2)  # [B, KV, Hq, Cv]

    outs, lses = [], []
    for start in range(0, query.size(0), _MAX_BATCH_SIZE):
        batch = slice(start, start + _MAX_BATCH_SIZE)
        out, lse, *_ = torch.ops.aten._scaled_dot_product_efficient_attention(
            query=query[batch].transpose(1, 2),  # [B, Hq, Q, C]
            key=key[batch].transpose(1, 2),  # [B, Hq, KV, C]
            value=value[batch].transpose(1, 2),  # [B, Hq, KV, Cv]
            attn_bias=None,
            compute_log_sumexp=True,
            scale=scale,
        )  # [B, Hq, Q, Cv], [B, Hq, Q rounded up to 32]
        outs.append(out.transpose(1, 2))
        lses.append(lse[..., : query.size(1)].transpose(1, 2))
    if len(outs) == 1:
        return outs[0], lses[0]
    return torch.cat(outs), torch.cat(lses)


def _math_attention(
    query: Tensor,  # [B, Q, Hq, C]
    key: Tensor,  # [B, KV, Hkv, C]
    value: Tensor,  # [B, KV, Hkv, Cv]
    scale: float | None,
) -> tuple[Tensor, Tensor]:  # [B, Q, Hq, Cv], [B, Q, Hq]
    dtype = _output_dtype(query)
    with torch.autocast(query.device.type, enabled=False):
        query = query.float().unflatten(-2, (key.size(-2), -1))
        scale = query.size(-1) ** -0.5 if scale is None else scale
        logits = torch.einsum(
            "bqhgc,bkhc->bhgqk", query * scale, key.float()
        )  # [B, Hkv, G, Q, KV]
        lse = logits.logsumexp(dim=-1)  # [B, Hkv, G, Q]
        out = torch.einsum(
            "bhgqk,bkhc->bqhgc", logits.softmax(dim=-1), value.float()
        )  # [B, Q, Hkv, G, Cv]
    return out.flatten(2, 3).to(dtype), lse.flatten(1, 2).transpose(1, 2)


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
        return_lse: bool,
    ) -> bool:
        return (
            not return_lse
            and _triton_fp8_attention is not None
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
        return_lse: bool,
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
        return_lse: bool,
    ) -> bool:
        return (
            not return_lse
            and _triton_sage_attention is not None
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
        return_lse: bool,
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
