# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc
from collections.abc import Callable
from typing import ClassVar, TypeVar

import torch
from torch import Tensor

from sdm._attention.kv_cache import QuantizedTensor
from sdm._attention.kv_cache_formats import KVCacheFormat

T = TypeVar("T", bound="AttentionBackend")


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


def _supports_quantized(
    query: Tensor,
    key: Tensor | QuantizedTensor,
    value: Tensor | QuantizedTensor,
    *,
    kv_cache_format: KVCacheFormat,
    attn_mask: Tensor | None,
    seqused_key_value: Tensor | None,
    is_causal: bool,
    dropout_p: float,
) -> bool:
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if isinstance(key, Tensor) and isinstance(value, Tensor):
        if key.dtype not in dtypes or value.dtype not in dtypes:
            return False
        if torch.is_grad_enabled() and (
            key.requires_grad or value.requires_grad
        ):
            return False
    elif isinstance(key, QuantizedTensor) and isinstance(
        value, QuantizedTensor
    ):
        if not kv_cache_format.matches(key, value):
            return False
        if torch.is_grad_enabled() and (
            key.qdata.requires_grad
            or key.scale.requires_grad
            or value.qdata.requires_grad
            or value.scale.requires_grad
        ):
            return False
    else:
        return False

    return (
        query.is_cuda
        and torch.cuda.get_device_capability(query.device)
        in {(8, 9), (9, 0), (12, 0), (12, 1)}
        and query.dtype in dtypes
        and key.size(-1) == value.size(-1) == query.size(-1)
        and attn_mask is None
        and seqused_key_value is None
        and not is_causal
        and dropout_p == 0.0
        and not (torch.is_grad_enabled() and query.requires_grad)
    )


def _output_dtype(query: Tensor) -> torch.dtype:
    device = query.device.type
    if torch.is_autocast_enabled(device):
        return torch.get_autocast_dtype(device)
    return query.dtype
