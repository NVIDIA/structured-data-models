# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc
from collections.abc import Callable
from typing import ClassVar, TypeVar

from sdm._attention.kv_cache import KVCacheEntry, QuantizedTensor

T = TypeVar("T", bound="KVCacheFormat")


class KVCacheFormat(abc.ABC):
    r"""Base class for the storage format of cached key/value projections.

    :meth:`quantize` returns entries in the memory layout that attention
    reads, contiguous unless the format requires a different layout.
    """

    _registry: ClassVar[dict[str | None, type["KVCacheFormat"]]] = {}

    @staticmethod
    def register(name: str | None) -> Callable[[type[T]], type[T]]:
        r"""Registers a subclass under ``name`` for :meth:`from_registry`.

        Args:
            name: The name of the storage format, or ``None`` for the default.
        """

        def decorator(subclass: type[T]) -> type[T]:
            KVCacheFormat._registry[name] = subclass
            return subclass

        return decorator

    @staticmethod
    def from_registry(name: str | None) -> "KVCacheFormat":
        r"""Returns the storage format registered under ``name``.

        Args:
            name: The name of the storage format, or ``None`` for the default.
        """
        if name not in KVCacheFormat._registry:
            raise ValueError(f"Unsupported key/value cache format '{name}'")
        return KVCacheFormat._registry[name]()

    @staticmethod
    def list_registry() -> list[str | None]:
        r"""Returns the names of the registered storage formats."""
        return list(KVCacheFormat._registry)

    def matches(self, key: QuantizedTensor, value: QuantizedTensor) -> bool:
        r"""Returns whether quantized keys and values match this format.

        Override this method for formats that produce quantized projections.

        Args:
            key: Quantized keys with shape ``[..., KV, H, C]``.
            value: Quantized values with shape ``[..., KV, H, Cv]``.
        """
        return False

    @abc.abstractmethod
    def quantize(self, entry: KVCacheEntry) -> KVCacheEntry:
        r"""Returns ``entry`` in this storage format.

        Args:
            entry: Key and value projections as computed by attention.
        """
