# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
)
from enum import StrEnum
from typing import Self, cast

import torch
from torch import Tensor

from sdm._attention.kv_cache import KVCacheEntry, _PackedFloat8Value
from sdm._memory import set_pinned_max_round_threshold
from sdm.tensor.mixin import DeviceMixin


def _mark_dynamic(
    tensor: Tensor,
    dims: Mapping[int, int],
    dynamic_dims: Collection[int],
) -> None:
    r"""Mark the dimensions of ``tensor`` that follow ``dynamic_dims``.

    A dimension that ``tensor`` lacks, *e.g.*, that of the estimators of a
    single estimator, is skipped.

    Args:
        tensor: The tensor.
        dims: The dimensions of ``tensor`` by the dimension of the table that
            they follow, both counted from the last one.
        dynamic_dims: The dimensions of the table to mark.
    """
    rank = tensor.dim()
    for table_dim, dim in dims.items():
        if table_dim in dynamic_dims and -dim <= rank:
            torch._dynamo.maybe_mark_dynamic(tensor, rank + dim)


class Cache(MutableMapping[Hashable, object], DeviceMixin):
    r"""A mutable mapping of model cache values."""

    class Mode(StrEnum):
        r"""The operating mode of a :class:`Cache`.

        A cache alternates between two phases: (1) recording key/value
        projections from a fit pass, and (2) replaying them across subsequent
        predict passes.
        Possible values are:

        Attributes:
            record: Allows recording of data.
            replay: Allows replaying of data.
        """

        record = "record"
        replay = "replay"

    def __init__(
        self,
        *args: Mapping[Hashable, object] | Iterable[tuple[Hashable, object]],
        **kwargs: object,
    ) -> None:
        self._mode = Cache.Mode.record
        self._items: dict[Hashable, object] = dict(*args, **kwargs)
        # The dimensions of entries that follow the table; see `_record`.
        self._dims: dict[Hashable, Mapping[int, int]] = {}

    @property
    def is_recording(self) -> bool:
        r"""Whether the cache is in recording mode."""
        return self._mode == Cache.Mode.record

    @property
    def is_replaying(self) -> bool:
        r"""Whether the cache is in replaying mode."""
        return self._mode == Cache.Mode.replay

    def size(self) -> int:
        r"""The size in bytes of tensor data stored in this cache."""
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in self._tensors()
        )

    def freeze(self) -> Self:
        r"""Freeze the cache to replay mode."""

        def _freeze(value: object) -> None:
            if isinstance(value, Cache):
                value._mode = Cache.Mode.replay
                for item in value.values():
                    _freeze(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    _freeze(item)
            elif isinstance(value, Mapping):
                for item in value.values():
                    _freeze(item)

        _freeze(self)
        return self

    def _record(
        self,
        key: Hashable,
        value: Tensor | KVCacheEntry,
        dims: Mapping[int, int],
    ) -> None:
        r"""Store ``value`` and declare its dimensions that follow the table.

        Compiled predictions can keep them dynamic along with those of the
        query, see :meth:`_mark_dynamic`.

        Args:
            key: The cache key.
            value: The tensor, or the keys and values.
            dims: The dimensions of ``value``, counted from its last one, by
                the dimension of the table, ``[E, R, D]``, that they follow,
                *e.g.*, ``{-3: -4, -2: -3}`` for keys and values of shape
                ``[E, R, H, C]``.
        """
        # TODO: Remove this method once the entries carry their dimensions
        # themselves, e.g., in a `dims` field of `KVCacheEntry`.
        self[key] = value
        self._dims[key] = dims

    def _mark_dynamic(self, dynamic_dims: Collection[int]) -> None:
        r"""Mark the recorded dimensions that follow ``dynamic_dims``.

        Marks for :func:`torch.compile` stay on the tensors, so a copy of the
        cache, *e.g.*, on another device, is marked again.

        Args:
            dynamic_dims: The dimensions of a table, ``[E, R, D]``, counted
                from its last one, *e.g.*, ``{-2}`` for the rows.
        """
        for key, dims in self._dims.items():
            value = cast(Tensor | KVCacheEntry, self[key])
            # Quantized keys and values with their scales.
            tensors = (
                [value] if isinstance(value, Tensor) else value._tensors()
            )
            for tensor in tensors:
                _mark_dynamic(tensor, dims, dynamic_dims)
            if isinstance(value, KVCacheEntry) and isinstance(
                value.value, _PackedFloat8Value
            ):
                _mark_dynamic(value.value.qdata, dims, dynamic_dims)

    def __setitem__(self, key: Hashable, value: object) -> None:
        if not self.is_recording:
            raise RuntimeError(
                "'__setitem__' requires the cache to be in 'record' mode"
            )
        self._items[key] = value
        self._dims.pop(key, None)

    def __delitem__(self, key: Hashable) -> None:
        if not self.is_recording:
            raise RuntimeError(
                "'__delitem__' requires the cache to be in 'record' mode"
            )
        del self._items[key]
        self._dims.pop(key, None)

    def __getitem__(self, key: Hashable) -> object:
        return self._items[key]

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return repr(self._items)

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        # Stable serialization metadata: positions in the tensor traversal.
        state["_pinned_tensor_indices"] = tuple(
            index
            for index, tensor in enumerate(self._tensors())
            if tensor.is_pinned()
        )
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        pinned = set(
            cast(tuple[int, ...], state.pop("_pinned_tensor_indices", ()))
        )
        # Caches saved before they recorded dimensions have none.
        self.__dict__.update({"_dims": {}} | state)
        if not pinned or not torch.cuda.is_available():
            return

        replacements: dict[int, Tensor] = {}
        for index, tensor in enumerate(self._tensors()):
            if (
                index in pinned
                and tensor.is_cpu
                and not tensor.is_pinned()
                and id(tensor) not in replacements
            ):
                if not replacements:
                    set_pinned_max_round_threshold(mb=1)
                replacements[id(tensor)] = tensor.pin_memory()

        if replacements:
            self._items = self._apply_tensor(
                lambda tensor: replacements.get(id(tensor), tensor)
            )._items

    def _tensors(self) -> Iterator[Tensor]:
        def _iter_tensors(value: object) -> Iterator[Tensor]:
            if isinstance(value, Tensor):
                yield value
            elif isinstance(value, DeviceMixin):
                yield from value._tensors()
            elif isinstance(value, list | tuple):
                for item in value:
                    yield from _iter_tensors(item)
            elif isinstance(value, Mapping):
                for item in value.values():
                    yield from _iter_tensors(item)

        for value in self.values():
            yield from _iter_tensors(value)

    def _apply_tensor(self, fn: Callable[[Tensor], Tensor]) -> Self:
        def _apply(value: object) -> object:
            if isinstance(value, Tensor):
                return fn(value)
            if isinstance(value, DeviceMixin):
                return value._apply_tensor(fn)
            if isinstance(value, list):
                return [_apply(item) for item in value]
            if isinstance(value, tuple):
                return tuple(_apply(item) for item in value)
            if isinstance(value, Mapping):
                return {key: _apply(item) for key, item in value.items()}
            return value

        out = self.__class__(
            {key: _apply(value) for key, value in self.items()}
        )
        out._mode = self._mode
        out._dims = dict(self._dims)
        return out
