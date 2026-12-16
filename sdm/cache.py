# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

import abc
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
)
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import ClassVar, NamedTuple, Self, TypeVar, cast, overload

import torch
from torch import Tensor

from sdm._memory import set_pinned_max_round_threshold
from sdm.tensor.mixin import DeviceMixin

_triton_dequantize_per_head: (
    Callable[[Tensor, Tensor, torch.dtype], Tensor] | None
) = None
_has_names = getattr(Tensor, "has_names", None)
try:
    from sdm._kernels.triton.fp8_dequantize import (
        dequantize_per_head as _triton_dequantize_per_head_impl,
    )
except ImportError:
    pass
else:
    _triton_dequantize_per_head = _triton_dequantize_per_head_impl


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


class _KVCacheEntry(NamedTuple):
    key: "Tensor | QuantizedTensor"
    value: "Tensor | QuantizedTensor"
    query_scale: Tensor | None = None


class KVCacheEntry(_KVCacheEntry, DeviceMixin):
    r"""Cached key/value projections for a single transformer block.

    Args:
        key: Key projections with shape ``[..., KV, H, C]``.
        value: Value projections with shape ``[..., KV, H, C]``.
        query_scale: FP32 scales with shape ``[..., 1, Hq, 1]`` that quantize
            queries against quantized keys and values, computed from the
            queries they were recorded with.
    """

    def _tensors(self) -> Iterator[Tensor]:
        for tensor in self:
            if isinstance(tensor, QuantizedTensor):
                yield from tensor._tensors()
            elif tensor is not None:
                yield tensor

    def _apply_tensor(self, fn: Callable[[Tensor], Tensor]) -> Self:
        def apply(
            tensor: Tensor | QuantizedTensor,
        ) -> Tensor | QuantizedTensor:
            if isinstance(tensor, QuantizedTensor):
                return tensor._apply_tensor(fn)
            return fn(tensor)

        return self.__class__(
            key=apply(self.key),
            value=apply(self.value),
            query_scale=None
            if self.query_scale is None
            else fn(self.query_scale),
        )


@dataclass(frozen=True, eq=False)
class QuantizedTensor(DeviceMixin):
    r"""Base class for tensors stored as quantized values and FP32 scales.

    Args:
        qdata: The quantized values.
        scale: The scales of ``qdata``.
    """

    qdata: Tensor
    scale: Tensor

    @overload
    def size(self) -> torch.Size: ...

    @overload
    def size(self, dim: int) -> int: ...

    def size(self, dim: int | None = None) -> torch.Size | int:
        r"""Returns the size of the quantized values.

        Args:
            dim: The dimension to return the size of, or all if ``None``.
        """
        return self.qdata.size(dim)

    @abc.abstractmethod
    def dequantize(self, dtype: torch.dtype) -> Tensor:
        r"""Returns the tensor in ``dtype``.

        Args:
            dtype: The target dtype.
        """

    def _tensors(self) -> Iterator[Tensor]:
        yield self.qdata
        yield self.scale

    def _apply_tensor(self, fn: Callable[[Tensor], Tensor]) -> Self:
        return replace(self, qdata=fn(self.qdata), scale=fn(self.scale))


@dataclass(frozen=True, eq=False)
class Float8Tensor(QuantizedTensor):
    r"""A tensor stored as FP8 (E4M3) values and FP32 scales.

    Args:
        qdata: The quantized values.
        scale: The scales of ``qdata``, broadcastable to it.
    """

    def __post_init__(self) -> None:
        if (
            self.qdata.dtype != torch.float8_e4m3fn
            or self.scale.dtype != torch.float32
        ):
            raise ValueError(
                f"Expected FP8 (E4M3) values and FP32 scales (got "
                f"'{self.qdata.dtype}' and '{self.scale.dtype}')"
            )

    @classmethod
    def quantize(
        cls,
        tensor: Tensor,
        dim: int | tuple[int, ...],
        scale: Tensor | None = None,
    ) -> Self:
        r"""Quantizes ``tensor`` scaled by its absolute maximum over ``dim``.

        Args:
            tensor: The tensor to quantize.
            dim: The dimensions that share a scale.
            scale: Optional scales to use instead, broadcastable to ``tensor``.
                Values beyond the range of FP8 (E4M3) saturate.
        """
        if scale is None:
            scale = _fp8_scale(tensor, dim=dim)
        # Divide in the input dtype to avoid a full-size float32 copy:
        scale = scale.to(tensor.dtype).clamp_min(
            torch.finfo(tensor.dtype).tiny
        )
        qdata = (tensor / scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
        return cls(qdata=qdata, scale=scale.float())

    def dequantize(self, dtype: torch.dtype) -> Tensor:  # noqa: D102
        if (
            _triton_dequantize_per_head is not None
            and torch.version.cuda is not None
            and self.qdata.is_cuda
            and not torch.compiler.is_compiling()
            and type(self.qdata) is Tensor
            and type(self.scale) is Tensor
            and self.qdata.layout == self.scale.layout == torch.strided
            and (
                _has_names is None
                or not (_has_names(self.qdata) or _has_names(self.scale))
            )
            and self.qdata.dim() == 4
            and self.qdata.size(-1) == 64
            and self.qdata.size(0) < 65536
            # Torch is faster on small caches once launch overhead is included.
            and 1 << 23 <= self.qdata.numel() <= (1 << 31) - 2048
            and self.scale.shape
            == (self.qdata.size(0), 1, self.qdata.size(-2), 1)
            and self.scale.device == self.qdata.device
            and not self.qdata.is_neg()
            and not self.scale.is_neg()
            and dtype in {torch.float16, torch.bfloat16, torch.float32}
            and not torch.is_grad_enabled()
            and torch.autograd.forward_ad._current_level < 0
            and not torch._C._are_functorch_transforms_active()
            and not torch._C._len_torch_dispatch_stack()
            and not torch._C._dispatch_tls_is_dispatch_key_included(
                torch._C.DispatchKey.PreDispatch
            )
            and not torch._C._is_torch_function_mode_enabled()
            and torch.cuda.get_device_capability(self.qdata.device) >= (8, 9)
        ):
            return _triton_dequantize_per_head(self.qdata, self.scale, dtype)

        # Fused attention kernels require channels with unit stride:
        qdata = self.qdata.to(dtype, memory_format=torch.contiguous_format)
        return qdata.mul_(self.scale)


@dataclass(frozen=True, eq=False)
class Int8Tensor(QuantizedTensor):
    r"""A tensor stored as INT8 values and FP32 scales.

    Args:
        qdata: The quantized values.
        scale: One scale per ``block_size`` consecutive rows, *e.g.*, shape
            ``[..., ceil(R / block_size), H, 1]`` for ``qdata`` of shape
            ``[..., R, H, C]``.
        block_size: The number of rows along dimension ``-3`` sharing a scale.
    """

    block_size: int

    def __post_init__(self) -> None:
        if self.qdata.dtype != torch.int8 or self.scale.dtype != torch.float32:
            raise ValueError(
                f"Expected INT8 values and FP32 scales (got "
                f"'{self.qdata.dtype}' and '{self.scale.dtype}')"
            )

    def dequantize(self, dtype: torch.dtype) -> Tensor:  # noqa: D102
        scale = self.scale.repeat_interleave(self.block_size, dim=-3)
        # Fused attention kernels require channels with unit stride:
        qdata = self.qdata.to(dtype, memory_format=torch.contiguous_format)
        return qdata.mul_(scale[..., : self.size(-3), :, :])


def _fp8_scale(tensor: Tensor, dim: int | tuple[int, ...]) -> Tensor:
    amax = tensor.abs().amax(dim=dim, keepdim=True).clamp_min(1e-12)
    return amax / 448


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

    @abc.abstractmethod
    def quantize(self, entry: KVCacheEntry) -> KVCacheEntry:
        r"""Returns ``entry`` in this storage format.

        Args:
            entry: Key and value projections as computed by attention.
        """


@KVCacheFormat.register(None)
class Unquantized(KVCacheFormat):
    r"""Stores key/value projections as they are."""

    def quantize(self, entry: KVCacheEntry) -> KVCacheEntry:  # noqa: D102
        return entry._apply_tensor(lambda tensor: tensor.contiguous())


@KVCacheFormat.register("fp8_per_head")
class Float8PerHead(KVCacheFormat):
    r"""Per-head FP8 (E4M3) key/value cache format with keys smoothed as in the
    `"SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference
    Acceleration" <https://arxiv.org/abs/2410.02367>`_ paper.

    Each head has one FP32 scale. Keys are smoothed by subtracting their mean
    over rows per head and channel before quantization.
    This leaves attention unchanged, since softmax is invariant to a shift
    shared by all keys of a query, and spends FP8's range on the differences
    between keys.
    """

    def quantize(self, entry: KVCacheEntry) -> KVCacheEntry:  # noqa: D102
        key, value = cast(Tensor, entry.key), cast(Tensor, entry.value)
        mean = key.mean(dim=-3, keepdim=True, dtype=torch.float32)
        key = Float8Tensor.quantize(key - mean.to(key.dtype), dim=(-3, -1))
        value = Float8Tensor.quantize(value, dim=(-3, -1))  # [..., 1, H, 1]
        entry = entry._replace(key=key, value=value)
        return entry._apply_tensor(lambda tensor: tensor.contiguous())


@KVCacheFormat.register("int8_key_fp8_value")
class Int8KeyFloat8Value(KVCacheFormat):
    """Quantizes keys to INT8 and values to FP8 (E4M3).

    Keys share one FP32 scale per head and block of 64 keys, and values one
    per head and channel that maps them to at most 2.25 in magnitude.
    Dequantized keys lack their mean over rows per head and channel, which
    softmax attention ignores.
    """

    block_size: ClassVar[int] = 64

    def quantize(self, entry: KVCacheEntry) -> KVCacheEntry:  # noqa: D102
        key, value = cast(Tensor, entry.key), cast(Tensor, entry.value)
        value = value.detach()
        key = (
            key.detach()
            .transpose(-3, -2)
            .clone(memory_format=torch.contiguous_format)
        )  # [..., H, KV, C]
        key -= key.mean(dim=-2, keepdim=True, dtype=torch.float32).to(key)
        n, padding = key.size(-2), -key.size(-2) % self.block_size
        amax = key.new_zeros(*key.size()[:-2], n + padding, dtype=torch.float)
        amax[..., :n] = key.abs().amax(dim=-1)  # [..., H, KV']
        scale = amax.unflatten(-1, (-1, self.block_size)).amax(dim=-1)
        scale = scale.div_(127).clamp_min_(1e-12)  # [..., H, KV' / 64]
        rows = scale.repeat_interleave(self.block_size, dim=-1)[..., :n]
        qkey = key.div_(rows[..., None]).round_().to(torch.int8)

        # Attention sums 64 weighted values in FP16, finite for values <= 2.25:
        fp8_value = Float8Tensor.quantize(
            value,
            dim=-3,
            scale=value.abs().amax(dim=-3, keepdim=True) / 2.25,
        )
        qvalue = fp8_value.qdata.new_zeros(
            *value.size()[:-3], *value.size()[-2:], n + padding
        )  # [..., H, C, KV']
        qvalue[..., :n] = fp8_value.qdata.movedim(-3, -1)

        return entry._replace(
            key=Int8Tensor(
                qdata=qkey.transpose(-3, -2),  # [..., KV, H, C]
                scale=scale.transpose(-2, -1)[..., None],
                block_size=self.block_size,
            ),
            value=Float8Tensor(
                qdata=qvalue[..., :n].movedim(-1, -3),  # [..., KV, H, C]
                scale=fp8_value.scale,  # [..., 1, H, C]
            ),
        )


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
