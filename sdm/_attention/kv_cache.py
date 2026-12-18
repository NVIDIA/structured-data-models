# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import NamedTuple, Self, overload

import torch
from torch import Tensor

from sdm.tensor.mixin import DeviceMixin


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

    def dequantize(self, dtype: torch.dtype) -> Tensor:
        # Fused attention kernels require channels with unit stride:
        qdata = self.qdata.to(dtype, memory_format=torch.contiguous_format)
        return qdata.mul_(self.scale)


@dataclass(frozen=True, eq=False)
class _PackedFloat8Value(Float8Tensor):
    # The logical view keeps the row count symbolic. Move the full buffer
    # across devices so copies keep the alignment of every head.
    padded_qdata: Tensor

    def _tensors(self) -> Iterator[Tensor]:
        yield self.padded_qdata
        yield self.scale

    def _apply_tensor(self, fn: Callable[[Tensor], Tensor]) -> Self:
        padded = fn(self.padded_qdata)
        return replace(
            self,
            qdata=padded[..., : self.qdata.size(-3), :, :],
            scale=fn(self.scale),
            padded_qdata=padded,
        )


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

    def dequantize(self, dtype: torch.dtype) -> Tensor:
        scale = self.scale.repeat_interleave(self.block_size, dim=-3)
        # Fused attention kernels require channels with unit stride:
        qdata = self.qdata.to(dtype, memory_format=torch.contiguous_format)
        return qdata.mul_(scale[..., : self.size(-3), :, :])


def _fp8_scale(tensor: Tensor, dim: int | tuple[int, ...]) -> Tensor:
    amax = tensor.abs().amax(dim=dim, keepdim=True).clamp_min(1e-12)
    return amax / 448
