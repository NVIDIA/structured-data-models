# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Set-transformer modules for structured tensor models."""

from __future__ import annotations

import math
from typing import Any, Literal, overload

import torch
from torch import Tensor
from torch.nn import Parameter

from sdm.cache import KVCacheEntry
from sdm.nn import TransformerBlock
from sdm.nn.attention import _AttentionState
from sdm.nn.attention_backend import _output_dtype


class InducedTransformerBlock(torch.nn.Module):
    r"""Transformer block using learned inducing points.

    Introduced in the `"Set Transformer: A Framework for Attention-based
    Permutation-Invariant Neural Networks"
    <https://arxiv.org/abs/1810.00825>`_ paper, the block routes attention
    through a small set of :math:`M` learned inducing points, reducing the cost
    of attending a query of size :math:`Q` to a key/value context of size
    :math:`K` from :math:`O(Q \cdot K)` to :math:`O((Q + K) \cdot M)`:

    .. math::

        H = \mathrm{InducingBlock}_1(I, \mathrm{key\_value}), \quad
        \mathrm{out} = \mathrm{OutputBlock}_2(\mathrm{query}, H),

    where :math:`I` are the learned inducing points and :math:`H` are the
    inducing points after attending to the key/value elements. Passing
    ``key_value=None`` recovers the induced self-attention block (ISAB).

    Args:
        channels: The number of input and output channels.
        num_inducing_points: The number of learned inducing points :math:`M`.
        inducing_block: The :class:`TransformerBlock` that updates the learned
            inducing points from key/value context.
        output_block: The :class:`TransformerBlock` that updates the input
            queries from the induced context.
        device: The device.
        dtype: The dtype.
    """

    def __init__(
        self,
        channels: int,
        num_inducing_points: int,
        inducing_block: TransformerBlock,
        output_block: TransformerBlock,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.inducing_block = inducing_block
        self.output_block = output_block

        self.inducing_points = Parameter(
            torch.empty(num_inducing_points, channels, **factory_kwargs)
        )
        torch.nn.init.trunc_normal_(self.inducing_points, std=0.02)

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        *,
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
        *,
        return_key_value: Literal[True],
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
        *,
        return_key_value: bool,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]: ...

    def forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., KV]
        *,
        return_key_value: bool = False,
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
                If omitted, ``query`` is used for induced self-attention.
            seqused_key_value: Valid key/value lengths with shape ``[...]`` and
                :external+torch:ref:`torch.int32 <dtype-doc>` dtype.
            attn_mask: Boolean attention mask with shape ``[..., KV]``.
                Entries set to ``True`` participate in attention.
            return_key_value: Whether to return the computed key and value
                projections for the final attention site alongside the output.
                The final attention backend selects the cache format.
            batch_size_limit: Maximum number of batch elements processed at
                once.
            out: The output tensor.

        Returns:
            Tensor with shape ``[..., Q, C]`` when ``return_key_value`` is
            ``False``. Otherwise, a tuple of the output tensor and a
            :class:`~sdm.cache.KVCacheEntry`.
        """
        if not isinstance(key_value, KVCacheEntry):
            if key_value is None:
                key_value = query
            if attn_mask is not None:
                attn_mask = attn_mask[..., None, None, :]  # [..., 1, 1, KV]
            key_value = self.inducing_block(
                query=self.inducing_points,  # [M, C]
                key_value=key_value,  # [..., KV, C]
                seqused_key_value=seqused_key_value,  # [...]
                attn_mask=attn_mask,  # [..., 1, 1, KV]
                batch_size_limit=batch_size_limit,
            )  # [..., M, C]
        return self.output_block(
            query=query,  # [..., Q, C]
            key_value=key_value,  # [..., M, C]
            return_key_value=return_key_value,
            batch_size_limit=batch_size_limit,
            out=out,
        )  # [..., Q, C]

    def _partial_induce(
        self,
        key_value: Tensor,  # [..., KV, C]
        state: _AttentionState | None,  # [..., M, Hq, C // Hq]
        *,
        key_len: int,
        batch_size_limit: int | Literal["auto"] | None = None,
    ) -> _AttentionState:  # [..., M, Hq, C // Hq]
        # Folds one chunk of the keys and values into the attention of the
        # inducing points, scaling queries for the `key_len` keys of all
        # chunks. Keys have no positions, masks or padding. Inference only.
        batch_shape = key_value.size()[:-2]
        batch_size = math.prod(batch_shape)
        if batch_size_limit == "auto":
            batch_size_limit = self.inducing_block.auto_batch_size_limit(
                device=key_value.device,
                element_size=_output_dtype(key_value).itemsize,
                query_length=self.inducing_points.size(-2),
                key_value_length=key_value.size(-2),
            )
        if batch_size_limit is None or batch_size <= batch_size_limit:
            return self.inducing_block._partial(
                query=self.inducing_points,  # [M, C]
                key_value=key_value,  # [..., KV, C]
                state=state,  # [..., M, Hq, C // Hq]
                key_len=key_len,
            )

        key_value = key_value.flatten(0, -3)  # [B, KV, C]
        if state is not None:
            state = _AttentionState(
                out=state.out.flatten(0, -4),  # [B, M, Hq, C // Hq]
                lse=state.lse.flatten(0, -3),  # [B, M, Hq]
            )
        flat_state: _AttentionState | None = None
        for start in range(0, batch_size, batch_size_limit):
            end = start + batch_size_limit
            chunk = self.inducing_block._partial(
                query=self.inducing_points,  # [M, C]
                key_value=key_value[start:end],  # [b, KV, C]
                state=None
                if state is None
                else _AttentionState(
                    out=state.out[start:end],
                    lse=state.lse[start:end],
                ),
                key_len=key_len,
            )  # [b, M, Hq, C // Hq]
            if flat_state is None:
                flat_state = _AttentionState._make(
                    t.new_empty(batch_size, *t.size()[1:]) for t in chunk
                )
            flat_state.out[start:end] = chunk.out
            flat_state.lse[start:end] = chunk.lse
        assert flat_state is not None
        return _AttentionState._make(
            t.unflatten(0, batch_shape) for t in flat_state
        )

    def _finish_induce(
        self,
        state: _AttentionState,  # [..., M, Hq, C // Hq]
        *,
        return_key_value: Literal[True, "temporary"] = True,
    ) -> KVCacheEntry:  # [..., M, Hkv, C // Hq]
        # The key/value entry that `forward` returns for the whole context,
        # up to rounding and except for query scales, from the state over all
        # chunks.
        induced = self.inducing_block._finish(
            query=self.inducing_points,  # [M, C]
            state=state,  # [..., M, Hq, C // Hq]
        )  # [..., M, C]
        # An empty query leaves only the key and value projections:
        _, entry = self.output_block(
            query=induced[..., :0, :],  # [..., 0, C]
            key_value=induced,  # [..., M, C]
            return_key_value=return_key_value,
        )
        return entry
