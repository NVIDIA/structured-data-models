# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Set-transformer modules for structured tensor models."""

from __future__ import annotations

import math
from typing import Any, Literal, overload

import torch
from torch import Tensor
from torch.nn import Parameter

from sdm.cache import KVCacheEntry, KVCacheFormat
from sdm.nn import AttentionState, TransformerBlock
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
        kv_cache_format: KVCacheFormat | None = None,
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
        kv_cache_format: KVCacheFormat | None = None,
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
        kv_cache_format: KVCacheFormat | None = None,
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
        kv_cache_format: KVCacheFormat | None = None,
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
            kv_cache_format: The storage format of the returned key and value
                projections. Attention uses the stored values, as when
                replaying them.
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
            kv_cache_format=kv_cache_format,
            batch_size_limit=batch_size_limit,
            out=out,
        )  # [..., Q, C]

    def partial_induce(
        self,
        key_value: Tensor,  # [..., KV, C]
        state: AttentionState | None = None,  # [..., M, Hq, C // Hq]
        *,
        key_len: int | Tensor,
        batch_size_limit: int | Literal["auto"] | None = None,
    ) -> AttentionState:  # [..., M, Hq, C // Hq]
        r"""Folds one chunk of the key/value context into the attention of
        the inducing points.

        Folding all chunks of a context and passing the state to
        :meth:`finish_induce` induces a context that exceeds device memory
        one chunk at a time. Keys have no positions, masks or padding.
        Inference only.

        Args:
            key_value: One chunk of the key/value tensor with shape
                ``[..., KV, C]``.
            state: The state over the previous chunks. ``None`` starts from
                no keys.
            key_len: The number of key/value elements over all chunks, as an
                ``int`` or a tensor with shape ``[..., 1]``.
            batch_size_limit: Maximum number of batch elements processed at
                once.

        Returns:
            The :class:`~sdm.nn.AttentionState` of the inducing points over
            the keys of ``state`` and ``key_value``, with output shape
            ``[..., M, Hq, C // Hq]``, where ``M`` is the number of inducing
            points and ``Hq`` the number of query heads.
        """  # noqa: D205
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
        if isinstance(key_len, Tensor):
            key_len = key_len.expand(*batch_shape, 1).flatten(0, -2)  # [B, 1]
        if state is not None:
            state = AttentionState(
                out=state.out.flatten(0, -4),  # [B, M, Hq, C // Hq]
                lse=state.lse.flatten(0, -3),  # [B, M, Hq]
            )
        flat_state: AttentionState | None = None
        for start in range(0, batch_size, batch_size_limit):
            end = start + batch_size_limit
            chunk = self.inducing_block._partial(
                query=self.inducing_points,  # [M, C]
                key_value=key_value[start:end],  # [b, KV, C]
                state=None
                if state is None
                else AttentionState(
                    out=state.out[start:end],
                    lse=state.lse[start:end],
                ),
                key_len=key_len[start:end]
                if isinstance(key_len, Tensor)
                else key_len,
            )  # [b, M, Hq, C // Hq]
            if flat_state is None:
                flat_state = AttentionState._make(
                    t.new_empty(batch_size, *t.size()[1:]) for t in chunk
                )
            flat_state.out[start:end] = chunk.out
            flat_state.lse[start:end] = chunk.lse
        assert flat_state is not None
        return AttentionState._make(
            t.unflatten(0, batch_shape) for t in flat_state
        )

    def finish_induce(
        self,
        state: AttentionState,  # [..., M, Hq, C // Hq]
        *,
        kv_cache_format: KVCacheFormat | None = None,
    ) -> KVCacheEntry:  # [..., M, Hkv, C // Hq]
        r"""Returns the key/value entry of the induced context from the state
        of :meth:`partial_induce` over all chunks.

        The entry equals, up to rounding, the one that :meth:`forward` returns
        with ``return_key_value=True`` for the whole context, except for query
        scales, which :meth:`forward` takes from its query. Passing it to
        :meth:`forward` as ``key_value`` applies the block.

        Args:
            state: The :class:`~sdm.nn.AttentionState` over all chunks.
            kv_cache_format: The storage format of the key and value
                projections.

        Returns:
            A :class:`~sdm.cache.KVCacheEntry` with key and value projections
            of shape ``[..., M, Hkv, C // Hq]``, where ``Hkv`` is the number
            of key/value heads.
        """  # noqa: D205
        induced = self.inducing_block._finish(
            query=self.inducing_points,  # [M, C]
            state=state,  # [..., M, Hq, C // Hq]
        )  # [..., M, C]
        # An empty query leaves only the key and value projections:
        _, entry = self.output_block(
            query=induced[..., :0, :],  # [..., 0, C]
            key_value=induced,  # [..., M, C]
            return_key_value=True,
            kv_cache_format=kv_cache_format,
        )
        return entry
