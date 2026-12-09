# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

import itertools
import math
from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import Embedding, Linear, ModuleList, Parameter

from sdm._memory import rows_per_chunk
from sdm.cache import Cache, KVCacheEntry, KVCacheFormat
from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.models.kumo.tabular.cell_embedding import CellEmbedding
from sdm.nn import (
    AttentionState,
    GatedLogScale,
    InducedTransformerBlock,
    LogScale,
    RMSNorm,
    RotaryEmbedding,
)
from sdm.nn.attention import _new_like
from sdm.nn.attention_backend import AttentionBackend
from sdm.offload import HostWorkspace, OffloadedTensor


class RowEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        group_size: int,
        num_frequencies: int,
        num_inducing_points: int,
        num_readout_tokens: int,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.channels = channels

        self.cell_embedding = CellEmbedding(
            channels=channels,
            group_size=group_size,
            num_frequencies=num_frequencies,
            **factory_kwargs,
        )

        self.y_emb: torch.nn.Module | None = None
        self.y_lin: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_lin = Linear(1, channels, bias=False, **factory_kwargs)

        self.readout_token = Parameter(
            torch.empty(num_readout_tokens, channels, **factory_kwargs)
        )
        torch.nn.init.trunc_normal_(self.readout_token, std=0.02)

        rope = RotaryEmbedding(
            channels=channels // num_heads,
            layout="split_half",
            theta=100_000,
            requires_grad=False,
            **factory_kwargs,
        )

        self.col_blocks = ModuleList(
            InducedTransformerBlock(
                channels=channels,
                num_inducing_points=num_inducing_points,
                inducing_block=KumoTabularTransformerBlock(
                    channels=channels,
                    num_heads=num_heads,
                    query_scaling=LogScale(
                        num_heads=num_heads,
                        **factory_kwargs,
                    ),
                    attention_backend=attention_backend,
                    **factory_kwargs,
                ),
                output_block=KumoTabularTransformerBlock(
                    channels=channels,
                    num_heads=num_heads,
                    query_scaling=None,
                    attention_backend=attention_backend,
                    **factory_kwargs,
                ),
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.row_blocks = ModuleList(
            KumoTabularTransformerBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=GatedLogScale(
                    channels=channels // num_heads,
                    num_heads=num_heads,
                    hidden_channels=64,
                    **factory_kwargs,
                ),
                rope=rope,
                attention_backend=attention_backend,
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(channels, **factory_kwargs)

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        *,
        cache: Cache | None = None,
        num_columns: Tensor | None = None,
        train_size: Tensor | None = None,
        offload: HostWorkspace | None = None,
    ) -> Tensor:  # [..., R, K * D]

        if offload is not None:
            out = self._forward_offload(
                x=x,
                y=y,
                categorical_mask=categorical_mask,
                cache=cache,
                workspace=offload,
            )
            return self.norm(out).flatten(-2)

        *B, R, C = x.size()
        R_train = y.size(-1)
        K = self.readout_token.size(-2)
        D = self.channels
        row_key_lengths = (
            None
            if num_columns is None
            else (K + num_columns).unsqueeze(-1).to(torch.int32)
        )

        buffer: Tensor | None = None
        if torch.is_grad_enabled() or train_size is not None:
            x = self.cell_embedding(
                x=x,
                categorical_mask=categorical_mask,
                train_size=R_train if train_size is None else train_size,
                num_columns=num_columns,
                cache=cache,
            )  # [..., R, C, D]
        else:
            dtype = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else x.dtype
            )
            try:
                buffer = torch.empty(
                    (*B, R, K + C, D),
                    device=x.device,
                    dtype=dtype,
                )
            except torch.OutOfMemoryError as error:
                if cache is None or not cache.is_replaying:
                    nbytes = math.prod(B) * R * (K + C) * D * dtype.itemsize
                    error.add_note(
                        "The per-row activations of the context need "
                        f"{nbytes / 2**30:.1f} GiB. Pass offload=True to fit "
                        "or to the one-shot call to keep them in host memory; "
                        "see Offloading in the in-context learning guide."
                    )
                raise
            buffer[..., :K, :] = self.readout_token.to(buffer.dtype)
            x = self.cell_embedding(
                x=x,
                categorical_mask=categorical_mask,
                train_size=R_train if train_size is None else train_size,
                num_columns=num_columns,
                cache=cache,
                batch_size_limit="auto",
                out=buffer[..., K:, :],
            )

        if y.numel() > 0:
            y_emb = self._embed_labels(y)  # [..., R_train, 1, D]
            if train_size is not None:
                context = torch.arange(R_train, device=y.device)
                context = context < train_size[..., None]
                y_emb = y_emb.masked_fill(~context[..., None, None], 0)
            x[..., :R_train, :, :] += y_emb.to(x.dtype)

        if buffer is not None:
            x = x.transpose(-2, -3)  # [..., C, R, D]

        for i, (col_block, row_block) in enumerate(
            zip(self.col_blocks, self.row_blocks)
        ):
            if buffer is None:
                if i > 0:
                    readout_token, x = x.split([K, x.size(-2) - K], dim=-2)
                    readout_token = readout_token.clone()
                else:
                    readout_token = self.readout_token
                    readout_token = readout_token.view(*(1,) * len(B), 1, K, D)
                    readout_token = readout_token.expand(*B, R, K, D)
                x = x.transpose(-2, -3)  # [..., C, R, D]

            key = f"row_embedding.col_block{i}"
            result = col_block(
                query=x,
                key_value=cast(KVCacheEntry, cache[key])
                if cache is not None and cache.is_replaying
                else x[..., :R_train, :],
                seqused_key_value=None
                if train_size is None
                else train_size.unsqueeze(-1),
                return_key_value=cache is not None and cache.is_recording,
                kv_cache_format=None
                if cache is None
                else cache.kv_cache_format.get("row_embedding"),
                batch_size_limit="auto",
                out=None if buffer is None else x,
            )

            if cache is not None and cache.is_recording:
                x, entry = result
                # The estimators (-3) and the columns (-1) of the table in
                # keys and values of shape `[E, C, I, H, D]`.
                cache._record(key, entry, dims={-3: -5, -1: -4})
            else:
                x = result
            del result

            if buffer is None:
                x = torch.cat(
                    [readout_token.to(x.dtype), x.transpose(-2, -3)],
                    dim=-2,
                )
                x = row_block(
                    query=x[..., :K, :]
                    if i == len(self.row_blocks) - 1
                    else x,
                    key_value=x,
                    seqused_key_value=row_key_lengths,
                    batch_size_limit="auto",
                )
            else:
                buffer = row_block(
                    query=buffer[..., :K, :]
                    if i == len(self.row_blocks) - 1
                    else buffer,
                    key_value=buffer,
                    seqused_key_value=row_key_lengths,
                    batch_size_limit="auto",
                    out=buffer[..., :K, :]
                    if i == len(self.row_blocks) - 1
                    else buffer,
                )

        return self.norm(buffer if buffer is not None else x).flatten(-2)

    def _embed_labels(
        self,
        y: Tensor,  # [..., R_train]
    ) -> Tensor:  # [..., R_train, 1, D]
        if self.y_emb is not None:
            return self.y_emb(y).unsqueeze(-2)
        assert self.y_lin is not None
        return self.y_lin(y.unsqueeze(-1)).unsqueeze(-2)

    def _forward_offload(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        cache: Cache | None,
        workspace: HostWorkspace,
    ) -> Tensor:  # [..., R, K, D]
        # Every row depends only on itself given the keys and values of the
        # column blocks, which the context rows build in passes over a token
        # table in host memory. Leading indices, such as estimators and class
        # codes, run one at a time on the same table.
        *B, R, C = x.size()
        R_train = y.size(-1)
        K = self.readout_token.size(-2)
        D = self.channels
        readout = x.new_empty(
            (*B, R, K, D),
            dtype=torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype,
        )
        impute_mean = self.cell_embedding.impute_mean(
            x=x,
            train_size=R_train,
            cache=cache,
        )  # [..., 1, C]
        categorical_mask = categorical_mask.expand(*B, C)
        recording = cache is not None and cache.is_recording
        kv_cache_format = None
        if cache is not None:
            kv_cache_format = cache.kv_cache_format.get("row_embedding")

        step = rows_per_chunk(
            rows=R,
            row_bytes=(K + C) * D * readout.dtype.itemsize,
            device=x.device,
        )

        recorded: list[KVCacheEntry] = []
        with OffloadedTensor(
            rows=R_train,
            row_shape=(K + C, D),
            dtype=readout.dtype,
            device=x.device,
            workspace=workspace,
            rows_per_chunk=step,
        ) as table:
            for index in itertools.product(*map(range, B)):
                entries = self._embed_context(
                    table=table,
                    x=x[index][:R_train],
                    y=y[index],
                    categorical_mask=categorical_mask[index],
                    impute_mean=impute_mean[index],
                    kv_cache_format=kv_cache_format,
                    out=readout[index][:R_train],
                )
                self._replay_rows(
                    x=x[index][R_train:],
                    categorical_mask=categorical_mask[index],
                    impute_mean=impute_mean[index],
                    entries=entries,
                    step=step,
                    out=readout[index][R_train:],
                )
                if recording:
                    if not recorded:
                        # Keep the memory layout of quantized keys and values:
                        recorded = [
                            entry._apply_tensor(
                                lambda t: _new_like(
                                    t[None], math.prod(B)
                                ).view(*B, *t.size())
                            )
                            for entry in entries
                        ]
                    for full, entry in zip(recorded, entries, strict=True):
                        for tensor, part in zip(
                            full._tensors(), entry._tensors(), strict=True
                        ):
                            tensor[index] = part
                del entries

        if cache is not None and recording:
            for i, entry in enumerate(recorded):
                # The estimators (-3) and the columns (-1) of the table in
                # keys and values of shape `[E, C, I, H, D]`.
                cache._record(
                    f"row_embedding.col_block{i}",
                    entry,
                    dims={-3: -5, -1: -4},
                )
        return readout

    def _embed_context(
        self,
        table: OffloadedTensor,  # [R, K + C, D]
        x: Tensor,  # [R, C]
        y: Tensor,  # [R]
        categorical_mask: Tensor,  # [C]
        impute_mean: Tensor,  # [1, C]
        kv_cache_format: KVCacheFormat | None,
        out: Tensor,  # [R, K, D]
    ) -> list[KVCacheEntry]:  # [C, M, H, D // H] per layer
        # Column block `p` summarizes the rows after row block `p - 1`, so the
        # rows take L + 1 passes: pass 0 embeds them, pass `p` runs layer
        # `p - 1`, and each pass but the last folds the rows into the summary
        # of column block `p`. The last pass writes only the readout tokens.
        R = x.size(0)
        K = self.readout_token.size(-2)
        L = len(self.col_blocks)
        col_blocks = cast(Sequence[InducedTransformerBlock], self.col_blocks)

        entries: list[KVCacheEntry] = []
        for p in range(L + 1):
            state: AttentionState | None = None
            for rows, tokens in table.chunks(load=p > 0, store=p < L):
                # [N, K + C, D]
                if p == 0:
                    self._embed_rows(
                        x=x[rows],
                        categorical_mask=categorical_mask,
                        impute_mean=impute_mean,
                        tokens=tokens,
                    )
                    y_emb = self._embed_labels(y[rows])  # [N, 1, D]
                    tokens[:, K:, :] += y_emb.to(tokens.dtype)
                else:
                    self._apply_layer(
                        i=p - 1,
                        tokens=tokens,
                        entry=entries[p - 1],
                        out=out[rows] if p == L else None,
                    )
                if p < L:
                    state = col_blocks[p].partial_induce(
                        key_value=tokens[:, K:, :].transpose(0, 1),
                        state=state,
                        key_len=R,
                        batch_size_limit="auto",
                    )  # [C, M, H, D // H]
            if p < L:
                assert state is not None
                entries.append(
                    col_blocks[p].finish_induce(
                        state,
                        kv_cache_format=kv_cache_format,
                    )
                )
        return entries

    def _replay_rows(
        self,
        x: Tensor,  # [R, C]
        categorical_mask: Tensor,  # [C]
        impute_mean: Tensor,  # [1, C]
        entries: Sequence[KVCacheEntry],
        step: int,
        out: Tensor,  # [R, K, D]
    ) -> None:
        # Given the keys and values of the column blocks, chunks of rows run
        # through all layers in turn.
        R, C = x.size()
        K = self.readout_token.size(-2)
        D = self.channels
        buffer = x.new_empty((min(step, R), K + C, D), dtype=out.dtype)
        for start in range(0, R, step):
            end = min(start + step, R)
            tokens = buffer[: end - start]  # [N, K + C, D]
            self._embed_rows(
                x=x[start:end],
                categorical_mask=categorical_mask,
                impute_mean=impute_mean,
                tokens=tokens,
            )
            for i, entry in enumerate(entries):
                self._apply_layer(
                    i=i,
                    tokens=tokens,
                    entry=entry,
                    out=out[start:end] if i == len(entries) - 1 else None,
                )

    def _embed_rows(
        self,
        x: Tensor,  # [..., N, C]
        categorical_mask: Tensor,  # [..., C]
        impute_mean: Tensor,  # [..., 1, C]
        tokens: Tensor,  # [..., N, K + C, D]
    ) -> None:
        # Writes the readout tokens and the cell embeddings of the rows.
        K = self.readout_token.size(-2)
        tokens[..., :K, :] = self.readout_token.to(tokens.dtype)
        self.cell_embedding(
            x=x,
            categorical_mask=categorical_mask,
            impute_mean=impute_mean,
            batch_size_limit="auto",
            out=tokens[..., K:, :],
        )

    def _apply_layer(
        self,
        i: int,
        tokens: Tensor,  # [..., N, K + C, D]
        entry: KVCacheEntry,  # [..., C, M, H, D // H]
        out: Tensor | None,  # [..., N, K, D]
    ) -> None:
        # Runs layer `i` on the tokens with the keys and values of its column
        # block. Given `out`, the row block writes only the readout tokens to
        # `out`; otherwise, it updates all tokens in place.
        K = self.readout_token.size(-2)
        cells = tokens[..., K:, :].transpose(-2, -3)  # [..., C, N, D]
        self.col_blocks[i](
            query=cells,
            key_value=entry,
            batch_size_limit="auto",
            out=cells,
        )
        self.row_blocks[i](
            query=tokens if out is None else tokens[..., :K, :],
            key_value=tokens,
            batch_size_limit="auto",
            out=tokens if out is None else out,
        )
