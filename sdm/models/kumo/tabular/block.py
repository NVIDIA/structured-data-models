# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101

from collections.abc import Callable
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import GELU, Linear, Sequential

from sdm.nn import QueryScaling, RMSNorm, RotaryEmbedding, TransformerBlock

_rms_norm_pair: (
    Callable[[Tensor, Tensor, Tensor, int, float], tuple[Tensor, Tensor]]
    | None
) = None
try:
    from sdm._kernels.triton.rms_norm_pair import rms_norm_pair
except ImportError:
    pass
else:
    _rms_norm_pair = rms_norm_pair


class _RoPERMSNorm(Sequential):
    def forward(self, input: Tensor) -> Tensor:  # noqa: A002
        rope, norm = self
        return norm(input, rope=rope)


class KumoTabularTransformerBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        query_scaling: QueryScaling | None,
        rope: RotaryEmbedding | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        query_transforms: list[torch.nn.Module] = []
        key_transforms: list[torch.nn.Module] = []
        if rope is not None:
            query_transforms.append(rope)
            key_transforms.append(rope)
        query_transforms.append(
            RMSNorm(
                channels // num_heads,
                eps=1e-6,
                elementwise_affine=False,
                **factory_kwargs,
            )
        )
        key_transforms.append(
            RMSNorm(
                channels // num_heads,
                eps=1e-6,
                elementwise_affine=False,
                **factory_kwargs,
            )
        )

        mlp = Sequential(
            RMSNorm(channels, **factory_kwargs),
            Linear(channels, 2 * channels, **factory_kwargs),
            GELU(),
            Linear(2 * channels, channels, **factory_kwargs),
        )
        torch.nn.init.zeros_(cast(Linear, mlp[-1]).weight)
        torch.nn.init.zeros_(cast(Linear, mlp[-1]).bias)

        transform = Sequential if rope is None else _RoPERMSNorm
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=mlp,
            query_norm=RMSNorm(channels, **factory_kwargs),
            key_value_norm=RMSNorm(channels, **factory_kwargs),
            query_transform=transform(*query_transforms),
            key_transform=transform(*key_transforms),
            query_scaling=query_scaling,
            **factory_kwargs,
        )

    def _forward_row_inplace(
        self, rows: Tensor, query_tokens: int, seqused_key_value: Tensor | None
    ) -> Tensor:
        # Construct both views from the same buffer before either norm.
        query = (
            rows
            if query_tokens == rows.size(-2)
            else rows[..., :query_tokens, :]
        )
        query_norm = self.query_norm
        kv_norm = self.key_value_norm
        if (
            _rms_norm_pair is not None
            and torch.compiler.is_dynamo_compiling()
            and not torch.is_grad_enabled()
            and rows.is_cuda
            and rows.dtype == torch.bfloat16
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and rows.size(-1) == 256
            and rows.is_contiguous()
            and rows.numel() > 0
            and 0 < query_tokens <= rows.size(-2)
            and type(query_norm) is RMSNorm
            and type(kv_norm) is RMSNorm
            and query_norm.normalized_shape
            == kv_norm.normalized_shape
            == (256,)
            and query_norm.eps == kv_norm.eps
            and query_norm.weight is not None
            and kv_norm.weight is not None
            and query_norm.weight.dtype
            == kv_norm.weight.dtype
            == torch.float32
            and query_norm.weight.device
            == kv_norm.weight.device
            == rows.device
            and not self._forward_pre_hooks
            and not self._forward_hooks
            and not query_norm._forward_pre_hooks
            and not query_norm._forward_hooks
            and not kv_norm._forward_pre_hooks
            and not kv_norm._forward_hooks
        ):
            eps = (
                torch.finfo(torch.float32).eps
                if query_norm.eps is None
                else query_norm.eps
            )
            return cast(
                Tensor,
                self._forward(
                    query=query,
                    key_value=rows,
                    seqused_key_value=seqused_key_value,
                    out=query,
                    normalized_inputs=_rms_norm_pair(
                        rows,
                        query_norm.weight,
                        kv_norm.weight,
                        query_tokens,
                        eps,
                    ),
                ),
            )
        return self(
            query=query,
            key_value=rows,
            seqused_key_value=seqused_key_value,
            batch_size_limit="auto",
            out=query,
        )

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        length = max(query_length, key_value_length or 0)
        return 8 * length * element_size * self.attn.q_dim


if __name__ == "__main__":
    from sdm.nn import LogScale
    from sdm.testing.memory import benchmark_transformer_block_memory_peak

    benchmark_transformer_block_memory_peak(
        block=lambda channels, num_heads: KumoTabularTransformerBlock(
            channels=channels,
            num_heads=num_heads,
            query_scaling=LogScale(num_heads=num_heads),
        ),
        channels_and_heads=[(256, 4), (512, 4)],
    )
