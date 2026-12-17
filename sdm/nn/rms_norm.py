# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm._kernels import rms_norm_cast
from sdm.nn.rope import PlanarRotation


class RMSNorm(torch.nn.RMSNorm):
    """A :class:`torch.nn.RMSNorm` that dispatches to an efficient kernel."""

    def forward(
        self,
        x: Tensor,
        rotation: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply optional rotary embeddings before normalization.

        Args:
            x: Input with shape ``[..., C]``, or ``[..., S, H, C]`` with
                rotary embeddings, where ``S`` is the sequence length,
                ``H`` is the number of heads, and ``C`` is channels per head.
            rotation: Optional rotation cosines and sines applied to the
                input as by ``PlanarRotation("split_half")``.
        """
        if (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and not torch.is_grad_enabled()
            and x.dtype in {torch.float16, torch.bfloat16, torch.float32}
            and x.shape[-1:] == self.normalized_shape
            and (
                self.weight is None
                or self.weight.dtype
                in {torch.float16, torch.bfloat16, torch.float32}
            )
        ):
            cos_sin: tuple[Tensor, Tensor] | None = None
            if rotation is not None:
                cos, sin = rotation  # [S, 1, C // 2]
                if (
                    not torch.compiler.is_compiling()
                    and cos.dim() == 3
                    and cos.size(-2) == 1
                    and cos.size(0) == x.size(-3)
                    and 2 * cos.size(-1) == x.size(-1)
                ):
                    cos_sin = (
                        cos.squeeze(-2).to(x.dtype),
                        sin.squeeze(-2).to(x.dtype),
                    )
                else:
                    x = PlanarRotation.rotate(x, rotation)
            eps = (
                self.eps
                if self.eps is not None
                else torch.finfo(torch.float32).eps
            )
            return rms_norm_cast(x, self.weight, eps, rope=cos_sin)
        if rotation is not None:
            x = PlanarRotation.rotate(x, rotation)
        return super().forward(x)
