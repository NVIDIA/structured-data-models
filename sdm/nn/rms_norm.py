# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm._kernels import rms_norm_cast
from sdm.nn.rope import _rotate


class RMSNorm(torch.nn.RMSNorm):
    """A :class:`torch.nn.RMSNorm` that dispatches to an efficient kernel."""

    @staticmethod
    def casts_to_autocast(x: Tensor) -> bool:
        """Whether normalizing ``x`` may return the autocast dtype."""
        return (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and not torch.is_grad_enabled()
        )

    def forward(
        self,
        x: Tensor,
        rotation: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply an optional split-half rotation before normalization.

        Args:
            x: Input with shape ``[..., C]``, or ``[..., S, H, C]`` with a
                rotation, where ``S`` is the sequence length, ``H`` is the
                number of heads, and ``C`` is channels per head.
            rotation: Optional cosines and sines of rotation angles applied
                to the input with the ``"split_half"`` layout of
                :class:`~sdm.nn.PlanarRotation`.
        """
        if (
            self.casts_to_autocast(x)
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
                cos, sin = rotation  # [S, 1, C // 2] for the fused kernel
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
                    x = _rotate(x, rotation, layout="split_half")
            eps = (
                self.eps
                if self.eps is not None
                else torch.finfo(torch.float32).eps
            )
            return rms_norm_cast(x, self.weight, eps, rope=cos_sin)
        if rotation is not None:
            x = _rotate(x, rotation, layout="split_half")
        return super().forward(x)
