# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor
from torch.nested._internal.nested_tensor import NestedTensor

from sdm.prior import HP, Correlated, LogUniform
from sdm.prior.kumo.tabular.converter import CategoricalConverter
from sdm.prior.kumo.tabular.functions import RandomFunction
from sdm.prior.kumo.tabular.root import RootSampler
from sdm.prior.kumo.tabular.util import random_weight, standardize


class SoftmaxCategoricalConverter(CategoricalConverter):
    r"""Softmax-based categorical converter.

    Computes ``logits = a * standardize(x) + log(w + 1e-4)`` per column
    with ``a ~ LogUniform(0.1, 10)`` controlling class separation and
    ``log(w + 1e-4)`` encoding per-class imbalance via a random weight
    vector ``w``. By default the output class is sampled from the softmax
    distribution; ``sample_categories=False`` instead takes
    ``argmax(logits)`` along ``k``.

    Args:
        output_mode: Feedback mode.
            - ``'identity'``: return the input unchanged.
            - ``'index'``: return the repeated category index.
            - ``'embedding'``: return random category embedding.
        sample_categories: Whether to sample rather than take the argmax.
        temperature: Fixed or sampled logit multiplier; defaults to the
            correlated LogUniform distribution above.
        argmax_prob: Probability of overriding ``sample_categories`` with
            the argmax under a class bias floored at ``-argmax_bias_floor``.
        argmax_bias_floor: Magnitude of the bias floor; ``None`` draws
            ``LogUniform(0.5, 6.0)`` per batch under its own Correlated
            regime shared across columns.
        root_sampler: Sampler for category embeddings. Required when
            ``output_mode`` selects ``'embedding'``.
        random_fn: Function applied to category embeddings. Required when
            ``output_mode`` selects ``'embedding'``.
    """

    def __init__(
        self,
        output_mode: str | HP[str],
        sample_categories: bool | HP[bool] = True,
        temperature: HP[float] | Correlated[float] | float | None = None,
        argmax_prob: float = 0.0,
        argmax_bias_floor: HP[float] | Correlated[float] | None = None,
        *,
        root_sampler: RootSampler | None = None,
        random_fn: RandomFunction | None = None,
    ) -> None:
        if not 0.0 <= argmax_prob <= 1.0:
            raise ValueError("'argmax_prob' must be between 0 and 1")
        self.output_mode = HP.from_value(output_mode)
        self.sample_categories = HP.from_value(sample_categories)
        self.argmax_prob = argmax_prob
        self.argmax_bias_floor = (
            argmax_bias_floor
            if argmax_bias_floor is not None
            else Correlated(
                LogUniform(0.5, 6.0),
                key="SoftmaxCategoricalConverter.bias_floor",
            )
        )
        self.temperature = HP.from_value(
            temperature
            if temperature is not None
            else Correlated(
                LogUniform(0.1, 10.0),
                key="SoftmaxCategoricalConverter.temperature",
            )
        )
        self._root_sampler = root_sampler
        self._random_fn = random_fn

    def forward(  # noqa: D102
        self,
        slices: Tensor,  # [num_cols, num_categories, batch_size, num_rows]
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        x = slices
        x_in = x
        offsets: Tensor | None = None
        count: Tensor | None = None
        mask: Tensor | None = None
        if isinstance(x, NestedTensor):
            offsets = x.offsets()
            count = offsets.diff()
            max_k = x._max_seqlen
            x = x.to_padded_tensor(0.0)  # [:, :max_k]
            mask = torch.arange(max_k, device=x.device) < count.view(-1, 1)
            mask = mask.view(x.size(0), max_k, 1, 1)

        # Each logit channel is standardized over rows. Padded category
        # channels are masked below and therefore do not affect real channels.
        x, _ = standardize(x, dim=-1)

        num_cols, max_k, batch_size, _ = x.size()

        a = (
            self.temperature.sample_batch(
                size=(batch_size, num_cols),
                generator=generator,
            )
            .to(x.dtype)
            .transpose(0, 1)
            .view(num_cols, 1, batch_size, 1)
        )
        w = (
            random_weight(
                size=(num_cols, batch_size, max_k),
                dtype=x.dtype,
                generator=generator,
            )
            .transpose(1, 2)
            .unsqueeze(-1)
        )  # [num_cols, max_k, batch_size, 1]
        b = (w + 1e-4).log()

        sample_categories = self.sample_categories.sample(generator=generator)
        if self.argmax_prob > 0.0 and bool(
            torch.rand((), device=x.device, generator=generator)
            < self.argmax_prob
        ):
            # Deterministic labels; the floor keeps every class reachable
            # instead of letting a large negative bias starve it.
            sample_categories = False
            floor = (
                self.argmax_bias_floor.sample_batch(
                    size=(batch_size, num_cols),
                    generator=generator,
                )
                .to(x.dtype)
                .transpose(0, 1)
                .view(num_cols, 1, batch_size, 1)
            )
            b = torch.maximum(b, -floor)

        logits = a * x + b
        if sample_categories:
            # Upstream random functions deliberately explore numerically
            # extreme regimes. Argmax happens to tolerate a non-finite logit,
            # but softmax propagates it across the whole row and multinomial
            # rejects the probabilities. Keep only the sampling path total;
            # the explicit argmax path remains unchanged for compatibility.
            # Apply the ragged mask afterwards so padded categories remain
            # truly impossible to sample.
            logits = torch.nan_to_num(logits, nan=0.0)

        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))

        # Permute `k` to the last dim so reduction/sampling reads contiguous
        # memory:
        logits = logits.permute(0, 2, 3, 1).contiguous()
        if sample_categories:
            probabilities = torch.softmax(logits, dim=-1)
            out = torch.multinomial(
                probabilities.view(-1, max_k),
                num_samples=1,
                replacement=True,
                generator=generator,
            ).view(num_cols, batch_size, -1)
        else:
            out = logits.argmax(dim=-1)

        output_mode = self.output_mode.sample(generator=generator)
        if output_mode == "identity":
            return out, x_in

        if output_mode == "index":
            mod = out.to(x.dtype).unsqueeze(1).expand(-1, max_k, -1, -1)
        else:
            assert output_mode == "embedding"
            assert self._root_sampler is not None, (
                "output_mode='embedding' requires root_sampler"
            )
            assert self._random_fn is not None, (
                "output_mode='embedding' requires random_fn"
            )
            cardinalities = (
                count.tolist() if count is not None else [max_k] * num_cols
            )
            mods = []
            for c, k in enumerate(cardinalities):
                z = torch.stack(
                    [
                        self._random_fn.forward(
                            x=self._root_sampler.sample(
                                num_rows=k, channels=k, generator=generator
                            ),
                            out_channels=k,
                            generator=generator,
                        )
                        for _ in range(batch_size)
                    ]
                )
                index = out[c].unsqueeze(-1).expand(-1, -1, k)
                mods.append(z.gather(dim=1, index=index).permute(2, 0, 1))

            if offsets is not None:
                mod = torch.nested.nested_tensor_from_jagged(
                    values=torch.cat(mods), offsets=offsets
                )
            else:
                mod = torch.stack(mods)

        if (
            offsets is not None
            and count is not None
            and not isinstance(mod, NestedTensor)
        ):
            mask = torch.arange(max_k, device=x.device)
            mask = mask.view(1, -1) < count.view(-1, 1)  # [C, max_k]
            mod = torch.nested.nested_tensor_from_jagged(
                values=mod[mask],
                offsets=offsets,
            )

        return out, mod
