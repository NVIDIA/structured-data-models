# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Yeo-Johnson likelihood and golden search for CUDA power fitting."""

import math
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


@triton.jit
def _divide(value, divisor):
    if value.dtype == tl.float32:
        return tl.div_rn(value, divisor)
    return value / divisor


@triton.jit
def _trial_moments(signed_log, present, candidate, eps: tl.constexpr):
    magnitude = tl.abs(signed_log)
    positive = signed_log >= 0
    exponent = tl.where(positive, candidate, 2.0 - candidate)
    near_zero = tl.abs(exponent) < eps
    divisor = tl.where(near_zero, 1.0, exponent)
    power = _divide(libdevice.expm1(divisor * magnitude), divisor)
    value = tl.where(near_zero, magnitude, power)
    value = tl.where(positive, value, -value)
    count = tl.sum(present.to(tl.int32), axis=0).to(signed_log.dtype)
    mean = _divide(
        tl.sum(tl.where(present, value, 0.0), axis=0), tl.maximum(count, 1.0)
    )
    centered = tl.where(present, value - mean, 0.0)
    m2 = tl.sum(centered * centered, axis=0)
    return count, mean, m2


@triton.jit
def _merge_moments(count_a, mean_a, m2_a, count_b, mean_b, m2_b):
    # Combining centered moments avoids cancellation in E[x²] - E[x]².
    count = count_a + count_b
    fraction_b = _divide(count_b, tl.maximum(count, 1.0))
    delta = mean_b - mean_a
    mean = mean_a + delta * fraction_b
    m2 = m2_a + m2_b + delta * delta * count_a * fraction_b
    mean = tl.where(count_a == 0, mean_b, tl.where(count_b == 0, mean_a, mean))
    m2 = tl.where(count_a == 0, m2_b, tl.where(count_b == 0, m2_a, m2))
    return count, mean, m2


@triton.jit
def _score(candidate, jacobian, count, m2, tiny: tl.constexpr):
    variance = _divide(m2, tl.maximum(count, 1.0))
    valid = (variance >= tiny) & (variance < float("inf"))
    loglike = libdevice.log(variance) * (-count * 0.5)
    loglike += (candidate - 1.0) * jacobian
    return tl.where(valid, loglike, -float("inf"))


@triton.jit
def _trial(
    signed_log,
    present,
    candidate,
    jacobian,
    eps: tl.constexpr,
    tiny: tl.constexpr,
):
    count, _, m2 = _trial_moments(signed_log, present, candidate, eps)
    return _score(candidate, jacobian, count, m2, tiny)


@triton.jit
def _choose(left, right, c, d, fc, fd, invphi: tl.constexpr):
    choose_right = fc < fd
    left = tl.where(choose_right, c, left)
    right = tl.where(choose_right, right, d)
    span = (right - left) * invphi
    next_c = tl.where(choose_right, d, right - span)
    next_d = tl.where(choose_right, left + span, c)
    return left, right, next_c, next_d, choose_right


@triton.jit
def _persistent_fit(
    logs,
    left_ptr,
    right_ptr,
    jacobians,
    output,
    rows,
    tile_rows: tl.constexpr,
    steps: tl.constexpr,
    invphi: tl.constexpr,
    eps: tl.constexpr,
    tiny: tl.constexpr,
):
    column = tl.program_id(0)
    left = tl.load(left_ptr + column)
    right = tl.load(right_ptr + column)
    if left != right:
        i = tl.arange(0, tile_rows)
        signed_log = tl.load(
            logs + column.to(tl.int64) * rows + i, i < rows, other=float("nan")
        )
        present = signed_log == signed_log
        signed_log = tl.where(present, signed_log, 0.0)
        jacobian = tl.load(jacobians + column)
        span = (right - left) * invphi
        c = right - span
        d = left + span
        fc = _trial(signed_log, present, c, jacobian, eps, tiny)
        fd = _trial(signed_log, present, d, jacobian, eps, tiny)

        for _ in range(steps):
            left, right, c, d, choose_right = _choose(
                left, right, c, d, fc, fd, invphi
            )
            candidate = tl.where(choose_right, d, c)
            score = _trial(signed_log, present, candidate, jacobian, eps, tiny)
            fc, fd = (
                tl.where(choose_right, fd, score),
                tl.where(choose_right, score, fc),
            )

    tl.store(output + column, (left + right) * 0.5)


@triton.jit
def _trial_partials(
    logs,
    state,
    moments,
    rows,
    tiles,
    field: tl.constexpr,
    tile_rows: tl.constexpr,
    eps: tl.constexpr,
):
    column = tl.program_id(0)
    tile = tl.program_id(1)
    active = tl.load(state + column * 8) != tl.load(state + column * 8 + 1)
    offset = (column.to(tl.int64) * tiles + tile) * 3
    if active:
        candidate = tl.load(state + column * 8 + field)
        i = tile * tile_rows + tl.arange(0, tile_rows)
        signed_log = tl.load(
            logs + column.to(tl.int64) * rows + i, i < rows, other=float("nan")
        )
        present = signed_log == signed_log
        signed_log = tl.where(present, signed_log, 0.0)
        count, mean, m2 = _trial_moments(signed_log, present, candidate, eps)
        tl.store(moments + offset, count)
        tl.store(moments + offset + 1, mean)
        tl.store(moments + offset + 2, m2)
    else:
        tl.store(moments + offset, 0)
        tl.store(moments + offset + 1, 0)
        tl.store(moments + offset + 2, 0)


@triton.jit
def _update_search(
    state,
    jacobians,
    moments,
    output,
    tiles,
    tile_partials: tl.constexpr,
    phase: tl.constexpr,
    final: tl.constexpr,
    invphi: tl.constexpr,
    tiny: tl.constexpr,
):
    column = tl.program_id(0)
    base = state + 8 * column
    left = tl.load(base)
    right = tl.load(base + 1)
    if left == right:
        if final:
            tl.store(output + column, left)
    else:
        i = tl.arange(0, tile_partials)
        offsets = (column.to(tl.int64) * tiles + i) * 3
        partial_count = tl.load(moments + offsets, i < tiles, other=0)
        partial_mean = tl.load(moments + offsets + 1, i < tiles, other=0)
        partial_m2 = tl.load(moments + offsets + 2, i < tiles, other=0)
        count, _, m2 = tl.reduce(
            (partial_count, partial_mean, partial_m2),
            axis=0,
            combine_fn=_merge_moments,
        )
        # Fields c, d, and next-point are 2, 3, and 6, respectively.
        candidate = tl.load(base + phase)
        score = _score(candidate, tl.load(jacobians + column), count, m2, tiny)
        if phase == 2:
            tl.store(base + 4, score)
        elif final:
            tl.store(output + column, (left + right) * 0.5)
        else:
            fc = tl.load(base + 4)
            fd = tl.load(base + 5)
            if phase == 3:
                fd = score
            else:
                was_right = tl.load(base + 7) != 0.0
                fc, fd = (
                    tl.where(was_right, fd, score),
                    tl.where(was_right, score, fc),
                )
            c = tl.load(base + 2)
            d = tl.load(base + 3)
            left, right, c, d, choose_right = _choose(
                left, right, c, d, fc, fd, invphi
            )
            tl.store(base, left)
            tl.store(base + 1, right)
            tl.store(base + 2, c)
            tl.store(base + 3, d)
            tl.store(base + 4, fc)
            tl.store(base + 5, fd)
            tl.store(base + 6, tl.where(choose_right, d, c))
            tl.store(base + 7, choose_right.to(left.dtype))


def optimize_power_lambdas(
    inp: Tensor,
    left: Tensor,
    right: Tensor,
    steps: int,
) -> Tensor:
    rows = inp.size(-2)
    signed_log = inp.abs().log1p_().copysign_(inp)
    jacobian = signed_log.nansum(dim=-2, keepdim=True).contiguous()
    logs = signed_log.transpose(-2, -1).contiguous()
    del signed_log
    columns = left.numel()
    output = torch.empty_like(left, memory_format=torch.contiguous_format)
    eps, tiny = torch.finfo(inp.dtype).eps, torch.finfo(inp.dtype).tiny
    invphi = (math.sqrt(5) - 1) / 2

    with torch.cuda.device(inp.device):
        if rows <= 2048:
            cast(Any, _persistent_fit)[(columns,)](
                logs,
                left.contiguous(),
                right.contiguous(),
                jacobian,
                output,
                rows,
                tile_rows=triton.next_power_of_2(rows),
                steps=steps,
                invphi=invphi,
                eps=eps,
                tiny=tiny,
                enable_fp_fusion=False,
                num_warps=4,
            )
            return output

        tile_rows = 1024
        tiles = triton.cdiv(rows, tile_rows)
        lower, upper = left.flatten(), right.flatten()
        span = (upper - lower) * invphi
        state = inp.new_empty((columns, 8))
        state[:, :4] = torch.stack(
            (lower, upper, upper - span, lower + span), dim=1
        )
        moments = inp.new_empty((columns, tiles, 3))
        for iteration in range(steps + 2):
            field = 2 if iteration == 0 else 3 if iteration == 1 else 6
            cast(Any, _trial_partials)[(columns, tiles)](
                logs,
                state,
                moments,
                rows,
                tiles,
                field=field,
                tile_rows=tile_rows,
                eps=eps,
                enable_fp_fusion=False,
                num_warps=4,
            )
            cast(Any, _update_search)[(columns,)](
                state,
                jacobian,
                moments,
                output,
                tiles,
                tile_partials=triton.next_power_of_2(tiles),
                phase=field,
                final=iteration == steps + 1,
                invphi=invphi,
                tiny=tiny,
                enable_fp_fusion=False,
                num_warps=4,
            )
        return output
