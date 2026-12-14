# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _normalize128(x, W, B, EPS: tl.constexpr, FMA: tl.constexpr):
    c = tl.arange(0, 128)
    delta = x - tl.sum(x, 1)[:, None] / 128  # ty: ignore[invalid-argument-type]
    norm = delta * tl.rsqrt(tl.sum(delta * delta, 1) / 128 + EPS)[:, None]  # ty: ignore[invalid-argument-type]
    weight = tl.load(W + c)[None, :].to(tl.float32)
    if B is not None:
        bias = tl.load(B + c)[None, :].to(tl.float32)
        norm = tl.fma(norm, weight, bias) if FMA else norm * weight + bias
    else:
        norm *= weight
    return norm.to(tl.float16)


@triton.jit
def _cross_attention_block(
    X,
    K,
    V,
    NW,
    NB,
    QW,
    QB,
    OW,
    OB,
    MW,
    MB,
    W1,
    B1,
    W2,
    B2,
    Y,
    R: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    EPS: tl.constexpr,
    MEPS: tl.constexpr,
    BM: tl.constexpr,
):
    tiles = tl.cdiv(R, BM)  # ty: ignore[invalid-argument-type]
    batch = (tl.program_id(0) // tiles).to(tl.int64)
    r = ((tl.program_id(0) % tiles) * BM + tl.arange(0, BM)).to(tl.int64)
    c = tl.arange(0, 128)
    x = tl.load(
        X + (batch * R + r[:, None]) * 128 + c[None, :], r[:, None] < R, 0
    ).to(tl.float32)
    n = _normalize128(x, NW, NB, EPS, True)  # ty: ignore[invalid-argument-type]
    w = tl.load(QW + c[:, None] + c[None, :] * 128).to(tl.float16)
    q = tl.dot(n, w)
    if QB is not None:
        q += tl.load(QB + c)[None, :].to(tl.float16).to(tl.float32)
    # [BM, C] -> [H, BM, D].
    q = q.to(tl.float16).reshape((BM, 8, 16)).trans(1, 0, 2)
    h = tl.arange(0, 8)
    i = tl.arange(0, 64)
    d = tl.arange(0, 16)
    # Recompute the second score tile after finding the global maximum.
    k1 = tl.load(
        K
        + batch * K0
        + (64 + i)[None, :, None] * K1
        + h[:, None, None] * 16
        + d[None, None, :],
        volatile=True,
    )
    score1 = tl.dot(q, k1.trans(0, 2, 1)) * (0.25 * 1.4426950408889634)
    max1 = tl.max(score1, 2)  # ty: ignore[invalid-argument-type]
    k0 = tl.load(
        K
        + batch * K0
        + i[None, :, None] * K1
        + h[:, None, None] * 16
        + d[None, None, :]
    )
    score0 = tl.dot(q, k0.trans(0, 2, 1)) * (0.25 * 1.4426950408889634)
    maximum = tl.maximum(max1, tl.max(score0, 2))  # ty: ignore[invalid-argument-type]
    p0 = tl.exp2(score0 - maximum[:, :, None])
    denom = tl.sum(p0, 2)  # ty: ignore[invalid-argument-type]
    v0 = tl.load(
        V
        + batch * K0
        + i[None, :, None] * K1
        + h[:, None, None] * 16
        + d[None, None, :]
    )
    acc = tl.dot(p0.to(tl.float16), v0)
    k1 = tl.load(
        K
        + batch * K0
        + (64 + i)[None, :, None] * K1
        + h[:, None, None] * 16
        + d[None, None, :],
        volatile=True,
    )
    score1 = tl.dot(q, k1.trans(0, 2, 1)) * (0.25 * 1.4426950408889634)
    p1 = tl.exp2(score1 - maximum[:, :, None])
    denom += tl.sum(p1, 2)  # ty: ignore[invalid-argument-type]
    v1 = tl.load(
        V
        + batch * K0
        + (64 + i)[None, :, None] * K1
        + h[:, None, None] * 16
        + d[None, None, :]
    )
    acc = tl.dot(p1.to(tl.float16), v1, acc)
    a = (acc / denom[:, :, None]).to(tl.float16)
    # [H, BM, D] -> [BM, C] for the output projection.
    a = a.trans(1, 0, 2).reshape((BM, 128))
    w = tl.load(OW + c[:, None] + c[None, :] * 128).to(tl.float16)
    projected = tl.dot(a, w)
    if OB is not None:
        projected += tl.load(OB + c)[None, :].to(tl.float16).to(tl.float32)
    # Reload the residual to shorten its register lifetime through attention.
    original = tl.load(
        X + (batch * R + r[:, None]) * 128 + c[None, :],
        r[:, None] < R,
        0,
        volatile=True,
    ).to(tl.float32)
    residual = (projected.to(tl.float16).to(tl.float32) + original).to(
        tl.float16
    )
    n = _normalize128(residual.to(tl.float32), MW, MB, MEPS, False)  # ty: ignore[invalid-argument-type]
    hidden_col = tl.arange(0, 256)
    kk = tl.arange(0, 32)
    total = tl.full((BM, 256), 0, tl.float32)
    for part in tl.static_range(4):
        idx = part * 32 + kk
        nx = tl.gather(n, tl.broadcast_to(idx[None, :], (BM, 32)), 1)
        w = tl.load(W1 + hidden_col[None, :] * 128 + idx[:, None]).to(
            tl.float16
        )
        total = tl.dot(nx, w, total)
    if B1 is not None:
        total += (
            tl.load(B1 + hidden_col)[None, :].to(tl.float16).to(tl.float32)
        )
    z = total.to(tl.float16).to(tl.float32)
    hidden = (0.5 * z * (1 + libdevice.erf(z * 0.7071067811865476))).to(
        tl.float16
    )
    out = tl.full((BM, 128), 0, tl.float32)
    kk2 = tl.arange(0, 32)
    for part in tl.static_range(8):
        idx = part * 32 + kk2
        hx = tl.gather(hidden, tl.broadcast_to(idx[None, :], (BM, 32)), 1)
        w = tl.load(W2 + c[None, :] * 256 + idx[:, None]).to(tl.float16)
        out = tl.dot(hx, w, out)
    if B2 is not None:
        out += tl.load(B2 + c)[None, :].to(tl.float16).to(tl.float32)
    out = out.to(tl.float16).to(tl.float32) + residual.to(tl.float32)
    tl.store(
        Y + (batch * R + r[:, None]) * 128 + c[None, :], out, r[:, None] < R
    )
