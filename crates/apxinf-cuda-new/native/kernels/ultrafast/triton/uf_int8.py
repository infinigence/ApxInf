# SPDX-License-Identifier: Apache-2.0
# Adapted from UltraFast Embodied. See VENDOR.md for changes.
import triton
import triton.language as tl


@triton.jit
def _mm(
    X,
    W,
    A,
    B,
    Bias,
    Res,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
    G: tl.constexpr,
):
    p = tl.program_id(0)
    if S == 0:
        m = (p // (N // BN)) * BM + tl.arange(0, BM)
        n = p % (N // BN) * BN + tl.arange(0, BN)
    else:
        m = (p % tl.cdiv(M, BM)) * BM + tl.arange(0, BM)
        n = (p // tl.cdiv(M, BM)) * BN + tl.arange(0, BN)
    j = tl.arange(0, BK)
    # Mask unfilled rows instead of routing them all to the first row.
    x = X + m[:, None] * K + j[None, :]
    w = W + ((n // G) * (K * G) + (n % G) * BK)[:, None] + j[None, :]
    acc = tl.full([BM, BN], 0, tl.int32)
    for i in range(K // BK):
        l = tl.load(x, m[:, None] < M, 0)
        r = tl.load(w)
        acc = tl.dot(l, tl.trans(r), acc, out_dtype=tl.int32)
        x += BK
        w += BK * G
    a = tl.load(A + m, m < M, 0.0)
    b = tl.load(B + n)
    v = acc.to(tl.float32) * a[:, None] * b[None, :]
    if Bias is not None:
        v += tl.load(Bias + n).to(tl.float32)[None, :]
    y = v.to(tl.bfloat16)
    if Res is not None:
        y += tl.load(Res + m[:, None] * N + n[None, :], m[:, None] < M, 0.0)
    tl.store(Y + m[:, None] * N + n[None, :], y, m[:, None] < M)


@triton.jit
def _pieces(
    X,
    W,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    S: tl.constexpr,
):
    i = tl.program_id(0)
    if S == 0:
        m = i // (N // BN * H) * BM + tl.arange(0, BM)
        h = i // (N // BN) % H
        n = i % (N // BN) * BN + tl.arange(0, BN)
    elif S == 1:
        m = i % tl.cdiv(M, BM) * BM + tl.arange(0, BM)
        h = i // tl.cdiv(M, BM) % H
        n = i // (tl.cdiv(M, BM) * H) * BN + tl.arange(0, BN)
    else:
        m = (i // (N // BN)) % tl.cdiv(M, BM) * BM + tl.arange(0, BM)
        h = i // ((N // BN) * tl.cdiv(M, BM))
        n = i % (N // BN) * BN + tl.arange(0, BN)
    j = h * (K // H) + tl.arange(0, BK)
    off = ((n // G) * G * K + (n % G) * BK)[:, None] + ((j // BK) * (G * BK) + j % BK)[
        None, :
    ]
    x = X + m[:, None] * K + j[None, :]
    w = W + off
    a = tl.zeros([BM, BN], tl.int32)
    for i in range(K // (BK * H)):
        l = tl.load(x, m[:, None] < M, 0)
        r = tl.load(w)
        a = tl.dot(l, tl.trans(r), a, out_dtype=tl.int32)
        x += BK
        w += BK * G
    tl.store(Y + h * M * N + m[:, None] * N + n[None, :], a, m[:, None] < M)


@triton.jit
def _fold(
    P,
    A,
    B,
    R,
    Bias,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
):
    pid = tl.program_id(0)
    id = pid * T + tl.arange(0, T)
    v = tl.full([T], 0, tl.int32)
    for j in tl.static_range(H):
        v += tl.load(P + j * M * N + id)
    w = tl.load(B + id % N)
    s = tl.load(A + pid // (N // T))
    t = v.to(tl.float32) * s * w
    if Bias is not None:
        t += tl.load(Bias + id % N).to(tl.float32)
    a = t.to(tl.bfloat16)
    if R is not None:
        a += tl.load(R + id)
    tl.store(Y + id, a)
