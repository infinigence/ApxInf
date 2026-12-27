# SPDX-License-Identifier: Apache-2.0
# Adapted from UltraFast Embodied. See VENDOR.md for changes.
import triton
import triton.language as tl


@triton.jit
def _encode(X, W, T, Step, Y, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    i = tl.program_id(0)
    s = tl.load(Step) & 3
    m = i // (1536 // BN) * BM + tl.arange(0, BM)
    n = i % (1536 // BN) * BN + tl.arange(0, BN)
    t = tl.load(T + s * 61440 + n)
    k = tl.arange(0, BK)
    a = tl.full([BM, BN], 0.0, tl.float32)
    for h in range(tl.cdiv(132, BK)):
        x = tl.load(
            X + m[:, None] * 132 + k[None, :],
            (m[:, None] < 40) & (k[None, :] < 132),
            0.0,
        )
        w = tl.load(W + n[:, None] * 132 + k[None, :], k[None, :] < 132, 0.0)
        a = tl.dot(x, tl.trans(w), a)
        k += BK
    v = (a.to(tl.bfloat16) + t[None, :]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + m[:, None] * 1536 + n[None, :], v * tl.sigmoid(v), m[:, None] < 40)


@triton.jit
def _fc(
    X,
    W,
    B,
    Y,
    Pos,
    State,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    OP: tl.constexpr,
    BIAS: tl.constexpr,
):
    i = tl.program_id(0)
    if OP == 1:  # noqa: SIM102 - constexpr guard before data-dependent branch
        if i >= tl.cdiv(M, BM) * tl.cdiv(N, BN):
            j = (i - tl.cdiv(M, BM) * tl.cdiv(N, BN)) * 128 + tl.arange(0, 128)
            tl.store(Y + j, tl.load(State + j))
            return
    m = i // tl.cdiv(N, BN) * BM + tl.arange(0, BM)
    n = i % tl.cdiv(N, BN) * BN + tl.arange(0, BN)
    b = tl.load(B + n, n < N, 0.0)
    k = tl.arange(0, BK)
    a = tl.full([BM, BN], 0.0, tl.float32)
    for _ in range(K // BK):
        x = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < M, 0.0)
        w = tl.load(W + n[:, None] * K + k[None, :], n[:, None] < N, 0.0)
        a = tl.dot(x, tl.trans(w), a)
        k += BK
    off = m[:, None] * N + n[None, :]
    v = (a + b[None, :].to(tl.float32)).to(tl.bfloat16)
    if not BIAS:
        v = (a.to(tl.bfloat16) + b[None, :]).to(tl.bfloat16)
    if OP == 1:
        p = tl.load(Pos + off, m[:, None] < M, 0.0)
        v += p
        off += 1536
    if OP == 2:
        v = tl.maximum(v, 0.0)
    if OP == 3 and BIAS:
        v = a.to(tl.bfloat16) + b[None, :]
    tl.store(Y + off, v, (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _euler(X, V, Y):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    a = tl.load(X + i, i < 5280, 0.0)
    v = tl.load(V + i, i < 5280, 0.0)
    tl.store(Y + i, a.to(tl.float32) + v.to(tl.float32) * 0.25, i < 5280)
