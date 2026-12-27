# SPDX-License-Identifier: Apache-2.0
# Adapted from UltraFast Embodied. See VENDOR.md for changes.
import triton
import triton.language as tl


@triton.jit
def _hint(W, i, C: tl.constexpr, D: tl.constexpr):
    j = i * 128 + tl.arange(0, 128)
    a = j * 128
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1]; mov.b32 $0, 0;",
        constraints="=r,l",
        args=[W + a],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _preff(X, Y, N: tl.constexpr, B: tl.constexpr, W=None, C: tl.constexpr = 0):
    if C > 0:  # noqa: SIM102 - constexpr guard before data-dependent branch
        if tl.program_id(0) >= 41:
            _hint(W, tl.program_id(0) - 41, C, 1536)
            return
    i = tl.program_id(0)
    j = tl.arange(0, B)
    x = tl.load(X + i * N + j, (j < N) & (i < 41), 0.0).to(tl.float32)
    d = tl.where(j < N, x - tl.sum(x, 0) / N, 0.0)
    x = d * tl.rsqrt(tl.sum(d * d, 0) / N + 1.0e-5)
    tl.store(Y + i * N + j, x * 8.0, j < N)


@triton.jit
def _ada8(
    X, A, Step, Out, N: tl.constexpr, B: tl.constexpr, W=None, C: tl.constexpr = 0
):
    if C > 0:  # noqa: SIM102 - constexpr guard before data-dependent branch
        if tl.program_id(0) >= 41:
            _hint(W, tl.program_id(0) - 41, C, 1536)
            return
    i = tl.program_id(0)
    j = tl.arange(0, B)
    k = tl.load(Step) & 3
    m = j < N
    x = tl.load(X + i * N + j, m, 0.0).to(tl.float32)
    d = tl.where(m, x - tl.sum(x, 0) / N, 0.0)
    r = tl.rsqrt(tl.sum(d * d, 0) / N + 1.0e-5)
    scale = tl.load(A + (2 * k) * N + j, m, 0.0).to(tl.float32)
    shift = tl.load(A + (2 * k + 1) * N + j, m, 0.0).to(tl.float32)
    norm = (d * r).to(tl.bfloat16).to(tl.float32)
    y = (norm * scale).to(tl.bfloat16).to(tl.float32) + shift
    z = y.to(tl.bfloat16).to(tl.float32) * 4.0
    tl.store(Out + i * N + j, tl.maximum(-448.0, tl.minimum(448.0, z)), m)


@triton.jit
def _sdpa8(
    Q,
    K,
    V,
    Out,
    L: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    W=None,
    C: tl.constexpr = 0,
):
    if C > 0:  # noqa: SIM102 - constexpr guard before data-dependent branch
        if tl.program_id(1) >= 3:
            _hint(W, tl.program_id(0) + (tl.program_id(1) - 3) * 32, C, 1536)
            return
    h = tl.program_id(0)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    j = tl.arange(0, BN)
    d = tl.arange(0, 64)
    q = tl.load(
        Q + m[:, None] * SQ + h * 48 + d[None, :],
        (m[:, None] < 41) & (d[None, :] < 48),
        0.0,
    )
    k = tl.load(
        K + j[:, None] * SK + h * 48 + d[None, :],
        (j[:, None] < L) & (d[None, :] < 48),
        0.0,
    )
    v = tl.load(
        V + j[:, None] * SK + h * 48 + d[None, :],
        (j[:, None] < L) & (d[None, :] < 48),
        0.0,
    )
    score = tl.dot(q, tl.trans(k)) * 0.20823509256
    score = tl.where(j[None, :] < L, score, -float("inf"))
    ex = tl.exp2(score - tl.max(score, 1)[:, None])
    z = tl.sum(ex, 1)
    a = tl.dot(ex.to(tl.bfloat16), v) / z[:, None]
    a = a.to(tl.bfloat16).to(tl.float32) * 4.0
    tl.store(
        Out + m[:, None] * 1536 + h * 48 + d[None, :],
        tl.minimum(448.0, tl.maximum(-448.0, a)),
        (m[:, None] < 41) & (d[None, :] < 48),
    )


@triton.jit
def _merge_norm(
    P, R, Bias, SW, Y, A, Step, Out, W, C: tl.constexpr, PART: tl.constexpr = 3
):
    i = tl.program_id(0)
    if C > 0:  # noqa: SIM102 - constexpr guard before data-dependent branch
        if i >= 41:
            _hint(W, i - 41, C, 1536)
            return
    j = tl.arange(0, 2048)
    m = j < 1536
    k = tl.load(Step) & 3
    p = i * 1536 + j
    s = tl.load(SW) * 0.25
    v = tl.load(P + p, m, 0.0)
    if PART == 3:
        v += tl.load(P + p + 41 * 1536, m, 0.0)
        v += tl.load(P + p + 82 * 1536, m, 0.0)
    r = tl.load(R + p, m, 0.0).to(tl.float32)
    b = tl.load(Bias + j, m, 0.0).to(tl.float32)
    x = (v * s + (r + b)).to(tl.bfloat16)
    tl.store(Y + p, x, m)
    t = x.to(tl.float32)
    d = tl.where(m, t - tl.sum(t, 0) * (1.0 / 1536), 0.0)
    a = tl.rsqrt(tl.sum(d * d, 0) * (1.0 / 1536) + 1e-5)
    scale = tl.load(A + 2 * k * 1536 + j, m, 0.0).to(tl.float32)
    shift = tl.load(A + (2 * k + 1) * 1536 + j, m, 0.0).to(tl.float32)
    n = (d * a).to(tl.bfloat16).to(tl.float32)
    y = (n * scale).to(tl.bfloat16).to(tl.float32) + shift
    z = y.to(tl.bfloat16).to(tl.float32) * 4.0
    tl.store(Out + p, tl.maximum(-448.0, tl.minimum(448.0, z)), m)
