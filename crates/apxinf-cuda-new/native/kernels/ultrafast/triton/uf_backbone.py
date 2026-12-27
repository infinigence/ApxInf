# SPDX-License-Identifier: Apache-2.0
# Adapted from UltraFast Embodied. See VENDOR.md for changes.
import triton
import triton.language as tl


@triton.jit
def _qknorm(X, Q, K, C, S):
    p = tl.program_id(0)
    row = p // 3
    h = p % 3
    j = tl.arange(0, 64)
    heads = tl.arange(0, 8)
    ptr = X + row * 4096 + h * 1024 + heads[:, None] * 128 + j[None, :]
    lo = tl.load(ptr).to(tl.float32)
    hi = tl.load(ptr + 64).to(tl.float32)
    r = tl.rsqrt(tl.sum(lo * lo + hi * hi, 1) * (1.0 / 128) + 1e-6)
    w = tl.where(h < 2, tl.load(Q + j), tl.load(K + j)).to(tl.float32)
    z = tl.where(h < 2, tl.load(Q + j + 64), tl.load(K + j + 64)).to(tl.float32)
    a = (
        ((lo * r[:, None]).to(tl.bfloat16).to(tl.float32) * w[None, :])
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    b = (
        ((hi * r[:, None]).to(tl.bfloat16).to(tl.float32) * z[None, :])
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    cs = tl.load(C + row * 128 + j).to(tl.float32)
    sn = tl.load(S + row * 128 + j).to(tl.float32)
    u = (a * cs[None, :]).to(tl.bfloat16).to(tl.float32) - (b * sn[None, :]).to(
        tl.bfloat16
    ).to(tl.float32)
    v = (b * cs[None, :]).to(tl.bfloat16).to(tl.float32) + (a * sn[None, :]).to(
        tl.bfloat16
    ).to(tl.float32)
    tl.store(ptr, u)
    tl.store(ptr + 64, v)


@triton.jit
def _gate(X, Y):
    i = tl.program_id(0)
    j = tl.arange(0, 1024)
    off = (i // 6) * 12288 + i % 6 * 1024 + j
    a = tl.load(X + off).to(tl.float32)
    b = tl.load(X + off + 6144)
    tl.store(Y + i * 1024 + j, (a * tl.sigmoid(a)).to(tl.bfloat16) * b)


@triton.jit
def _inject(X, Deep, I, L: tl.constexpr):
    pid = tl.program_id(0)
    j = tl.arange(0, 1024)
    row = tl.load(I + pid // 2)
    if (row < 0) | (row >= L):
        return
    off = row * 2048 + (pid % 2) * 1024 + j
    x = tl.load(X + off)
    t = tl.load(Deep + pid * 1024 + j)
    tl.store(X + off, x + t)


@triton.jit
def _vision_qkv(
    X,
    W,
    B,
    C,
    S,
    U,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    sw: tl.constexpr,
    G: tl.constexpr = 4,
    P: tl.constexpr = 2,
    MODE: tl.constexpr = 0,
):
    i = tl.program_id(0)
    mi = i % (512 // M) if sw else i // (3072 // N)
    ni = i // (512 // M) if sw else i % (3072 // N)
    m = mi * M + tl.arange(0, M)
    n = ni * N + tl.arange(0, N)
    k = tl.arange(0, K)
    acc = tl.full((M, N), 0.0, tl.float32)
    for i in range(1024 // K):
        x = tl.load(X + m[:, None] * 1024 + k[None, :])
        w = tl.load(W + n[:, None] * 1024 + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
        k += K
    b = tl.load(B + n).to(tl.float32)
    v = (acc + b[None, :]).to(tl.bfloat16)
    if ni < (2048 // N):
        d = tl.arange(0, N // 2)
        j = m[:, None] * 64 + (d % 32)[None, :]
        c = tl.load(C + j).to(tl.float32)
        s = tl.load(S + j).to(tl.float32)
        aa, bb = tl.split(
            tl.permute(tl.reshape(v, (M, N // (2 * P), 2, P)), (0, 1, 3, 2)).reshape(
                M, N // 2, 2
            )
        )
        a = aa.to(tl.float32)
        z = bb.to(tl.float32)
        p = a * c - z * s
        q = z * c + a * s
        if MODE == 0:
            v = (
                tl.permute(tl.reshape(tl.join(p, q), (M, N // 64, 32, 2)), (0, 1, 3, 2))
                .reshape(M, N)
                .to(tl.bfloat16)
            )
        else:
            h = (m // 256)[:, None] * 48 + (ni * (N // 64) + d // 32)[None, :]
            off = (
                ((h // G) * 256 * G + (h % G)) * 64
                + (m % 256)[:, None] * 64 * G
                + (d % 32)[None, :]
            )
            tl.store(U + off, p)
            tl.store(U + off + 32, q)
            return
    h = (m // 256)[:, None] * 48 + (n // 64)[None, :]
    tl.store(
        U
        + ((h // G) * 256 * G + (h % G)) * 64
        + (m % 256)[:, None] * 64 * G
        + (n % 64)[None, :],
        v,
    )


@triton.jit
def _out(
    X,
    W,
    B,
    U,
    KK: tl.constexpr,
    NN: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    sw: tl.constexpr,
):
    i = tl.program_id(0)
    mi = i % (512 // M) if sw else i // (NN // N)
    ni = i // (512 // M) if sw else i % (NN // N)
    m = mi * M + tl.arange(0, M)
    n = ni * N + tl.arange(0, N)
    k = tl.arange(0, K)
    acc = tl.full((M, N), 0.0, tl.float32)
    for i in range(KK // K):
        x = tl.load(X + m[:, None] * KK + k[None, :])
        w = tl.load(W + n[:, None] * KK + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
        k += K
    b = tl.load(B + n).to(tl.float32)
    v = (acc + b[None, :]).to(tl.bfloat16)
    tl.store(U + m[:, None] * NN + n[None, :], v)
