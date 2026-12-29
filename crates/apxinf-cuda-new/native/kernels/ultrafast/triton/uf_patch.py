# SPDX-License-Identifier: Apache-2.0
# Adapted from UltraFast Embodied. See VENDOR.md for changes.
import triton
import triton.language as tl


@triton.jit
def _pad(X, Y):
    m = tl.program_id(0)
    i = tl.arange(0, 1024)
    c = i % 8
    v = tl.load(X + (m // 4) * 1536 + c * 512 + (m % 4) * 128 + i // 8, c < 3, 0.0)
    tl.store(Y + m * 1024 + i, v)


@triton.jit
def _proj(X, W, B, P, Y, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // (1024 // BN) * BM + tl.arange(0, BM)
    n = pid % (1024 // BN) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = tl.full([BM, BN], 0.0, tl.float32)
    for i in range(4096 // BK):
        x = tl.load(X + m[:, None] * 4096 + k[None, :])
        w = tl.load(W + n[:, None] * 4096 + k[None, :])
        a = tl.dot(x, tl.trans(w), a)
        k += BK
    idx = m[:, None] * 1024 + n[None, :]
    b = tl.load(B + n)
    pos = tl.load(P + idx)
    v = (a.to(tl.bfloat16) + b[None, :]).to(tl.bfloat16) + pos
    tl.store(Y + idx, v)
