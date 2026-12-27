# SPDX-License-Identifier: Apache-2.0
# Adapted from UltraFast Embodied. See VENDOR.md for changes.
import triton
import triton.language as tl
from uf_dit import _hint


@triton.jit
def _cross(
    X,
    W,
    B,
    SW,
    K,
    V,
    Out,
    L: tl.constexpr,
    SK: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    J: tl.constexpr,
    G: tl.constexpr,
    PREFETCH,
    C: tl.constexpr,
):
    if C > 0:  # noqa: SIM102 - constexpr guard before data-dependent branch
        if tl.program_id(1) >= 3:
            _hint(PREFETCH, tl.program_id(0) + (tl.program_id(1) - 3) * 32, C, 1536)
            return
    h = tl.program_id(0)
    m = tl.program_id(1) * M + tl.arange(0, M)
    d = tl.arange(0, 64)
    j = tl.arange(0, N)
    q = tl.arange(0, J)
    s = tl.load(SW) * 0.25
    bias = tl.load(B + h * 48 + d, d < 48, 0.0)
    n = h * 48 + d
    w = W + ((n // G) * 1536 * G + (n % G) * J)[:, None] + q[None, :]
    x = X + m[:, None] * 1536 + q[None, :]
    a = tl.full((M, 64), 0.0, tl.float32)
    for i in range(1536 // J):
        t = tl.load(x, m[:, None] < 41, 0.0)
        u = tl.load(w, d[:, None] < 48, 0.0)
        a = tl.dot(t, tl.trans(u), a)
        w += G * J
        x += J
    y = (a * s + bias[None, :].to(tl.float32)).to(tl.bfloat16)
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
    score = tl.dot(y, tl.trans(k)) * 0.20823509256
    score = tl.where(j[None, :] < L, score, -float("inf"))
    ex = tl.exp2(score - tl.max(score, 1)[:, None])
    z = tl.sum(ex, 1)
    r = tl.dot(ex.to(tl.bfloat16), v) / z[:, None]
    r = r.to(tl.bfloat16).to(tl.float32) * 4.0
    tl.store(
        Out + m[:, None] * 1536 + h * 48 + d[None, :],
        tl.minimum(448.0, tl.maximum(-448.0, r)),
        (m[:, None] < 41) & (d[None, :] < 48),
    )
