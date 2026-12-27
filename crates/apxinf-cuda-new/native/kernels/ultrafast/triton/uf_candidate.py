# SPDX-License-Identifier: Apache-2.0
# Adapted from UltraFast Embodied. See VENDOR.md for changes.
import triton
import triton.language as tl


@triton.jit
def _adaptive(X, A, Step, Out, N: tl.constexpr, B: tl.constexpr):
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
    tl.store(Out + i * N + j, y, m)
