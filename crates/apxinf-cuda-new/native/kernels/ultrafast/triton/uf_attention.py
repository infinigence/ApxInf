# SPDX-License-Identifier: Apache-2.0
# Adapted from UltraFast Embodied. See VENDOR.md for changes.
import triton
import triton.language as tl


@triton.jit
def _fa(X, Y, M: tl.constexpr, G: tl.constexpr = 4):
    i = tl.program_id(0)
    h = tl.program_id(1)
    b = h // 16
    m = i * M + tl.arange(0, M)
    n = tl.arange(0, 128)
    d = tl.arange(0, 64)
    base = X + ((h % 16) // G * 256 * G + (h % 16) % G) * 64 + b * 256 * 3072
    q = tl.load(base + m[:, None] * 64 * G + d[None, :])
    a = tl.full([M, 64], 0.0, tl.float32)
    mx = tl.full([M], -float("inf"), tl.float32)
    tot = tl.full([M, 4], 0.0, tl.float32)
    for j in tl.static_range(2):
        row = n + 128 * (1 - j)
        k = tl.load(base + 262144 + row[:, None] * 64 * G + d[None, :])
        v = tl.load(base + 524288 + row[:, None] * 64 * G + d[None, :])
        y = tl.dot(q, tl.trans(k))
        new = tl.maximum(mx, tl.max(y, 1))
        sc = 0.18033688011112042
        if j > 0:
            alpha = tl.exp2((mx - new) * sc)
            a = a * alpha[:, None]
            tot = tot * alpha[:, None]
        p = tl.exp2(tl.fma(y, sc, -new[:, None] * sc))
        t0, t1 = tl.split(tl.reshape(p, (M, 64, 2)))
        t0, t16 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 32)), (0, 2, 1)))
        t1, t17 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 32)), (0, 2, 1)))
        t0, t8 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 16)), (0, 2, 1)))
        t1, t9 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 16)), (0, 2, 1)))
        t16, t24 = tl.split(tl.permute(tl.reshape(t16, (M, 2, 16)), (0, 2, 1)))
        t17, t25 = tl.split(tl.permute(tl.reshape(t17, (M, 2, 16)), (0, 2, 1)))
        t0, t4 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 8)), (0, 2, 1)))
        t1, t5 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 8)), (0, 2, 1)))
        t8, t12 = tl.split(tl.permute(tl.reshape(t8, (M, 2, 8)), (0, 2, 1)))
        t9, t13 = tl.split(tl.permute(tl.reshape(t9, (M, 2, 8)), (0, 2, 1)))
        t16, t20 = tl.split(tl.permute(tl.reshape(t16, (M, 2, 8)), (0, 2, 1)))
        t17, t21 = tl.split(tl.permute(tl.reshape(t17, (M, 2, 8)), (0, 2, 1)))
        t24, t28 = tl.split(tl.permute(tl.reshape(t24, (M, 2, 8)), (0, 2, 1)))
        t25, t29 = tl.split(tl.permute(tl.reshape(t25, (M, 2, 8)), (0, 2, 1)))
        t0, t2 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 4)), (0, 2, 1)))
        t1, t3 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 4)), (0, 2, 1)))
        t4, t6 = tl.split(tl.permute(tl.reshape(t4, (M, 2, 4)), (0, 2, 1)))
        t5, t7 = tl.split(tl.permute(tl.reshape(t5, (M, 2, 4)), (0, 2, 1)))
        t8, t10 = tl.split(tl.permute(tl.reshape(t8, (M, 2, 4)), (0, 2, 1)))
        t9, t11 = tl.split(tl.permute(tl.reshape(t9, (M, 2, 4)), (0, 2, 1)))
        t12, t14 = tl.split(tl.permute(tl.reshape(t12, (M, 2, 4)), (0, 2, 1)))
        t13, t15 = tl.split(tl.permute(tl.reshape(t13, (M, 2, 4)), (0, 2, 1)))
        t16, t18 = tl.split(tl.permute(tl.reshape(t16, (M, 2, 4)), (0, 2, 1)))
        t17, t19 = tl.split(tl.permute(tl.reshape(t17, (M, 2, 4)), (0, 2, 1)))
        t20, t22 = tl.split(tl.permute(tl.reshape(t20, (M, 2, 4)), (0, 2, 1)))
        t21, t23 = tl.split(tl.permute(tl.reshape(t21, (M, 2, 4)), (0, 2, 1)))
        t24, t26 = tl.split(tl.permute(tl.reshape(t24, (M, 2, 4)), (0, 2, 1)))
        t25, t27 = tl.split(tl.permute(tl.reshape(t25, (M, 2, 4)), (0, 2, 1)))
        t28, t30 = tl.split(tl.permute(tl.reshape(t28, (M, 2, 4)), (0, 2, 1)))
        t29, t31 = tl.split(tl.permute(tl.reshape(t29, (M, 2, 4)), (0, 2, 1)))
        # Consume adjacent probability pairs in monotonically increasing column order.
        tot += t0
        tot += t1
        tot += t2
        tot += t3
        tot += t4
        tot += t5
        tot += t6
        tot += t7
        tot += t8
        tot += t9
        tot += t10
        tot += t11
        tot += t12
        tot += t13
        tot += t14
        tot += t15
        tot += t16
        tot += t17
        tot += t18
        tot += t19
        tot += t20
        tot += t21
        tot += t22
        tot += t23
        tot += t24
        tot += t25
        tot += t26
        tot += t27
        tot += t28
        tot += t29
        tot += t30
        tot += t31
        a = tl.dot(p.to(tl.bfloat16), v, a)
        mx = new
    l, r = tl.split(tl.permute(tl.reshape(tot, (M, 2, 2)), (0, 2, 1)))
    tot = tl.sum(l + r, 1)
    inv = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0,$1;",
        constraints="=f,f",
        args=[tot],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    a = a * inv[:, None]
    tl.store(Y + (b * 256 + m[:, None]) * 1024 + (h % 16) * 64 + d[None, :], a)


@triton.jit
def _causal(X, Y, L: tl.constexpr, M: tl.constexpr, SC: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    idx = i + tl.cdiv(L, M) * h
    i = tl.cdiv(L, M) - 1 - idx // 16
    h = idx % 16
    m = i * M + tl.arange(0, M)
    d = tl.arange(0, 128)
    n = tl.arange(0, 64)
    q = tl.load(X + m[:, None] * 4096 + h * 128 + d[None, :], m[:, None] < L, 0.0)
    a = tl.full([M, 128], 0.0, tl.float32)
    tot = tl.full([M, 4], 0.0, tl.float32)
    mx = tl.full([M], -float("inf"), tl.float32)
    k0 = i * M // 64
    for j in range(k0 + 1):
        row = n + (k0 - j) * 64
        ptr = X + row[:, None] * 4096 + (h // 2) * 128 + d[None, :]
        k = tl.load(ptr + 2048, row[:, None] < L, 0.0)
        v = tl.load(ptr + 3072, row[:, None] < L, 0.0)
        y = tl.dot(q, tl.trans(k))
        y = tl.where(row[None, :] <= m[:, None], y, -float("inf"))
        new = tl.maximum(mx, tl.max(y, 1))
        sc = SC
        alpha = tl.exp2((mx - new) * sc)
        tot = tot * alpha[:, None]
        a = a * alpha[:, None]
        p = tl.exp2(tl.fma(y, sc, -new[:, None] * sc))
        t0, t1 = tl.split(tl.reshape(p, (M, 32, 2)))
        t0, t8 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 16)), (0, 2, 1)))
        t1, t9 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 16)), (0, 2, 1)))
        t0, t4 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 8)), (0, 2, 1)))
        t1, t5 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 8)), (0, 2, 1)))
        t8, t12 = tl.split(tl.permute(tl.reshape(t8, (M, 2, 8)), (0, 2, 1)))
        t9, t13 = tl.split(tl.permute(tl.reshape(t9, (M, 2, 8)), (0, 2, 1)))
        t0, t2 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 4)), (0, 2, 1)))
        t1, t3 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 4)), (0, 2, 1)))
        t4, t6 = tl.split(tl.permute(tl.reshape(t4, (M, 2, 4)), (0, 2, 1)))
        t5, t7 = tl.split(tl.permute(tl.reshape(t5, (M, 2, 4)), (0, 2, 1)))
        t8, t10 = tl.split(tl.permute(tl.reshape(t8, (M, 2, 4)), (0, 2, 1)))
        t9, t11 = tl.split(tl.permute(tl.reshape(t9, (M, 2, 4)), (0, 2, 1)))
        t12, t14 = tl.split(tl.permute(tl.reshape(t12, (M, 2, 4)), (0, 2, 1)))
        t13, t15 = tl.split(tl.permute(tl.reshape(t13, (M, 2, 4)), (0, 2, 1)))
        tot += t0
        tot += t1
        tot += t2
        tot += t3
        tot += t4
        tot += t5
        tot += t6
        tot += t7
        tot += t8
        tot += t9
        tot += t10
        tot += t11
        tot += t12
        tot += t13
        tot += t14
        tot += t15
        a = tl.dot(p.to(tl.bfloat16), v, a)
        mx = new
    l, r = tl.split(tl.permute(tl.reshape(tot, (M, 2, 2)), (0, 2, 1)))
    tot = tl.sum(l + r, 1)
    inv = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0,$1;",
        constraints="=f,f",
        args=[tot],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(
        Y + m[:, None] * 2048 + h * 128 + d[None, :], a * inv[:, None], m[:, None] < L
    )


@triton.jit
def _condition(X, Y, L: tl.constexpr, M: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    b = 0
    m = i * M + tl.arange(0, M)
    n = tl.arange(0, 128)
    d = tl.arange(0, 64)
    base = X + (h) * 64 + b * 256 * 6144
    q = tl.load(base + m[:, None] * 6144 + d[None, :], m[:, None] < L, 0.0)
    a = tl.full([M, 64], 0.0, tl.float32)
    mx = tl.full([M], -float("inf"), tl.float32)
    tot = tl.full([M, 4], 0.0, tl.float32)
    for j in tl.static_range(2):
        row = n + 128 * (1 - j)
        k = tl.load(
            base + 2048 + row[:, None] * 6144 + d[None, :], row[:, None] < L, 0.0
        )
        v = tl.load(
            base + 4096 + row[:, None] * 6144 + d[None, :], row[:, None] < L, 0.0
        )
        y = tl.dot(q, tl.trans(k))
        y = tl.where(row[None, :] < L, y, -float("inf"))
        new = tl.maximum(mx, tl.max(y, 1))
        sc = 0.18033688011112042
        if j > 0:
            alpha = tl.exp2((mx - new) * sc)
            a = a * alpha[:, None]
            tot = tot * alpha[:, None]
        p = tl.exp2(tl.fma(y, sc, -new[:, None] * sc))
        t0, t1 = tl.split(tl.reshape(p, (M, 64, 2)))
        t0, t16 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 32)), (0, 2, 1)))
        t1, t17 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 32)), (0, 2, 1)))
        t0, t8 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 16)), (0, 2, 1)))
        t1, t9 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 16)), (0, 2, 1)))
        t16, t24 = tl.split(tl.permute(tl.reshape(t16, (M, 2, 16)), (0, 2, 1)))
        t17, t25 = tl.split(tl.permute(tl.reshape(t17, (M, 2, 16)), (0, 2, 1)))
        t0, t4 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 8)), (0, 2, 1)))
        t1, t5 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 8)), (0, 2, 1)))
        t8, t12 = tl.split(tl.permute(tl.reshape(t8, (M, 2, 8)), (0, 2, 1)))
        t9, t13 = tl.split(tl.permute(tl.reshape(t9, (M, 2, 8)), (0, 2, 1)))
        t16, t20 = tl.split(tl.permute(tl.reshape(t16, (M, 2, 8)), (0, 2, 1)))
        t17, t21 = tl.split(tl.permute(tl.reshape(t17, (M, 2, 8)), (0, 2, 1)))
        t24, t28 = tl.split(tl.permute(tl.reshape(t24, (M, 2, 8)), (0, 2, 1)))
        t25, t29 = tl.split(tl.permute(tl.reshape(t25, (M, 2, 8)), (0, 2, 1)))
        t0, t2 = tl.split(tl.permute(tl.reshape(t0, (M, 2, 4)), (0, 2, 1)))
        t1, t3 = tl.split(tl.permute(tl.reshape(t1, (M, 2, 4)), (0, 2, 1)))
        t4, t6 = tl.split(tl.permute(tl.reshape(t4, (M, 2, 4)), (0, 2, 1)))
        t5, t7 = tl.split(tl.permute(tl.reshape(t5, (M, 2, 4)), (0, 2, 1)))
        t8, t10 = tl.split(tl.permute(tl.reshape(t8, (M, 2, 4)), (0, 2, 1)))
        t9, t11 = tl.split(tl.permute(tl.reshape(t9, (M, 2, 4)), (0, 2, 1)))
        t12, t14 = tl.split(tl.permute(tl.reshape(t12, (M, 2, 4)), (0, 2, 1)))
        t13, t15 = tl.split(tl.permute(tl.reshape(t13, (M, 2, 4)), (0, 2, 1)))
        t16, t18 = tl.split(tl.permute(tl.reshape(t16, (M, 2, 4)), (0, 2, 1)))
        t17, t19 = tl.split(tl.permute(tl.reshape(t17, (M, 2, 4)), (0, 2, 1)))
        t20, t22 = tl.split(tl.permute(tl.reshape(t20, (M, 2, 4)), (0, 2, 1)))
        t21, t23 = tl.split(tl.permute(tl.reshape(t21, (M, 2, 4)), (0, 2, 1)))
        t24, t26 = tl.split(tl.permute(tl.reshape(t24, (M, 2, 4)), (0, 2, 1)))
        t25, t27 = tl.split(tl.permute(tl.reshape(t25, (M, 2, 4)), (0, 2, 1)))
        t28, t30 = tl.split(tl.permute(tl.reshape(t28, (M, 2, 4)), (0, 2, 1)))
        t29, t31 = tl.split(tl.permute(tl.reshape(t29, (M, 2, 4)), (0, 2, 1)))
        # Consume adjacent probability pairs in monotonically increasing column order.
        tot += t0
        tot += t1
        tot += t2
        tot += t3
        tot += t4
        tot += t5
        tot += t6
        tot += t7
        tot += t8
        tot += t9
        tot += t10
        tot += t11
        tot += t12
        tot += t13
        tot += t14
        tot += t15
        tot += t16
        tot += t17
        tot += t18
        tot += t19
        tot += t20
        tot += t21
        tot += t22
        tot += t23
        tot += t24
        tot += t25
        tot += t26
        tot += t27
        tot += t28
        tot += t29
        tot += t30
        tot += t31
        a = tl.dot(p.to(tl.bfloat16), v, a)
        mx = new
    l, r = tl.split(tl.permute(tl.reshape(tot, (M, 2, 2)), (0, 2, 1)))
    tot = tl.sum(l + r, 1)
    inv = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0,$1;",
        constraints="=f,f",
        args=[tot],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    a = a * inv[:, None]
    tl.store(
        Y + (b * 256 + m[:, None]) * 2048 + (h) * 64 + d[None, :], a, m[:, None] < L
    )
