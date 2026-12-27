# SPDX-License-Identifier: Apache-2.0
"""Fixed-layout primitives for the remaining eager BF16 boundaries."""

import triton
import triton.language as tl


@triton.jit
def _lookup(X, T, Y):
    off = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    bits = tl.load(X + off).to(tl.uint16, bitcast=True).to(tl.int32)
    tl.store(Y + off, tl.load(T + bits))


@triton.jit
def _add(X, R, Y):
    off = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(Y + off, tl.load(X + off) + tl.load(R + off))


@triton.jit
def _embed(Ids, Table, Image, Y):
    row = tl.program_id(0)
    off = tl.arange(0, 2048)
    # Two consecutive vision spans, each wrapped in start/end markers.
    if ((row >= 4) & (row < 68)) | ((row >= 70) & (row < 134)):
        patch = tl.where(row < 68, row - 4, row - 6)
        value = tl.load(Image + patch * 2048 + off)
    else:
        token = tl.load(Ids + row)
        token = tl.maximum(0, tl.minimum(151935, token))
        value = tl.load(Table + token * 2048 + off)
    tl.store(Y + row * 2048 + off, value)


@triton.jit
def _separate(X, Image, Text):
    i = tl.program_id(0)
    j = tl.arange(0, 2048)
    if i < 128:
        row = tl.where(i < 64, i + 4, i + 6)
        tl.store(Image + i * 2048 + j, tl.load(X + row * 2048 + j))
    else:
        t = i - 128
        row = tl.where(t < 4, t, tl.where(t < 6, t + 64, t + 128))
        tl.store(Text + t * 2048 + j, tl.load(X + row * 2048 + j))


@triton.jit
def _state_bias(X, B, Y, RELU: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    z = tl.load(X + i) + tl.load(B + i)
    if RELU:
        z = tl.maximum(z, 0.0)
    tl.store(Y + i, z)
