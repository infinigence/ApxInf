#pragma once

// Copyright 2026 ApxInf contributors.
//
// Convolution input/output transforms over token-major activations, i.e. a
// `[height * width, channels]` matrix rather than a spatial NCHW tensor. Both
// kernels keep x-vla's original arithmetic: FP32 accumulation, BF16 storage,
// zero padding, and a column order of `(c * kh + ky) * kw + kx`.

#include <cuda_bf16.h>

#include <cstdint>

namespace apxinf::cuda_new::conv::kernels {

// Unfold every kernel tap of a token-major image into a column matrix:
// input `[height * width, channels]`, output `[out_h * out_w, channels * kh * kw]`.
// Taps outside the padded image read as zero, matching a zero-padded
// convolution.
__global__ void im2col_bf16_kernel(
    const __nv_bfloat16* __restrict__ input, __nv_bfloat16* __restrict__ columns,
    int channels, int height, int width, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int pad_h, int pad_w, int out_h, int out_w)
{
    const int64_t count =
        static_cast<int64_t>(out_h) * out_w * channels * kernel_h * kernel_w;
    const int64_t gid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= count) return;
    const int kx = static_cast<int>(gid % kernel_w);
    int64_t rest = gid / kernel_w;
    const int ky = static_cast<int>(rest % kernel_h);
    rest /= kernel_h;
    const int channel = static_cast<int>(rest % channels);
    const int64_t row = rest / channels;
    const int ox = static_cast<int>(row % out_w);
    const int oy = static_cast<int>(row / out_w);
    const int iy = oy * stride_h - pad_h + ky;
    const int ix = ox * stride_w - pad_w + kx;
    float value = 0.0f;
    if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
        value = __bfloat162float(
            input[(static_cast<int64_t>(iy) * width + ix) * channels + channel]);
    }
    columns[gid] = __float2bfloat16(value);
}

// Depthwise convolution with unit stride and `(kernel - 1) / 2` padding.
// input `[height * width, channels]`, weight `[channels, kh * kw]`,
// optional bias `[channels]`, output `[height * width, channels]`.
__global__ void depthwise_conv2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ output,
    int channels, int height, int width, int kernel_h, int kernel_w)
{
    const int64_t count = static_cast<int64_t>(height) * width * channels;
    const int64_t gid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= count) return;
    const int channel = static_cast<int>(gid % channels);
    const int64_t position = gid / channels;
    const int x = static_cast<int>(position % width);
    const int y = static_cast<int>(position / width);
    const int pad_h = (kernel_h - 1) / 2;
    const int pad_w = (kernel_w - 1) / 2;
    float accumulator = bias != nullptr ? __bfloat162float(bias[channel]) : 0.0f;
    for (int ky = 0; ky < kernel_h; ++ky) {
        const int iy = y + ky - pad_h;
        if (iy < 0 || iy >= height) continue;
        for (int kx = 0; kx < kernel_w; ++kx) {
            const int ix = x + kx - pad_w;
            if (ix < 0 || ix >= width) continue;
            const float value = __bfloat162float(
                input[(static_cast<int64_t>(iy) * width + ix) * channels + channel]);
            const float tap = __bfloat162float(
                weight[static_cast<int64_t>(channel) * kernel_h * kernel_w +
                       ky * kernel_w + kx]);
            accumulator = fmaf(value, tap, accumulator);
        }
    }
    output[gid] = __float2bfloat16(accumulator);
}

}  // namespace apxinf::cuda_new::conv::kernels
