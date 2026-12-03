#pragma once

#include "status.h"
#include "types.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Unfold kernel taps of a token-major image into columns:
 * input [height * width, channels], output [out_h * out_w, channels * kh * kw].
 * Out-of-image taps read as zero. BF16 in/out. */
apxinf_status_t apxinf_conv_im2col(
    const void* input, void* columns, int64_t channels, int64_t height,
    int64_t width, int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t out_h,
    int64_t out_w, apxinf_cuda_stream_t stream);

/* Depthwise convolution, unit stride, (kernel - 1) / 2 padding.
 * input [height * width, channels], weight [channels, kh * kw],
 * optional bias [channels], output [height * width, channels]. BF16 in/out. */
apxinf_status_t apxinf_conv_depthwise_conv2d(
    const void* input, const void* weight, const void* bias, void* output,
    int64_t channels, int64_t height, int64_t width, int64_t kernel_h,
    int64_t kernel_w, apxinf_cuda_stream_t stream);

#ifdef __cplusplus
}
#endif
