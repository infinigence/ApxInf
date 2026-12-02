#include "../../include/apxinf_cuda/conv.h"

#include "../../framework/runtime_internal.h"
#include "../../kernels/custom/conv_ops.h"

#include <cstdint>
#include <string>

namespace {
using apxinf::framework::Failure;
using apxinf::framework::abi_boundary;

void check(int status, const char* what) {
  if (status != 0)
    throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                  std::string(what) + " failed with status " +
                      std::to_string(status));
}
}  // namespace

extern "C" apxinf_status_t apxinf_conv_im2col(
    const void* input, void* columns, int64_t channels, int64_t height,
    int64_t width, int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t out_h,
    int64_t out_w, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (input == nullptr || columns == nullptr || channels <= 0 || height <= 0 ||
        width <= 0 || kernel_h <= 0 || kernel_w <= 0 || stride_h <= 0 ||
        stride_w <= 0 || pad_h < 0 || pad_w < 0 || out_h <= 0 || out_w <= 0)
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid im2col arguments");
    check(apxinf::cuda_new::conv::im2col_bf16(
              input, columns, channels, height, width, kernel_h, kernel_w,
              stride_h, stride_w, pad_h, pad_w, out_h, out_w,
              static_cast<cudaStream_t>(stream)),
          "im2col");
  });
}

extern "C" apxinf_status_t apxinf_conv_depthwise_conv2d(
    const void* input, const void* weight, const void* bias, void* output,
    int64_t channels, int64_t height, int64_t width, int64_t kernel_h,
    int64_t kernel_w, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (input == nullptr || weight == nullptr || output == nullptr ||
        channels <= 0 || height <= 0 || width <= 0 || kernel_h <= 0 ||
        kernel_w <= 0)
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid depthwise convolution arguments");
    check(apxinf::cuda_new::conv::depthwise_conv2d_bf16(
              input, weight, bias, output, channels, height, width, kernel_h,
              kernel_w, static_cast<cudaStream_t>(stream)),
          "depthwise convolution");
  });
}
