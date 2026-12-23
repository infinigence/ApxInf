#include <cstdint>
#include <string>

#include "../../include/apxinf_cuda/types.h"

#include "../../framework/runtime_internal.h"
#include "../../kernels/custom/code2wav_ops.h"

namespace {
using apxinf::framework::Failure;
using apxinf::framework::abi_boundary;

bool extent(int64_t value) { return value > 0 && value <= INT32_MAX; }

void check(int status, const char* what) {
  if (status != 0)
    throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                  std::string(what) + " failed with status " +
                      std::to_string(status));
}

bool aligned(const void* pointer) {
  return (reinterpret_cast<std::uintptr_t>(pointer) & 1u) == 0;
}
}  // namespace

extern "C" apxinf_status_t apxinf_code2wav_snake_beta(
    const void* input, const void* alpha_exp, const void* beta_exp, void* output,
    int64_t rows, int64_t channels, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (input == nullptr || alpha_exp == nullptr || beta_exp == nullptr ||
        output == nullptr || !extent(rows) || !extent(channels) ||
        !aligned(input) || !aligned(alpha_exp) || !aligned(beta_exp) ||
        !aligned(output))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid code2wav snake beta arguments");
    check(apxinf::cuda_new::code2wav::snake_beta(
              input, alpha_exp, beta_exp, output, rows, channels,
              static_cast<cudaStream_t>(stream)),
          "code2wav snake beta");
  });
}

extern "C" apxinf_status_t apxinf_code2wav_snake_beta_bias(
    const void* input, const void* bias, const void* alpha_exp,
    const void* beta_exp, void* output, int64_t rows, int64_t channels,
    apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (input == nullptr || bias == nullptr || alpha_exp == nullptr ||
        beta_exp == nullptr || output == nullptr || !extent(rows) ||
        !extent(channels) || !aligned(input) || !aligned(bias) ||
        !aligned(alpha_exp) || !aligned(beta_exp) || !aligned(output))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid code2wav snake beta bias arguments");
    check(apxinf::cuda_new::code2wav::snake_beta_bias(
              input, bias, alpha_exp, beta_exp, output, rows, channels,
              static_cast<cudaStream_t>(stream)),
          "code2wav snake beta bias");
  });
}

extern "C" apxinf_status_t apxinf_code2wav_add_bias_residual(
    const void* residual, const void* current, const void* bias, void* output,
    int64_t rows, int64_t cols, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (residual == nullptr || current == nullptr || bias == nullptr ||
        output == nullptr || !extent(rows) || !extent(cols) ||
        !aligned(residual) || !aligned(current) || !aligned(bias) ||
        !aligned(output))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid code2wav add bias residual arguments");
    check(apxinf::cuda_new::code2wav::add_bias_residual(
              residual, current, bias, output, rows, cols,
              static_cast<cudaStream_t>(stream)),
          "code2wav add bias residual");
  });
}

extern "C" apxinf_status_t apxinf_code2wav_clamp(
    const void* input, void* output, int64_t count, float low, float high,
    apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (input == nullptr || output == nullptr || !extent(count) || !(low <= high) ||
        !aligned(input) || !aligned(output))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid code2wav clamp arguments");
    check(apxinf::cuda_new::code2wav::clamp_bf16(input, output, count, low, high,
                                                static_cast<cudaStream_t>(stream)),
          "code2wav clamp");
  });
}

extern "C" apxinf_status_t apxinf_code2wav_channel_scale(
    const void* input, const void* gamma, void* output, int64_t rows,
    int64_t channels, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (input == nullptr || gamma == nullptr || output == nullptr ||
        !extent(rows) || !extent(channels) || !aligned(input) ||
        !aligned(gamma) || !aligned(output))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid code2wav channel scale arguments");
    check(apxinf::cuda_new::code2wav::channel_scale(
              input, gamma, output, rows, channels,
              static_cast<cudaStream_t>(stream)),
          "code2wav channel scale");
  });
}

extern "C" apxinf_status_t apxinf_code2wav_rms_norm_hf(
    const void* input, const void* weight, void* output, int64_t rows,
    int64_t cols, float eps, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (input == nullptr || weight == nullptr || output == nullptr ||
        !extent(rows) || !extent(cols) || !(eps >= 0.0f) || !aligned(input) ||
        !aligned(weight) || !aligned(output))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid code2wav rms norm hf arguments");
    check(apxinf::cuda_new::code2wav::rms_norm_hf(
              input, weight, output, rows, cols, eps,
              static_cast<cudaStream_t>(stream)),
          "code2wav rms norm hf");
  });
}

extern "C" apxinf_status_t apxinf_code2wav_window_attention(
    const void* query, const void* key, const void* value, void* output,
    int64_t tokens, int64_t heads, int64_t head_dim, int64_t window,
    float scale, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (query == nullptr || key == nullptr || value == nullptr ||
        output == nullptr || !extent(tokens) || !extent(heads) ||
        !extent(head_dim) || !extent(window) || head_dim > 128 ||
        !aligned(query) || !aligned(key) || !aligned(value) || !aligned(output))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid code2wav window attention arguments");
    check(apxinf::cuda_new::code2wav::window_attention(
              query, key, value, output, static_cast<int>(tokens),
              static_cast<int>(heads), static_cast<int>(head_dim),
              static_cast<int>(window), scale, static_cast<cudaStream_t>(stream)),
          "code2wav window attention");
  });
}
