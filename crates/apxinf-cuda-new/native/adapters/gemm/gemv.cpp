#include "../../include/apxinf_cuda/gemm.h"

#include "../../framework/runtime_internal.h"
#include "../../kernels/custom/gemv.h"

#include <cstdint>
#include <string>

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
}  // namespace

extern "C" apxinf_status_t apxinf_gemm_bf16_gemv(
    const void* weight, const void* activation, void* output, int64_t n,
    int64_t k, float alpha, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (weight == nullptr || activation == nullptr || output == nullptr ||
        !extent(n) || !extent(k))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid BF16 GEMV arguments");
    check(apxinf::cuda_new::gemm::bf16_gemv(
              weight, activation, output, static_cast<int>(n),
              static_cast<int>(k), alpha, static_cast<cudaStream_t>(stream)),
          "BF16 GEMV");
  });
}

extern "C" apxinf_status_t apxinf_gemm_bf16_gemv2(
    const void* weight, const void* activation, void* output, int64_t n,
    int64_t k, float alpha, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (weight == nullptr || activation == nullptr || output == nullptr ||
        !extent(n) || !extent(k))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid BF16 GEMV pair arguments");
    check(apxinf::cuda_new::gemm::bf16_gemv2(
              weight, activation, output, static_cast<int>(n),
              static_cast<int>(k), alpha, static_cast<cudaStream_t>(stream)),
          "BF16 GEMV pair");
  });
}

extern "C" apxinf_status_t apxinf_gemm_fp8_gemv(
    const void* weight, const void* activation, void* output, int64_t n,
    int64_t k, float alpha, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (weight == nullptr || activation == nullptr || output == nullptr ||
        !extent(n) || !extent(k))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid FP8 GEMV arguments");
    check(apxinf::cuda_new::gemm::fp8_gemv(
              weight, activation, output, static_cast<int>(n),
              static_cast<int>(k), alpha, static_cast<cudaStream_t>(stream)),
          "FP8 GEMV");
  });
}

extern "C" apxinf_status_t apxinf_gemm_i8_gemv(
    const void* weight, const void* weight_scale, const void* activation,
    void* output, int64_t n, int64_t k, float alpha,
    apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (weight == nullptr || weight_scale == nullptr || activation == nullptr ||
        output == nullptr || !extent(n) || !extent(k))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid INT8 GEMV arguments");
    check(apxinf::cuda_new::gemm::i8_gemv(
              weight, weight_scale, activation, output, static_cast<int>(n),
              static_cast<int>(k), alpha, static_cast<cudaStream_t>(stream)),
          "INT8 GEMV");
  });
}

extern "C" apxinf_status_t apxinf_gemm_nvfp4_gemv(
    const void* weight, const void* weight_scales, const void* activation,
    const void* activation_scales, void* output, int64_t n, int64_t k,
    float alpha, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (weight == nullptr || weight_scales == nullptr ||
        activation == nullptr || activation_scales == nullptr ||
        output == nullptr || !extent(n) || !extent(k))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid NVFP4 GEMV arguments");
    check(apxinf::cuda_new::gemm::nvfp4_gemv(
              weight, weight_scales, activation, activation_scales, output,
              static_cast<int>(n), static_cast<int>(k), alpha,
              static_cast<cudaStream_t>(stream)),
          "NVFP4 GEMV");
  });
}

extern "C" apxinf_status_t apxinf_gemm_fp8_gemv_residual(
    const void* weight, const void* activation, void* output,
    const void* residual, int64_t n, int64_t k, float alpha,
    apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (weight == nullptr || activation == nullptr || output == nullptr ||
        residual == nullptr || !extent(n) || !extent(k))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid FP8 GEMV residual arguments");
    check(apxinf::cuda_new::gemm::fp8_gemv_residual(
              weight, activation, output, residual, static_cast<int>(n),
              static_cast<int>(k), alpha, static_cast<cudaStream_t>(stream)),
          "FP8 GEMV residual");
  });
}

extern "C" apxinf_status_t apxinf_gemm_fp8_gemv_multi(
    const void* const* weights, const void* activation, void* const* outputs,
    const int64_t* ns, const float* alphas, int64_t segments, int64_t k,
    apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (weights == nullptr || activation == nullptr || outputs == nullptr ||
        ns == nullptr || alphas == nullptr || segments <= 0 || segments > 4 ||
        !extent(k))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid FP8 GEMV multi arguments");
    int counts[4] = {0, 0, 0, 0};
    for (int64_t s = 0; s < segments; ++s) {
      if (weights[s] == nullptr || outputs[s] == nullptr || !extent(ns[s]))
        throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                      "invalid FP8 GEMV multi segment");
      counts[s] = static_cast<int>(ns[s]);
    }
    check(apxinf::cuda_new::gemm::fp8_gemv_multi(
              weights, activation, outputs, counts, alphas,
              static_cast<int>(segments), static_cast<int>(k),
              static_cast<cudaStream_t>(stream)),
          "FP8 GEMV multi");
  });
}

extern "C" apxinf_status_t apxinf_gemm_nvfp4_unpack_activation(
    const void* packed, const void* scales, void* act_i8, void* act_scales,
    int64_t k, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (packed == nullptr || scales == nullptr || act_i8 == nullptr ||
        act_scales == nullptr || !extent(k))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid NVFP4 activation unpack arguments");
    check(apxinf::cuda_new::gemm::nvfp4_unpack_activation(
              packed, scales, act_i8, act_scales, static_cast<int>(k),
              static_cast<cudaStream_t>(stream)),
          "NVFP4 activation unpack");
  });
}

extern "C" apxinf_status_t apxinf_gemm_nvfp4_gemv_i8(
    const void* weight, const void* weight_scales, const void* act_i8,
    const void* act_scales, void* output, const void* residual, int64_t n,
    int64_t k, float alpha, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (weight == nullptr || weight_scales == nullptr || act_i8 == nullptr ||
        act_scales == nullptr || output == nullptr || !extent(n) || !extent(k))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid NVFP4 INT8-activation GEMV arguments");
    check(apxinf::cuda_new::gemm::nvfp4_gemv_i8(
              weight, weight_scales, act_i8, act_scales, output, residual,
              static_cast<int>(n), static_cast<int>(k), alpha,
              static_cast<cudaStream_t>(stream)),
          "NVFP4 INT8-activation GEMV");
  });
}
