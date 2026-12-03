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

extern "C" apxinf_status_t apxinf_gemm_nvfp4_weight_gemv(
    const void* activation, const void* qweights, const void* block_scales,
    const void* global_scale, void* output, int64_t n, int64_t k, int64_t rows,
    apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    const auto aligned = [](const void* pointer, uintptr_t alignment) {
      return pointer != nullptr && reinterpret_cast<uintptr_t>(pointer) % alignment == 0;
    };
    if (!extent(n) || !extent(k) || n % 128 || k % 64 ||
        !(rows == 1 || rows == 2 || rows == 3 || rows == 4 || rows == 8 || rows == 16) ||
        !aligned(activation, 16) || !aligned(qweights, 16) ||
        !aligned(block_scales, 2) || !aligned(global_scale, 4) || !aligned(output, 2))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid packed weight-only NVFP4 GEMV arguments/alignment");
    check(apxinf::cuda_new::gemm::nvfp4_a16_gemv(
              activation, qweights, block_scales, global_scale, output,
              static_cast<int>(n), static_cast<int>(k), static_cast<int>(rows),
              static_cast<cudaStream_t>(stream)),
          "weight-only NVFP4 GEMV");
  });
}
