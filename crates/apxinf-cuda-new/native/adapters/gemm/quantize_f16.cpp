#include "../../framework/runtime_internal.h"
#include "../../include/apxinf_cuda/gemm.h"
#include "../../kernels/cutlass/ops/gemm/gemm_nvfp4_f16_sm100.h"
#include <climits>
using apxinf::framework::Failure;
extern "C" apxinf_status_t apxinf_gemm_nvfp4_quantize_activation_storage_f16(
    const void* source_bf16, void* destination_packed,
    void* destination_scales, int64_t rows, int64_t k, uint32_t sf_vec_size,
    float input_scale, int32_t row_major_scales,
    apxinf_cuda_stream_t stream) {
#ifdef APXINF_GEMM_CUTLASS
  return apxinf::framework::abi_boundary([&] {
    if (source_bf16 == nullptr || destination_packed == nullptr ||
        destination_scales == nullptr || rows <= 0 || k <= 0 ||
        rows > INT32_MAX || k > INT32_MAX) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid NVFP4 activation quantization arguments");
    }
    const int status = apxinf::cuda_new::cutlass_ops_f16::nvfp4_quantize_activation(
        source_bf16, destination_packed, destination_scales,
        static_cast<int>(rows), static_cast<int>(k),
        static_cast<int>(sf_vec_size), input_scale, row_major_scales,
        static_cast<cudaStream_t>(stream));
    if (status != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                    "NVFP4 activation quantization failed with status " +
                        std::to_string(status));
    }
  });
#else
  (void)source_bf16;
  (void)destination_packed;
  (void)destination_scales;
  (void)rows;
  (void)k;
  (void)sf_vec_size;
  (void)input_scale;
  (void)row_major_scales;
  (void)stream;
  return APXINF_STATUS_UNSUPPORTED;
#endif
}

extern "C" apxinf_status_t apxinf_gemm_nvfp4_quantize_rms_norm_storage_f16(
    const void* source_bf16, const void* norm_weight,
    void* destination_packed, void* destination_scales, int64_t rows,
    int64_t k, uint32_t sf_vec_size, float epsilon, float input_scale,
    int32_t row_major_scales, apxinf_cuda_stream_t stream) {
#ifdef APXINF_GEMM_CUTLASS
  return apxinf::framework::abi_boundary([&] {
    if (source_bf16 == nullptr || norm_weight == nullptr ||
        destination_packed == nullptr || destination_scales == nullptr ||
        rows <= 0 || k <= 0 || rows > INT32_MAX || k > INT32_MAX) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid fused RMSNorm quantization arguments");
    }
    const int status = apxinf::cuda_new::cutlass_ops_f16::nvfp4_quantize_rms_norm(
        source_bf16, norm_weight, destination_packed, destination_scales,
        static_cast<int>(rows), static_cast<int>(k),
        static_cast<int>(sf_vec_size), epsilon, input_scale, row_major_scales,
        static_cast<cudaStream_t>(stream));
    if (status != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                    "fused RMSNorm quantization failed with status " +
                        std::to_string(status));
    }
  });
#else
  (void)source_bf16; (void)norm_weight; (void)destination_packed;
  (void)destination_scales; (void)rows; (void)k; (void)sf_vec_size;
  (void)epsilon; (void)input_scale; (void)row_major_scales; (void)stream;
  return APXINF_STATUS_UNSUPPORTED;
#endif
}

extern "C" apxinf_status_t apxinf_gemm_nvfp4_quantize_swiglu_storage_f16(
    const void* source_bf16, void* destination_packed,
    void* destination_scales, int64_t rows, int64_t k, uint32_t sf_vec_size,
    float input_scale, int32_t row_major_scales,
    apxinf_cuda_stream_t stream) {
#ifdef APXINF_GEMM_CUTLASS
  return apxinf::framework::abi_boundary([&] {
    if (source_bf16 == nullptr || destination_packed == nullptr ||
        destination_scales == nullptr || rows <= 0 || k <= 0 ||
        rows > INT32_MAX || k > INT32_MAX) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid fused SwiGLU quantization arguments");
    }
    const int status = apxinf::cuda_new::cutlass_ops_f16::nvfp4_quantize_swiglu(
        source_bf16, destination_packed, destination_scales,
        static_cast<int>(rows), static_cast<int>(k),
        static_cast<int>(sf_vec_size), input_scale, row_major_scales,
        static_cast<cudaStream_t>(stream));
    if (status != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                    "fused SwiGLU quantization failed with status " +
                        std::to_string(status));
    }
  });
#else
  (void)source_bf16; (void)destination_packed; (void)destination_scales;
  (void)rows; (void)k; (void)sf_vec_size; (void)input_scale;
  (void)row_major_scales; (void)stream;
  return APXINF_STATUS_UNSUPPORTED;
#endif
}
