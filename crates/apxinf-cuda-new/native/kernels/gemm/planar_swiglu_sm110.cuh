// Private R268 launch contract shared by the paired and down translation units.
#pragma once

// The vendored CUTLASS predates the SM101 -> SM110 naming change.
#if defined(__CUDA_ARCH_FEAT_SM101_ALL)
#define CUTLASS_ARCH_MMA_SM100A_ENABLED 1
#endif

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cutlass/cutlass.h>
#include <cutlass/kernel_hardware_info.hpp>

namespace apxinf::cuda_new::planar_swiglu {

inline constexpr int kHidden = 2560;
inline constexpr int kIntermediate = 9728;
inline constexpr int kPlane = 256;
inline constexpr int kSms = 20;

inline bool supported_rows(int m) { return m == 487 || m == 489 || m == 497; }

inline bool aligned(const void* ptr, std::uintptr_t alignment) {
  return ptr && (reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1)) == 0;
}

// CUDA runtime results retain their original values. CUTLASS uses negative
// values; CUDA driver results have a separate negative band.
inline int status(cutlass::Status result) { return -static_cast<int>(result); }
inline int status(CUresult result) {
  return result == CUDA_SUCCESS ? 0 : -1000 - static_cast<int>(result);
}

inline cudaError_t current_hardware(cutlass::KernelHardwareInfo& hw) {
  cudaError_t error = cudaGetDevice(&hw.device_id);
  if (error != cudaSuccess) return error;
  int major = 0, minor = 0;
  error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, hw.device_id);
  if (error != cudaSuccess) return error;
  error = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, hw.device_id);
  if (error != cudaSuccess) return error;
  error = cudaDeviceGetAttribute(&hw.sm_count, cudaDevAttrMultiProcessorCount, hw.device_id);
  if (error != cudaSuccess) return error;
  return major == 11 && minor == 0 && hw.sm_count == kSms ? cudaSuccess : cudaErrorNotSupported;
}

// Each packed B map is a linear stack of SW128 slabs of 64 BF16 values per
// row. The pair loads one full slab per CTA; down loads one multicast box.
inline CUresult encode_b(CUtensorMap& map, const void* weights, int extent, int box_rows) {
  const cuuint64_t dims[2] = {64, static_cast<cuuint64_t>(extent / 64)};
  const cuuint64_t strides[1] = {128};
  const cuuint32_t box[2] = {64, static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t steps[2] = {1, 1};
  return cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, const_cast<void*>(weights), dims,
      strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

}  // namespace apxinf::cuda_new::planar_swiglu
