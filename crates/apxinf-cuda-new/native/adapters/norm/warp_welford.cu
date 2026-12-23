#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "../../kernels/custom/norm_warp_welford.cuh"

cudaError_t apxinf_layer_norm_warp_welford(const void* input, const void* weight,
    const void* bias, void* output, int rows, int cols, float eps, cudaStream_t stream) {
  using B = __nv_bfloat16;
  apxinf::norm::kernels::warp_welford_layer_norm<<<rows,128,0,stream>>>(
      static_cast<const B*>(input), static_cast<const B*>(weight),
      static_cast<const B*>(bias), static_cast<B*>(output), cols, eps);
  return cudaGetLastError();
}
