// Single-row cooperative quantizer; every lane preserves the original scalar
// SiLU and product rounding, and max reduction selects an unchanged magnitude.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cstdint>
namespace apxinf::cuda_new::shared_quant {
__global__ void swiglu_nvfp4_decode_kernel(
    const __half* __restrict__ gate, const __half* __restrict__ up,
    uint8_t* __restrict__ packed, uint8_t* __restrict__ scales,
    int width, size_t scale_bytes, float input_scale) {
  for (size_t i = threadIdx.x; i < scale_bytes / sizeof(uint4); i += blockDim.x)
    reinterpret_cast<uint4*>(scales)[i] = make_uint4(0, 0, 0, 0);
  __syncthreads();
  const int lane = threadIdx.x & 15;
  for (int base = threadIdx.x; base < width; base += blockDim.x) {
    const int block = base / 16;
    const float g = __half2float(gate[base]);
    const float activated = __half2float(__float2half_rn(g / (1.0f + __expf(-g))));
    const float value = __half2float(__float2half_rn(activated * __half2float(up[base])));
    float amax = fmaxf(0.0f, fabsf(value));
    // The magnitude ladder contains no signed zero or NaN after fmaxf(0,x).
    // A shuffle max selects the identical representable maximum as the serial loop.
#pragma unroll
    for (int delta = 8; delta > 0; delta >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(__activemask(), amax, delta, 16));
    const float relative_scale = amax / 6.0f / input_scale;
    const uint8_t code = relative_scale > 0.0f
        ? __nv_cvt_float_to_fp8(relative_scale, __NV_SATFINITE, __NV_E4M3) : 0;
    if (lane == 0) scales[static_cast<size_t>(block / 4) * 512 + block % 4] = code;
    const int exponent = (code >> 3) & 15;
    const float fraction = static_cast<float>(code & 7);
    const float decoded = exponent == 0 ? fraction / 8.0f * exp2f(-6.0f)
        : (1.0f + fraction / 8.0f) * exp2f(static_cast<float>(exponent - 7));
    const float effective = decoded * input_scale;
    const float inverse = effective > 0.0f ? 1.0f / effective : 0.0f;
    const unsigned nibble = __nv_cvt_float_to_fp4(value * inverse, __NV_E2M1, cudaRoundNearest);
    const unsigned other = __shfl_xor_sync(__activemask(), nibble, 1, 16);
    if ((lane & 1) == 0) packed[base / 2] = static_cast<uint8_t>(nibble | (other << 4));
  }
}
} // namespace apxinf::cuda_new::shared_quant
