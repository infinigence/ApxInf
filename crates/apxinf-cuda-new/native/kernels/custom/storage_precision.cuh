// Copyright 2026 ApxInf contributors.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
namespace apxinf::cuda_new {
template<class T> struct StoragePrecision;
template<> struct StoragePrecision<__nv_bfloat16> {
 using Pair = __nv_bfloat162;
 __device__ static float load(__nv_bfloat16 v) { return __bfloat162float(v); }
 __device__ static __nv_bfloat16 round(float v) { return __float2bfloat16_rn(v); }
 __device__ static unsigned short bits(__nv_bfloat16 v) { return __bfloat16_as_ushort(v); }
 __device__ static __nv_bfloat16 from_bits(unsigned short v) { return __ushort_as_bfloat16(v); }
 __device__ static float2 pair(Pair v) { return __bfloat1622float2(v); }
};
template<> struct StoragePrecision<__half> {
 using Pair = __half2;
 __device__ static float load(__half v) { return __half2float(v); }
 __device__ static __half round(float v) { return __float2half_rn(v); }
 __device__ static unsigned short bits(__half v) { return __half_as_ushort(v); }
 __device__ static __half from_bits(unsigned short v) { return __ushort_as_half(v); }
 __device__ static float2 pair(Pair v) { return __half22float2(v); }
};
}
