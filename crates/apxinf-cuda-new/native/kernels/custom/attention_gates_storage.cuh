#include "storage_precision.cuh"
// Copyright 2026 ApxInf contributors.

#include "attention_gates.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace apxinf::cuda_new::APXINF_STORAGE_NAMESPACE {
using Storage=APXINF_STORAGE_TYPE;
using Precision=StoragePrecision<Storage>;
namespace {
// q_proj emits [tokens, 2 * heads * head_dim]: the query in the first half of
// each head's slot and its gate in the second (`attn_output_gate: true`).
// See apply_output_gate_kernel for what is done with that gate.
__global__ void split_query_and_gate_kernel(
    const Storage* __restrict__ fused, Storage* __restrict__ query,
    Storage* __restrict__ gate, int tokens, int heads, int head_dim) {
  const long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const long long total = (long long)tokens * heads * head_dim;
  if (index >= total) return;
  const int element = static_cast<int>(index % head_dim);
  const long long head_index = index / head_dim;
  const int head = static_cast<int>(head_index % heads);
  const int token = static_cast<int>(head_index / heads);

  const long long slot =
      ((long long)token * heads + head) * 2 * head_dim + element;
  query[index] = fused[slot];
  gate[index] = fused[slot + head_dim];
}

#if APXINF_STORAGE_FP16
// Copy eight unchanged FP16 elements per thread. A head contains 32 vectors,
// and each projected head slot stores query followed by its gate.
__global__ void split_query_and_gate_vector_kernel(
    const uint4* __restrict__ fused, uint4* __restrict__ query,
    uint4* __restrict__ gate, int vectors) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= vectors) return;
  int head = i / 32, offset = i % 32;
  query[i] = fused[head * 64 + offset];
  gate[i] = fused[head * 64 + 32 + offset];
}
#endif

// data *= sigmoid(gate), elementwise.
//
// `config.json` says `output_gate_type: "swish"`, which reads as silu. It is
// not what the model does. `grep -rn output_gate` over the reference
// implementation finds nothing -- transformers never reads that key -- and
// Qwen3_5Attention.forward (modeling_qwen3_5.py:818) is literally
//
//     attn_output = attn_output * torch.sigmoid(gate)
//
// with no extra factor of `gate`. Where the two official artifacts disagree,
// the code that produced the checkpoint's behaviour wins. Do not "fix" this
// back to silu on the strength of the config key.
//
// The GDN output gate *is* silu (Qwen3_5RMSNormGated sets activation="silu");
// that one lives in gdn_ops.cu and is correct as written.
__global__ void apply_output_gate_kernel(Storage* __restrict__ data,
                                         const Storage* __restrict__ gate,
                                         long long count) {
  const long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float z = Precision::load(gate[index]);
  data[index] =
      Precision::round(Precision::load(data[index]) / (1.0f + __expf(-z)));
}

#if APXINF_STORAGE_FP16
// Vector transfers keep eight independent FP32 sigmoid/divide expressions
// and their original FP16 rounding, then write the in-place result once.
__device__ __forceinline__ __half output_gate_value(__half data,__half gate){float z=__half2float(gate);return __float2half_rn(__half2float(data)/(1.0f+__expf(-z)));}
__global__ void apply_output_gate_vector_kernel(uint4* __restrict__ data,const uint4* __restrict__ gate,int count){
 int index=blockIdx.x*blockDim.x+threadIdx.x;
 if(index>=(count+7)/8)return;
 if(index<count/8){
  uint4 a=data[index],b=gate[index];unsigned dw[4]={a.x,a.y,a.z,a.w},gw[4]={b.x,b.y,b.z,b.w};
#pragma unroll
  for(int part=0;part<4;++part){
   __half lo=output_gate_value(__ushort_as_half(static_cast<unsigned short>(dw[part])),__ushort_as_half(static_cast<unsigned short>(gw[part])));
   __half hi=output_gate_value(__ushort_as_half(static_cast<unsigned short>(dw[part]>>16)),__ushort_as_half(static_cast<unsigned short>(gw[part]>>16)));
   dw[part]=unsigned(__half_as_ushort(lo))|(unsigned(__half_as_ushort(hi))<<16);
  }
  data[index]=make_uint4(dw[0],dw[1],dw[2],dw[3]);
 }else{
  auto* d=reinterpret_cast<__half*>(data);const auto* g=reinterpret_cast<const __half*>(gate);
  for(int i=index*8;i<count;++i)d[i]=output_gate_value(d[i],g[i]);
 }
}
// Retain the in-place FP16 result and quantize that rounded value, exactly
// as a separate static E4M3 activation quantizer would do.
template <bool ProjectedGate = false>
__global__ void apply_output_gate_quantized_kernel(
    uint4* __restrict__ output, const uint4* __restrict__ gate,
    uint64_t* __restrict__ quantized, int vectors, float inverse_scale) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= vectors) return;
  // A projected head has 32 query vectors followed by 32 gate vectors.
  int gate_index = ProjectedGate ? index + (index / 32 + 1) * 32 : index;
  uint4 a = output[index], b = gate[gate_index], out;
  uint64_t packed = 0;
  auto* av = reinterpret_cast<const __half*>(&a);
  auto* bv = reinterpret_cast<const __half*>(&b);
  auto* ov = reinterpret_cast<__half*>(&out);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    __half h = output_gate_value(av[i], bv[i]);
    ov[i] = h;
    packed |= uint64_t(__nv_cvt_float_to_fp8(
        __half2float(h) * inverse_scale, __NV_SATFINITE, __NV_E4M3)) << (8 * i);
  }
  if constexpr (!ProjectedGate) output[index] = out;
  quantized[index] = packed;
}
__device__ __forceinline__ float head_norm_warp_sum(float value) {
  for(int offset=16;offset>0;offset>>=1)
    value += __shfl_down_sync(0xffffffffu,value,offset);
  return value;
}
template <bool CopyGate = true>
__global__ void split_query_gate_norm_kernel(const __half* __restrict__ fused,const __half* __restrict__ weight,__half* __restrict__ output,__half* __restrict__ gate,int rows,float epsilon){
 int lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32;if(row>=rows)return;
 float values[8],sums[8];
 #pragma unroll
 for (int i = 0; i < 8; ++i) {
   int col = i * 32 + lane;
   values[i] = __half2float(fused[(size_t)row * 512 + col]);
   sums[i] = values[i] * values[i];
   if constexpr (CopyGate)
     gate[(size_t)row * 256 + col] = fused[(size_t)row * 512 + 256 + col];
 }
 #pragma unroll
 for(int i=0;i<8;i++)sums[i]=head_norm_warp_sum(sums[i]);
 float total=0;
 #pragma unroll
 for(int i=0;i<8;i++){float partial=__shfl_sync(0xffffffff,sums[i],0);if(lane==i)total=partial;}
 total=head_norm_warp_sum(total);total=__shfl_sync(0xffffffff,total,0);float scale=rsqrtf(total/256.f+epsilon);
 #pragma unroll
 for(int i=0;i<8;i++){float normalized=__half2float(__float2half_rn(values[i]*scale));float gain=__half2float(__float2half_rn(1.f+__half2float(weight[i*32+lane])));output[(size_t)row*256+i*32+lane]=__float2half_rn(normalized*gain);}
}
#endif

}  // namespace

int split_query_and_gate(const void* fused, void* query, void* gate,
                         int tokens, int heads, int head_dim,
                         cudaStream_t stream) {
  if (tokens <= 0 || heads <= 0 || head_dim <= 0) return -1;
#if APXINF_STORAGE_FP16
  if (tokens == 4096 && heads == 16 && head_dim == 256 &&
      ((reinterpret_cast<uintptr_t>(fused) |
        reinterpret_cast<uintptr_t>(query) |
        reinterpret_cast<uintptr_t>(gate)) & 15u) == 0) {
    const char* enabled = std::getenv("APXINF_FP16_QUERY_GATE_VECTOR");
    if (enabled == nullptr || std::strcmp(enabled, "0") != 0) {
      int device;
      cudaDeviceProp properties{};
      if (cudaGetDevice(&device) != cudaSuccess ||
          cudaGetDeviceProperties(&properties, device) != cudaSuccess) return -2;
      if ((properties.major == 10 && properties.minor == 1 &&
           properties.multiProcessorCount == 14) ||
          (properties.major == 11 && properties.minor == 0 &&
           properties.multiProcessorCount == 20)) {
        const int vectors = 4096 * 16 * 256 / 8;
        split_query_and_gate_vector_kernel<<<(vectors + 255) / 256, 256, 0, stream>>>(
            static_cast<const uint4*>(fused), static_cast<uint4*>(query),
            static_cast<uint4*>(gate), vectors);
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
      }
    }
  }
#endif
  const long long total = (long long)tokens * heads * head_dim;
  const int threads = 256;
  const long long blocks = (total + threads - 1) / threads;
  split_query_and_gate_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
      static_cast<const Storage*>(fused),
      static_cast<Storage*>(query), static_cast<Storage*>(gate),
      tokens, heads, head_dim);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

#if APXINF_STORAGE_FP16
int split_query_and_gate_norm(const void* fused, const void* weight,
                              void* query, void* gate, int rows,
                              float epsilon, cudaStream_t stream) {
  if (!fused || !weight || !query || !gate || rows <= 0 ||
      !std::isfinite(epsilon) || epsilon <= 0.0f) return -1;
  split_query_gate_norm_kernel<<<(rows - 1) / 4 + 1, 128, 0, stream>>>(
      static_cast<const __half*>(fused), static_cast<const __half*>(weight),
      static_cast<__half*>(query), static_cast<__half*>(gate), rows, epsilon);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int apply_output_gate_quantized(void* data, const void* gate, void* quantized,
                                long long count, float scale,
                                cudaStream_t stream) {
  if (!data || !gate || !quantized || count <= 0 || count > INT_MAX ||
      count % 8 != 0 || !std::isfinite(scale) || scale <= 0.0f ||
      ((reinterpret_cast<uintptr_t>(data) | reinterpret_cast<uintptr_t>(gate)) & 15u) ||
      (reinterpret_cast<uintptr_t>(quantized) & 7u)) return -1;
  int vectors = static_cast<int>(count / 8);
  apply_output_gate_quantized_kernel<<<(vectors + 255) / 256, 256, 0, stream>>>(
      static_cast<uint4*>(data), static_cast<const uint4*>(gate),
      static_cast<uint64_t*>(quantized), vectors, 1.0f / scale);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
#endif

int apply_output_gate(void* data, const void* gate, long long count,
                      cudaStream_t stream) {
  if (count <= 0) return -1;
#if APXINF_STORAGE_FP16
  if (count == 4096LL * 16 * 256 &&
      ((reinterpret_cast<uintptr_t>(data) |
        reinterpret_cast<uintptr_t>(gate)) & 15u) == 0) {
    const char* enabled = std::getenv("APXINF_FP16_OUTPUT_GATE_VECTOR");
    if (enabled == nullptr || std::strcmp(enabled, "0") != 0) {
      int device;
      cudaDeviceProp properties{};
      if (cudaGetDevice(&device) != cudaSuccess ||
          cudaGetDeviceProperties(&properties, device) != cudaSuccess) return -2;
      if ((properties.major == 10 && properties.minor == 1 &&
           properties.multiProcessorCount == 14) ||
          (properties.major == 11 && properties.minor == 0 &&
           properties.multiProcessorCount == 20)) {
        const int elements = 4096 * 16 * 256;
        apply_output_gate_vector_kernel<<<((elements + 7) / 8 + 255) / 256, 256, 0, stream>>>(
            static_cast<uint4*>(data), static_cast<const uint4*>(gate), elements);
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
      }
    }
  }
#endif
  const int threads = 256;
  const long long blocks = (count + threads - 1) / threads;
  apply_output_gate_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
      static_cast<Storage*>(data),
      static_cast<const Storage*>(gate), count);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace apxinf::cuda_new::attention
