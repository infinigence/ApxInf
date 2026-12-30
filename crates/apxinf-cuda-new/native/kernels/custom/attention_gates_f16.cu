#define APXINF_STORAGE_NAMESPACE attention_f16
#define APXINF_STORAGE_TYPE __half
#define APXINF_STORAGE_FP16 1
#include "attention_gates_storage.cuh"

// The projected query/gate allocation stays live across suffix attention.
// Leave the gate there and read it directly when producing the FP8 input.
extern "C" int apxinf_attention_query_only_f16(
    const void* fused, const void* weight, void* query, int rows,
    float epsilon, cudaStream_t stream) {
  using namespace apxinf::cuda_new::attention_f16;
  split_query_gate_norm_kernel<false><<<(rows - 1) / 4 + 1, 128, 0, stream>>>(
      static_cast<const __half*>(fused), static_cast<const __half*>(weight),
      static_cast<__half*>(query), nullptr, rows, epsilon);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int apxinf_attention_projected_gate_fp8(
    void* data, const void* fused, void* quantized, int vectors,
    float scale, cudaStream_t stream) {
  using namespace apxinf::cuda_new::attention_f16;
  apply_output_gate_quantized_kernel<true><<<(vectors - 1) / 256 + 1, 256, 0, stream>>>(
      static_cast<uint4*>(data), static_cast<const uint4*>(fused),
      static_cast<uint64_t*>(quantized), vectors, 1.0f / scale);
  return static_cast<int>(cudaGetLastError());
}

namespace {
// One 256-thread CTA per query or KV head. Preserve both half rounding
// boundaries before RoPE, and the two-stage head reduction.
__global__ void prepare_text_decode_scalar(
    const __half* qg, const __half* key, const __half* value,
    const __half* q_weight, const __half* k_weight, int position,
    __half* query, __half* gate, __half* k_dst, __half* v_dst,
    float epsilon, float theta) {
  const int col = threadIdx.x;
  const bool is_q = blockIdx.x < 16;
  const int head = is_q ? blockIdx.x : blockIdx.x - 16;
  const int out = head * 256 + col;
  const float x = __half2float(is_q ? qg[head * 512 + col] : key[out]);
  const float gain = __half2float(__float2half_rn(1.f +
      __half2float((is_q ? q_weight : k_weight)[col])));
  if (is_q) gate[out] = qg[head * 512 + 256 + col];
  else v_dst[out] = value[out];
  __shared__ float sums[8];
  __shared__ __half xy[64];
  float sum = x * x;
#pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
  if (!(col & 31)) sums[col >> 5] = sum;
  __syncthreads();
  if (col < 32) {
    float total = col < 8 ? sums[col] : 0.f;
#pragma unroll
    for (int d = 16; d; d >>= 1) total += __shfl_down_sync(0xffffffffu, total, d);
    if (col == 0) sums[0] = rsqrtf(total / 256.f + epsilon);
  }
  __syncthreads();
  __half y = __float2half_rn(__half2float(__float2half_rn(x * sums[0])) * gain);
  __half* dst = is_q ? query : k_dst;
  if (col < 64) xy[col] = y;
  else dst[out] = y;
  __syncthreads();
  if (col < 32) {
    float freq = __powf(theta, -2.f * float(col) / 64.f);
    float s, c;
    __sincosf(float(position) * freq, &s, &c);
    float lo = __half2float(xy[col]), hi = __half2float(xy[col+32]);
    dst[out] = __float2half_rn(lo*c - hi*s);
    dst[out+32] = __float2half_rn(hi*c + lo*s);
  }
}
}  // namespace

extern "C" int apxinf_qwen35_prepare_text_decode_scalar_f16(
    const void* qg, const void* key, const void* value,
    const void* q_weight, const void* k_weight, int position,
    void* query, void* gate, void* k_cache, void* v_cache,
    size_t offset, float epsilon, float theta, cudaStream_t stream) {
  prepare_text_decode_scalar<<<18, 256, 0, stream>>>(
      static_cast<const __half*>(qg), static_cast<const __half*>(key),
      static_cast<const __half*>(value), static_cast<const __half*>(q_weight),
      static_cast<const __half*>(k_weight), position,
      static_cast<__half*>(query), static_cast<__half*>(gate),
      static_cast<__half*>(k_cache) + offset * 512,
      static_cast<__half*>(v_cache) + offset * 512, epsilon, theta);
  return static_cast<int>(cudaGetLastError());
}
