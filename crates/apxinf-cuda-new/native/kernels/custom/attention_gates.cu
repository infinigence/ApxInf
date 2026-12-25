// Copyright 2026 ApxInf contributors.

#include "attention_gates.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace apxinf::cuda_new::attention {
namespace {
// q_proj emits [tokens, 2 * heads * head_dim]: the query in the first half of
// each head's slot and its gate in the second (`attn_output_gate: true`).
// See apply_output_gate_kernel for what is done with that gate.
__global__ void split_query_and_gate_kernel(
    const __nv_bfloat16* __restrict__ fused, __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ gate, int tokens, int heads, int head_dim) {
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
__global__ void apply_output_gate_kernel(__nv_bfloat16* __restrict__ data,
                                         const __nv_bfloat16* __restrict__ gate,
                                         long long count) {
  const long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float z = __bfloat162float(gate[index]);
  data[index] =
      __float2bfloat16(__bfloat162float(data[index]) / (1.0f + __expf(-z)));
}

// Attention output gate (sigmoid) + per-tensor E4M3 quantization in one
// launch. The gated value is rounded to BF16 before scaling, matching
// apply_output_gate followed by the scalar quantization kernel.
__global__ void gate_quantize_kernel(const __nv_bfloat16* __restrict__ data,
                                     const __nv_bfloat16* __restrict__ gate,
                                     uint8_t* __restrict__ output,
                                     long long count, float inverse_scale) {
  const long long vectors = count / 8;
  const long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (index < vectors) {
    const uint4 packed_data = reinterpret_cast<const uint4*>(data)[index];
    const uint4 packed_gate = reinterpret_cast<const uint4*>(gate)[index];
    const auto* dv = reinterpret_cast<const __nv_bfloat16*>(&packed_data);
    const auto* gv = reinterpret_cast<const __nv_bfloat16*>(&packed_gate);
    uint64_t packed = 0;
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      const float z = __bfloat162float(gv[element]);
      const __nv_bfloat16 gated =
          __float2bfloat16(__bfloat162float(dv[element]) / (1.0f + __expf(-z)));
      const uint8_t code = __nv_cvt_float_to_fp8(
          __bfloat162float(gated) * inverse_scale, __NV_SATFINITE, __NV_E4M3);
      packed |= static_cast<uint64_t>(code) << (8 * element);
    }
    reinterpret_cast<uint64_t*>(output)[index] = packed;
    return;
  }
  const long long tail = vectors * 8 + (index - vectors);
  if (tail < count) {
    const float z = __bfloat162float(gate[tail]);
    const __nv_bfloat16 gated =
        __float2bfloat16(__bfloat162float(data[tail]) / (1.0f + __expf(-z)));
    output[tail] = __nv_cvt_float_to_fp8(__bfloat162float(gated) * inverse_scale,
                                         __NV_SATFINITE, __NV_E4M3);
  }
}

// Attention output gate (sigmoid) + per-tensor E4M3 quantization reading the
// gate half directly from the interleaved `[tokens, heads, 2*head_dim]`
// projection output. Same numerics as gate_quantize_kernel.
__global__ void gate_quantize_projection_kernel(
    const uint4* __restrict__ data, const uint4* __restrict__ fused,
    uint2* __restrict__ output, long long vectors, int heads, int head_dim,
    float inverse_scale) {
  const long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (index >= vectors) return;
  const long long vectors_per_head = head_dim / 8;
  const long long vectors_per_token = (long long)heads * vectors_per_head;
  const long long token = index / vectors_per_token;
  const long long rem = index - token * vectors_per_token;
  const long long head = rem / vectors_per_head;
  const long long within = rem - head * vectors_per_head;
  const long long fused_index =
      (token * heads + head) * (2 * vectors_per_head) +
      vectors_per_head + within;
  const uint4 value = data[index];
  const uint4 gate_value = fused[fused_index];
  const __nv_bfloat16* elements = reinterpret_cast<const __nv_bfloat16*>(&value);
  const __nv_bfloat16* gate_elements =
      reinterpret_cast<const __nv_bfloat16*>(&gate_value);
  float gated[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float z = __bfloat162float(gate_elements[i]);
    gated[i] = __bfloat162float(__float2bfloat16(
        __bfloat162float(elements[i]) / (1.0f + __expf(-z))));
  }
  uint2 packed_output;
  auto* pairs = reinterpret_cast<uint16_t*>(&packed_output);
#pragma unroll
  for (int offset = 0; offset < 4; ++offset)
    pairs[offset] = __nv_cvt_float2_to_fp8x2(
        make_float2(gated[2 * offset] * inverse_scale,
                    gated[2 * offset + 1] * inverse_scale),
        __NV_SATFINITE, __NV_E4M3);
  output[index] = packed_output;
}

}  // namespace

int gate_quantize(const void* data, const void* gate, void* output,
                  long long count, float input_scale, cudaStream_t stream) {
  if (count <= 0 || !(input_scale > 0.0f)) return -1;
  const int threads = 256;
  const long long work = count / 8 + count % 8;
  const long long blocks = (work + threads - 1) / threads;
  gate_quantize_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(data),
      static_cast<const __nv_bfloat16*>(gate),
      static_cast<uint8_t*>(output), count, 1.0f / input_scale);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gate_quantize_projection(const void* data, const void* fused,
                             void* output, int tokens, int heads, int head_dim,
                             float input_scale, cudaStream_t stream) {
  if (tokens <= 0 || heads <= 0 || head_dim <= 0 || head_dim % 8 != 0 ||
      !(input_scale > 0.0f))
    return -1;
  const long long count = (long long)tokens * heads * head_dim;
  if (reinterpret_cast<uintptr_t>(data) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(fused) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(output) % 8 != 0)
    return -2;
  const long long vectors = count / 8;
  const int threads = 256;
  const long long blocks = (vectors + threads - 1) / threads;
  gate_quantize_projection_kernel<<<static_cast<int>(blocks), threads, 0,
                                    stream>>>(
      static_cast<const uint4*>(data), static_cast<const uint4*>(fused),
      static_cast<uint2*>(output), vectors, heads, head_dim,
      1.0f / input_scale);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int split_query_and_gate(const void* fused, void* query, void* gate,
                         int tokens, int heads, int head_dim,
                         cudaStream_t stream) {
  if (tokens <= 0 || heads <= 0 || head_dim <= 0) return -1;
  const long long total = (long long)tokens * heads * head_dim;
  const int threads = 256;
  const long long blocks = (total + threads - 1) / threads;
  split_query_and_gate_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(fused),
      static_cast<__nv_bfloat16*>(query), static_cast<__nv_bfloat16*>(gate),
      tokens, heads, head_dim);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int apply_output_gate(void* data, const void* gate, long long count,
                      cudaStream_t stream) {
  if (count <= 0) return -1;
  const int threads = 256;
  const long long blocks = (count + threads - 1) / threads;
  apply_output_gate_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
      static_cast<__nv_bfloat16*>(data),
      static_cast<const __nv_bfloat16*>(gate), count);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace apxinf::cuda_new::attention
