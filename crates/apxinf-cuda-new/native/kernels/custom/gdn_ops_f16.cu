// Copyright 2026 ApxInf contributors.
// Compile the shared arithmetic with an explicit storage contract.
#define APXINF_STORAGE_NAMESPACE gdn_ops_f16
#define APXINF_STORAGE_TYPE __half
#define APXINF_CONV_STORAGE_TYPE __half
#define APXINF_STORAGE_FP16 1
#include "gdn_ops_storage.cuh"

namespace {
__global__ void write_single_sequence_offsets(int* offsets, int tokens) {
  offsets[0] = 0;
  offsets[1] = tokens;
}
}  // namespace

extern "C" int apxinf_gdn_single_sequence_offsets(
    void* offsets, int tokens, cudaStream_t stream) {
  write_single_sequence_offsets<<<1, 1, 0, stream>>>(static_cast<int*>(offsets), tokens);
  return static_cast<int>(cudaGetLastError());
}

namespace {
// Qwen3.5 FP16, 16 Q + 16 K + 32 V heads. Each warp handles one
// 128-channel head. The first block computes the independent scalar gates.
__global__ void decode_conv_norm_gates(
    __half* window, const __half* input, const __half* weights, __half* output,
    const __half* a, const __half* b, const float* a_log, const __half* bias,
    float* decay, float* beta, float epsilon) {
  const int lane = threadIdx.x;
  if (blockIdx.x == 0) {
    float shifted = __half2float(a[lane]) + __half2float(bias[lane]);
    float softplus = shifted > 20.f ? shifted : log1pf(__expf(shifted));
    decay[lane] = -__expf(a_log[lane]) * softplus;
    beta[lane] = 1.f / (1.f + __expf(-__half2float(b[lane])));
    return;
  }
  const int head = blockIdx.x - 1;
  const int base = head * 128 + lane;
  float y[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    int c = base + p * 32;
    uint2 old = reinterpret_cast<const uint2*>(window)[c];
    uint2 taps = reinterpret_cast<const uint2*>(weights)[c];
    uint2 next = make_uint2((old.x >> 16) | (old.y << 16),
                           (old.y >> 16) | (unsigned(__half_as_ushort(input[c])) << 16));
    reinterpret_cast<uint2*>(window)[c] = next;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc += __half2float(reinterpret_cast<const __half*>(&next)[j]) *
             __half2float(reinterpret_cast<const __half*>(&taps)[j]);
    }
    // Retain the original SiLU store rounding before the L2 reduction.
    y[p] = __half2float(__float2half_rn(acc / (1.f + __expf(-acc))));
  }
  if (head < 32) {
    float sum = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) sum += y[p] * y[p];
#pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    float scale = rsqrtf(__shfl_sync(0xffffffffu, sum, 0) + epsilon);
#pragma unroll
    for (int p = 0; p < 4; ++p) y[p] *= scale;
  }
#pragma unroll
  for (int p = 0; p < 4; ++p) output[base + p * 32] = __float2half_rn(y[p]);
}
}  // namespace

extern "C" int apxinf_qwen35_decode_conv_norm_gates(
    void* window, const void* input, const void* weights, void* output,
    const void* a, const void* b, const void* a_log, const void* bias,
    void* decay, void* beta, float epsilon, cudaStream_t stream) {
  decode_conv_norm_gates<<<65, 32, 0, stream>>>(
      static_cast<__half*>(window), static_cast<const __half*>(input),
      static_cast<const __half*>(weights), static_cast<__half*>(output),
      static_cast<const __half*>(a), static_cast<const __half*>(b),
      static_cast<const float*>(a_log), static_cast<const __half*>(bias),
      static_cast<float*>(decay), static_cast<float*>(beta), epsilon);
  return static_cast<int>(cudaGetLastError());
}

// The projection consumes only E4M3. Preserve the intermediate half rounding
// while keeping the rounded value local to the producing thread.
extern "C" int apxinf_gdn_prefill_fp8_only(
    const void* input, const void* gate, const void* weight, void* quantized,
    int rows, float epsilon, float scale, cudaStream_t stream) {
  using namespace apxinf::cuda_new::gdn_ops_f16;
  gated_norm_quantize_kernel<__half, false><<<(rows - 1) / 4 + 1, 128, 0, stream>>>(
      static_cast<const __half*>(input), static_cast<const __half*>(gate),
      static_cast<const __half*>(weight), nullptr,
      static_cast<uint8_t*>(quantized), rows, epsilon, 1.0f / scale);
  return static_cast<int>(cudaGetLastError());
}
