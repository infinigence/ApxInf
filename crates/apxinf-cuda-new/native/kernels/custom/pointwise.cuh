#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace apxinf::pointwise::kernels {

template <class T>
__device__ float to_float(T value);

template <>
__device__ inline float to_float(__half value) {
  return __half2float(value);
}

template <>
__device__ inline float to_float(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <>
__device__ inline float to_float(float value) { return value; }

template <class T>
__device__ T from_float(float value);

template <>
__device__ inline __half from_float(float value) {
  return __float2half(value);
}

template <>
__device__ inline __nv_bfloat16 from_float(float value) {
  return __float2bfloat16(value);
}

template <>
__device__ inline float from_float(float value) { return value; }

template <class T>
__global__ void multiply(const T* a, const T* b, T* out, int64_t count) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += int64_t(gridDim.x) * blockDim.x)
    out[i] = from_float<T>(__fmul_rn(to_float(a[i]), to_float(b[i])));
}

// Aligned BF16 binary operations: one 16-byte transaction per eight elements.
// Both inputs are loaded before writing, preserving exact in-place operation.
template <bool Euler>
__global__ void binary_bf16_vec8(const uint4* a, const uint4* b, uint4* out,
                                int64_t vectors, float dt) {
  union Pack { uint4 words; unsigned short lanes[8]; };
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < vectors; i += int64_t(gridDim.x) * blockDim.x) {
    Pack x, y, z;
    x.words = a[i];
    y.words = b[i];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float av = __bfloat162float(__ushort_as_bfloat16(x.lanes[j]));
      float bv = __bfloat162float(__ushort_as_bfloat16(y.lanes[j]));
      float value = Euler ? av + dt * bv : __fmul_rn(av, bv);
      z.lanes[j] = __bfloat16_as_ushort(__float2bfloat16(value));
    }
    out[i] = z.words;
  }
}

__device__ __forceinline__ float gelu_tanh(float value) {
  constexpr float kAlpha = 0.7978845608028654f;
  return 0.5f * value *
         (1.0f + tanhf(kAlpha * (value + 0.044715f * value * value * value)));
}

__device__ __forceinline__ float silu(float value) {
  return value / (1.0f + expf(-value));
}

__device__ __forceinline__ float mish(float value) {
  const float softplus = value > 20.0f ? value : log1pf(expf(value));
  return value * tanhf(softplus);
}

// Matches the stable pointwise activation ABI encoding.
enum Activation : int {
  kActivationNone = 0,
  kActivationGelu = 1,
  kActivationSilu = 2,
  kActivationGeluExact = 3,
  kActivationRelu = 4,
  kActivationMish = 5,
  kActivationTanh = 6,
  kActivationLeakyRelu = 7,
  kActivationSigmoid = 8,
  kActivationLeakyReluOnePercent = 9,
  kActivationReluSquared = 10,
};

__device__ __forceinline__ float apply_activation(float value, int activation,
                                                  float negative_slope) {
  if (activation == kActivationGelu) return gelu_tanh(value);
  if (activation == kActivationSilu) return silu(value);
  if (activation == kActivationGeluExact) {
    return 0.5f * value * (1.0f + erff(value * 0.7071067811865475f));
  }
  if (activation == kActivationRelu) return fmaxf(value, 0.0f);
  if (activation == kActivationMish) return mish(value);
  if (activation == kActivationTanh) return tanhf(value);
  if (activation == kActivationLeakyRelu) {
    return value >= 0.0f ? value : negative_slope * value;
  }
  if (activation == kActivationSigmoid) return 1.0f / (1.0f + expf(-value));
  if (activation == kActivationLeakyReluOnePercent) {
    return value >= 0.0f ? value : 0.01f * value;
  }
  if (activation == kActivationReluSquared) {
    const float clamped = fmaxf(value, 0.0f);
    return clamped * clamped;
  }
  return value;
}

// gate_up is [rows, 2 * inner]; the gate half is gelu'd and multiplied by the
// up half, producing [rows, inner].
template <class T>
__global__ void geglu(const T* gate_up, T* output, int rows, int inner) {
  const int64_t count = static_cast<int64_t>(rows) * inner;
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    const int64_t row = index / inner;
    const int col = static_cast<int>(index % inner);
    const T* row_input = gate_up + row * 2 * inner;
    output[index] = from_float<T>(gelu_tanh(to_float(row_input[col])) *
                                  to_float(row_input[inner + col]));
  }
}

// Optional per-column bias followed by an optional activation.  A null bias
// with kActivationNone is a plain copy and is rejected by the contract.
//
// `round_bias` rounds `input + bias` to the tensor dtype before the
// activation.  A producer that defers its bias and is read again by an
// activation needs that intermediate rounding to match the value it would
// have written itself.
template <class T>
__global__ void bias_activation(const T* input, const T* bias, T* output,
                                int64_t count, int cols, int activation,
                                int round_bias, float negative_slope) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    float value = to_float(input[index]);
    if (bias != nullptr) value += to_float(bias[index % cols]);
    if (round_bias != 0) value = to_float(from_float<T>(value));
    output[index] = from_float<T>(apply_activation(value, activation,
                                                   negative_slope));
  }
}

// bias holds [2 * cols]: scale then shift.
template <class T>
__global__ void affine(const T* input, const T* bias, T* output, int64_t count,
                       int cols) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    const int col = static_cast<int>(index % cols);
    output[index] = from_float<T>(to_float(input[index]) *
                                      to_float(bias[col]) +
                                  to_float(bias[cols + col]));
  }
}

// output = input * sigmoid(secondary), same width.
template <class T>
__global__ void glu_separate(const T* input, const T* secondary, T* output,
                             int64_t count) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    const float gate = to_float(secondary[index]);
    output[index] =
        from_float<T>(to_float(input[index]) / (1.0f + expf(-gate)));
  }
}

// input is [rows, 2 * cols]: the a half then the b half.  The optional
// secondary is added element-wise to the a/b halves before the gate.
template <class T>
__global__ void tanh_sigmoid_gate(const T* input, const T* secondary,
                                  T* output, int64_t count, int cols) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    const int64_t row = index / cols;
    const int col = static_cast<int>(index % cols);
    const int64_t source = row * 2 * cols;
    float t = to_float(input[source + col]);
    float s = to_float(input[source + cols + col]);
    if (secondary != nullptr) {
      t += to_float(secondary[source + col]);
      s += to_float(secondary[source + cols + col]);
    }
    output[index] = from_float<T>(tanhf(t) / (1.0f + expf(-s)));
  }
}

// Partition whole rows into four bands. Corresponding vectors in each
// band share a bias load. The final band may be short or empty.
constexpr int vision_gelu_bands = 4;
__host__ __device__ constexpr int64_t vision_gelu_band_vectors(int rows) {
  return ((static_cast<int64_t>(rows) + vision_gelu_bands - 1) /
          vision_gelu_bands) * (4304 / 8);
}

__global__ void vision_bias_gelu_f16(const uint4* input, const uint4* bias,
                                     uint4* output, int rows) {
  constexpr int vectors = 4304 / 8;
  const int64_t stride = vision_gelu_band_vectors(rows);
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= stride) return;
  const unsigned local = (blockIdx.x % vectors) * blockDim.x + threadIdx.x;
  const uint4 b = bias[local % vectors];
#pragma unroll
  for (int band = 0; band < vision_gelu_bands; ++band) {
    const int64_t idx = i + band * stride;
    if (idx >= static_cast<int64_t>(rows) * vectors) return;
    const uint4 x = input[idx];
    uint4 y;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v = __half2float(reinterpret_cast<const __half*>(&x)[j]) +
                      __half2float(reinterpret_cast<const __half*>(&b)[j]);
      reinterpret_cast<__half*>(&y)[j] =
          __float2half(gelu_tanh(__half2float(__float2half(v))));
    }
    output[idx] = y;
  }
}

// bias_activation for rows of whole 16-byte vectors: grid-stride over rows,
// eight contiguous columns per thread, 32-bit column math. Each element is
// computed by the same expression as bias_activation.
template <class T>
__global__ void bias_activation_rows8(const T* input, const T* bias, T* output,
                                      int rows, int cols, int activation,
                                      int round_bias, float negative_slope) {
  const int vectors = cols / 8;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t offset = static_cast<int64_t>(row) * cols;
    for (int vector = threadIdx.x; vector < vectors; vector += blockDim.x) {
      uint4 in_bits = reinterpret_cast<const uint4*>(input + offset)[vector];
      uint4 bias_bits = {};
      if (bias != nullptr) bias_bits = reinterpret_cast<const uint4*>(bias)[vector];
      const T* in = reinterpret_cast<const T*>(&in_bits);
      const T* b = reinterpret_cast<const T*>(&bias_bits);
      uint4 out_bits;
      T* out = reinterpret_cast<T*>(&out_bits);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float value = to_float(in[i]);
        if (bias != nullptr) value += to_float(b[i]);
        if (round_bias != 0) value = to_float(from_float<T>(value));
        out[i] = from_float<T>(apply_activation(value, activation, negative_slope));
      }
      reinterpret_cast<uint4*>(output + offset)[vector] = out_bits;
    }
  }
}

// One explicit-Euler flow-matching step: state + dt * velocity.
template <class T>
__global__ void euler_update(const T* state, const T* velocity, T* output,
                             int64_t count, float dt) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    output[index] = from_float<T>(to_float(state[index]) +
                                  dt * to_float(velocity[index]));
  }
}

}  // namespace apxinf::pointwise::kernels
