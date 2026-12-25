#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace apxinf::gather::kernels {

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
__device__ inline float to_float(float value) {
  return value;
}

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
__device__ inline float from_float(float value) {
  return value;
}

// Token-embedding gather, optionally scaled by sqrt(width).
//
// The scale is not optional: the Gemma backbone folds it into the embedding
// lookup.  The legacy backend also carries an unscaled same-named overload
// that differs only by `uint32_t` versus `int` parameters. `Scale=true`
// preserves the Gemma path; `Scale=false` serves the portable backend's plain
// embedding contract. Out-of-range ids produce zeros rather than reading past
// the table.
template <class T, bool Scale = true>
__global__ void embedding_lookup(const T* table, const uint32_t* ids, T* output,
                                 int tokens, int width, int vocab_size) {
  const int64_t count = static_cast<int64_t>(tokens) * width;
  const float normalizer = Scale ? sqrtf(static_cast<float>(width)) : 1.0f;
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    const int token = static_cast<int>(index / width);
    const int col = static_cast<int>(index % width);
    const uint32_t id = ids[token];
    output[index] =
        id < static_cast<uint32_t>(vocab_size)
            ? from_float<T>(
                  to_float(table[static_cast<int64_t>(id) * width + col]) *
                  normalizer)
            : from_float<T>(0.0f);
  }
}

// Vision patch-embedding epilogue: projection + learned position embedding,
// plus an optional per-column bias.  `position` is [tokens_per_view, cols] and
// repeats across views.
template <class T>
__global__ void bias_position(const T* projection, const T* bias,
                              const T* position, T* output, int64_t count,
                              int cols, int tokens_per_view) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    const int col = static_cast<int>(index % cols);
    const int token = static_cast<int>((index / cols) % tokens_per_view);
    float value = to_float(projection[index]) +
                  to_float(position[static_cast<int64_t>(token) * cols + col]);
    if (bias != nullptr) value += to_float(bias[col]);
    output[index] = from_float<T>(value);
  }
}

// bias_position with one block per row (grid-stride) and 32-bit column math;
// the same expression per element.
template <class T>
__global__ void bias_position_rows(const T* projection, const T* bias,
                                   const T* position, T* output, int rows,
                                   int cols, int tokens_per_view, bool vectorized) {
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int token = row % tokens_per_view;
    const int64_t offset = static_cast<int64_t>(row) * cols;
    const T* position_row = position + static_cast<int64_t>(token) * cols;
    if (vectorized) {
      // Eight columns per 16-byte access (F16/BF16, cols % 8 == 0, aligned).
      for (int vector = threadIdx.x; vector < cols / 8; vector += blockDim.x) {
        const uint4 p_bits =
            reinterpret_cast<const uint4*>(projection + offset)[vector];
        const uint4 q_bits = reinterpret_cast<const uint4*>(position_row)[vector];
        uint4 b_bits = {};
        if (bias != nullptr) b_bits = reinterpret_cast<const uint4*>(bias)[vector];
        const T* p = reinterpret_cast<const T*>(&p_bits);
        const T* q = reinterpret_cast<const T*>(&q_bits);
        const T* b = reinterpret_cast<const T*>(&b_bits);
        uint4 out_bits;
        T* out = reinterpret_cast<T*>(&out_bits);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float value = to_float(p[i]) + to_float(q[i]);
          if (bias != nullptr) value += to_float(b[i]);
          out[i] = from_float<T>(value);
        }
        reinterpret_cast<uint4*>(output + offset)[vector] = out_bits;
      }
      continue;
    }
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
      float value = to_float(projection[offset + col]) +
                    to_float(position_row[col]);
      if (bias != nullptr) value += to_float(bias[col]);
      output[offset + col] = from_float<T>(value);
    }
  }
}

// rgb_u8_to_patches with one block per patch: the same index mapping and
// normalization per element, with 32-bit math.
template <class T, bool kNhwc>
__global__ void rgb_u8_to_patches_per_patch(const uint8_t* images, T* patches,
                                            int views, int image_size,
                                            int patch_size) {
  const int patches_per_side = image_size / patch_size;
  const int patches_per_view = patches_per_side * patches_per_side;
  const int patch_area = patch_size * patch_size;
  const int patch_width = 3 * patch_area;
  const int patch_count = views * patches_per_view;
  for (int patch_index = blockIdx.x; patch_index < patch_count;
       patch_index += gridDim.x) {
    const int view = patch_index / patches_per_view;
    const int patch_in_view = patch_index - view * patches_per_view;
    const int patch_y = patch_in_view / patches_per_side;
    const int patch_x = patch_in_view - patch_y * patches_per_side;
    T* out = patches + static_cast<int64_t>(patch_index) * patch_width;
    for (int patch_element = threadIdx.x; patch_element < patch_width;
         patch_element += blockDim.x) {
      const int channel = patch_element / patch_area;
      const int pixel_in_patch = patch_element - channel * patch_area;
      const int dy = pixel_in_patch / patch_size;
      const int dx = pixel_in_patch - dy * patch_size;
      const int y = patch_y * patch_size + dy;
      const int x = patch_x * patch_size + dx;
      const int64_t input_index =
          kNhwc ? ((static_cast<int64_t>(view) * image_size + y) * image_size +
                   x) * 3 + channel
                : ((static_cast<int64_t>(view) * 3 + channel) * image_size + y) *
                          image_size + x;
      const float normalized =
          (static_cast<float>(images[input_index]) / 255.0f) * 2.0f - 1.0f;
      out[patch_element] = from_float<T>(normalized);
    }
  }
}

// Normalization recipes of rgb_u8_to_patches; the launcher maps the Gather semantic onto them.
constexpr int kRgbRecipeUnitRange = 0;   // (b / 255) * 2 - 1 with a true FP32 division
constexpr int kRgbRecipeStaged = 1;      // cast, /127.5, -1 with a rounding after each step
constexpr int kRgbRecipeReciprocal = 2;  // ((b * float(1/255)) * 2) - 1, FP32 steps, one output rounding
constexpr float kReciprocal255 = static_cast<float>(1.0 / 255.0);

// Cuts RGB images into flattened patches and maps [0, 255] to [-1, 1].
// Output is [views * patches_per_view, 3 * patch_size * patch_size].
template <class T, bool kNhwc>
__global__ void rgb_u8_to_patches(const uint8_t* images, T* patches, int views,
                                  int image_size, int patch_size, int recipe) {
  const int patches_per_side = image_size / patch_size;
  const int patches_per_view = patches_per_side * patches_per_side;
  const int patch_area = patch_size * patch_size;
  const int patch_width = 3 * patch_area;
  const int64_t count =
      static_cast<int64_t>(views) * patches_per_view * patch_width;
  int64_t output_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; output_index < count; output_index += stride) {
    const int patch_element = static_cast<int>(output_index % patch_width);
    const int patch_index = static_cast<int>(output_index / patch_width);
    const int view = patch_index / patches_per_view;
    const int patch_in_view = patch_index - view * patches_per_view;
    const int patch_y = patch_in_view / patches_per_side;
    const int patch_x = patch_in_view - patch_y * patches_per_side;
    const int channel = patch_element / patch_area;
    const int pixel_in_patch = patch_element - channel * patch_area;
    const int dy = pixel_in_patch / patch_size;
    const int dx = pixel_in_patch - dy * patch_size;
    const int y = patch_y * patch_size + dy;
    const int x = patch_x * patch_size + dx;
    const int64_t input_index =
        kNhwc ? ((static_cast<int64_t>(view) * image_size + y) * image_size +
                 x) * 3 + channel
              : ((static_cast<int64_t>(view) * 3 + channel) * image_size + y) *
                        image_size + x;
    float normalized;
    if (recipe == kRgbRecipeStaged) {
      normalized = __fsub_rn(to_float(from_float<T>(__fdiv_rn(to_float(from_float<T>(static_cast<float>(images[input_index]))), 127.5f))), 1.0f);
    } else if (recipe == kRgbRecipeReciprocal) {
      normalized = __fsub_rn(__fmul_rn(__fmul_rn(static_cast<float>(images[input_index]), kReciprocal255), 2.0f), 1.0f);
    } else {
      normalized = (static_cast<float>(images[input_index]) / 255.0f) * 2.0f - 1.0f;
    }
    patches[output_index] = from_float<T>(normalized);
  }
}

template <class T>
__global__ void replace_rows(const T* input, const T* replacement,
                             const uint32_t* row_map, T* output,
                             int64_t count, int cols,
                             uint32_t replacement_rows) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    const int row = static_cast<int>(index / cols);
    const uint32_t source_row = row_map[row];
    output[index] = source_row < replacement_rows
        ? replacement[static_cast<int64_t>(source_row) * cols + index % cols]
        : input[index];
  }
}

}  // namespace apxinf::gather::kernels
