// Copyright 2026 ApxInf contributors.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace apxinf::cuda_new::code2wav {

// out = x + (1 / exp(beta)) * sin(x * exp(alpha))^2, every intermediate
// rounded to bf16 in the order the reference does.
int snake_beta(const void* input, const void* alpha_exp, const void* beta_exp,
               void* output, int64_t rows, int64_t channels,
               cudaStream_t stream);

// The same activation with the convolution bias folded in, bit-identical to a
// separate bias add followed by snake_beta.
int snake_beta_bias(const void* input, const void* bias, const void* alpha_exp,
                    const void* beta_exp, void* output, int64_t rows,
                    int64_t channels, cudaStream_t stream);

// out = round(round(residual + bias[c]) + current), the bias add fused into the
// residual sum.
int add_bias_residual(const void* residual, const void* current, const void* bias,
                      void* output, int64_t rows, int64_t cols,
                      cudaStream_t stream);

// Elementwise clamp to [low, high].
int clamp_bf16(const void* input, void* output, int64_t count, float low,
               float high, cudaStream_t stream);

// out = x * gamma[c].
int channel_scale(const void* input, const void* gamma, void* output,
                  int64_t rows, int64_t channels, cudaStream_t stream);

// Causal sliding-window attention over [tokens, heads, head_dim]; query i
// attends to keys [max(0, i - window + 1), i].
int window_attention(const void* query, const void* key, const void* value,
                     void* output, int tokens, int heads, int head_dim,
                     int window, float scale, cudaStream_t stream);

// Reference RMSNorm: out = weight * bf16(bf16(x * rsqrt(mean(x^2) + eps))),
// the normalized value rounded before the weight multiplication.
int rms_norm_hf(const void* input, const void* weight, void* output,
                int64_t rows, int64_t cols, float eps, cudaStream_t stream);

}  // namespace apxinf::cuda_new::code2wav
