// Copyright 2026 ApxInf contributors.
#pragma once

#include <cuda_runtime_api.h>

namespace apxinf::cuda_new::attention {

int split_query_and_gate(const void* fused, void* query, void* gate,
                         int tokens, int heads, int head_dim,
                         cudaStream_t stream);
int apply_output_gate(void* data, const void* gate, long long count,
                      cudaStream_t stream);
// Attention output gate (sigmoid, BF16-rounded) followed by per-tensor E4M3
// quantization.
int gate_quantize(const void* data, const void* gate, void* output,
                  long long count, float input_scale, cudaStream_t stream);
// Same output gate + quantization, reading the gate half directly from the
// interleaved [tokens, heads, 2*head_dim] projection output.
int gate_quantize_projection(const void* data, const void* fused, void* output,
                             int tokens, int heads, int head_dim,
                             float input_scale, cudaStream_t stream);

}  // namespace apxinf::cuda_new::attention
