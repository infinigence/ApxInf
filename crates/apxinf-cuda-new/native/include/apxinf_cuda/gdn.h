#pragma once

#include "gdn_types.h"

#ifdef __cplusplus
extern "C" {
#endif

apxinf_status_t apxinf_gdn_launch(
    apxinf_runtime_t runtime, const apxinf_gdn_spec_t* spec,
    const apxinf_gdn_bindings_t* bindings);

apxinf_status_t apxinf_gdn_prepare_fixed(
    int32_t device, int32_t head_k_dim, int32_t head_v_dim,
    int32_t chunk_size);

int32_t apxinf_gdn_qk_bf16_supported(
    int32_t device, int32_t recurrent, int32_t head_k_dim,
    int32_t head_v_dim, int32_t chunk_size);

apxinf_status_t apxinf_gdn_chunk_scan_prepare(int32_t device);

// Scratch bytes apxinf_gdn_prefill needs for TMA rewrites.
int64_t apxinf_gdn_prefill_workspace_bytes(int64_t v_heads,
                                           int64_t num_seqs);
apxinf_status_t apxinf_gdn_recurrent_verify(
    void* state, const void* q, const void* k, const void* v,
    const void* decay, const void* beta, void* output, void* checkpoints,
    int64_t tokens, int64_t v_heads, int64_t k_heads, int64_t v_dim,
    int64_t k_dim, int64_t q_row_stride, int64_t k_row_stride,
    int64_t v_row_stride, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_recurrent_verify_from_source(
    void* state, const void* source, const void* q, const void* k, const void* v,
    const void* decay, const void* beta, void* output, void* checkpoints,
    int64_t tokens, int64_t v_heads, int64_t k_heads, int64_t v_dim,
    int64_t k_dim, int64_t q_row_stride, int64_t k_row_stride,
    int64_t v_row_stride, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_causal_conv_verify(
    void* window, const void* input, const void* weight, void* output,
    void* checkpoints, int64_t tokens, int64_t channels,
    int64_t kernel_width, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_l2_normalize_heads_seq(
    void* data, int64_t tokens, int64_t heads, int64_t head_dim,
    int64_t row_stride, float epsilon, apxinf_cuda_stream_t stream);


apxinf_status_t apxinf_gdn_conv_prepare(
    const void* input, const void* weight, void* window, void* q_out,
    void* k_out, void* v_out, const void* decay, void* alpha,
    int64_t tokens, int64_t k_heads, int64_t v_heads, float epsilon,
    apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_recurrent_step(
    void* state, const void* q, const void* k, const void* v,
    const void* decay, const void* beta, void* output, int64_t v_heads,
    int64_t k_heads, int64_t v_dim, int64_t k_dim,
    apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_gated_norm(const void* input, const void* gate,
                                      const void* weight, void* output,
                                      int64_t heads, int64_t head_dim,
                                      float epsilon,
                                      apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_gated_norm_quantize(
    const void* input, const void* gate, const void* weight, void* output,
    void* quantized, int64_t rows, int32_t fp16_input, float epsilon,
    float input_scale,
    apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_causal_conv_step(void* window, const void* input,
                                            const void* weight, void* output,
                                            int64_t channels,
                                            int64_t kernel_width,
                                            apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_widen_f16_to_bf16(const void* input, void* output,
                                             int64_t count,
                                             apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_prepare_prefill(
    const void* fused, void* q_out, void* k_out, void* v_out, const void* g,
    void* alpha, int64_t tokens, int64_t row_width, int64_t k_heads,
    int64_t v_heads, int64_t dim, float epsilon, apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_prefill(
    const void* q, const void* k, const void* v, void* out,
    const void* gate_log, const void* beta, const void* cu_seqlens,
    void* state, void* tensor_map_workspace, int64_t tokens, int64_t q_heads,
    int64_t v_heads, int64_t num_seqs, float scale,
    apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_causal_conv_forward(
    const void* input, const void* weight, void* output, void* window,
    int64_t tokens, int64_t channels, int64_t kernel_width,
    apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_decay_and_beta_seq(
    const void* a, const void* b, const void* a_log, const void* dt_bias,
    void* decay, void* beta, int64_t tokens, int64_t heads,
    apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_gated_norm_seq_f16(
    const void* input, const void* gate, const void* weight, void* output,
    int64_t tokens, int64_t heads, int64_t head_dim, float epsilon,
    apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_gated_norm_seq(
    const void* input, const void* gate, const void* weight, void* output,
    int64_t tokens, int64_t heads, int64_t head_dim, float epsilon,
    apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_l2_normalize_heads(void* data, int64_t heads,
                                              int64_t head_dim, float epsilon,
                                              apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_decay_and_beta(const void* a, const void* b,
                                          const void* a_log,
                                          const void* dt_bias, void* decay,
                                          void* beta, int64_t heads,
                                          apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gdn_chunk_scan(
    const void* q, const void* k, const void* v, const void* g,
    const void* beta, void* out, void* state, int64_t seq_padded,
    int64_t v_heads, int64_t k_heads, int64_t chunk_size, int64_t k_dim,
    int64_t num_chunks, int64_t q_row_stride, int64_t k_row_stride,
    int64_t v_row_stride, apxinf_cuda_stream_t stream);

/* Fixed IEEE-half storage variants; recurrence remains FP32. */
apxinf_status_t apxinf_gdn_recurrent_step_storage_f16(
    void* state, const void* q, const void* k, const void* v,
    const void* decay, const void* beta, void* output, int64_t v_heads,
    int64_t k_heads, int64_t v_dim, int64_t k_dim,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_recurrent_verify_storage_f16(
    void* state, const void* q, const void* k, const void* v,
    const void* decay, const void* beta, void* output, void* checkpoints,
    int64_t tokens, int64_t v_heads, int64_t k_heads, int64_t v_dim,
    int64_t k_dim, int64_t q_row_stride, int64_t k_row_stride,
    int64_t v_row_stride, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_recurrent_verify_from_source_storage_f16(
    void* state, const void* source, const void* q, const void* k, const void* v,
    const void* decay, const void* beta, void* output, void* checkpoints,
    int64_t tokens, int64_t v_heads, int64_t k_heads, int64_t v_dim,
    int64_t k_dim, int64_t q_row_stride, int64_t k_row_stride,
    int64_t v_row_stride, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_gated_norm_storage_f16(const void* input, const void* gate,
                                      const void* weight, void* output,
                                      int64_t heads, int64_t head_dim,
                                      float epsilon,
                                      apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_gated_norm_quantize_storage_f16(
    const void* input, const void* gate, const void* weight, void* output,
    void* quantized, int64_t rows, int32_t fp16_input, float epsilon,
    float input_scale,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_causal_conv_step_storage_f16(void* window, const void* input,
                                            const void* weight, void* output,
                                            int64_t channels,
                                            int64_t kernel_width,
                                            apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_causal_conv_verify_storage_f16(
    void* window, const void* input, const void* weight, void* output,
    void* checkpoints, int64_t tokens, int64_t channels,
    int64_t kernel_width, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_widen_f16_to_bf16_storage_f16(const void* input, void* output,
                                             int64_t count,
                                             apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_prepare_prefill_storage_f16(
    const void* fused, void* q_out, void* k_out, void* v_out, const void* g,
    void* alpha, int64_t tokens, int64_t row_width, int64_t k_heads,
    int64_t v_heads, int64_t dim, float epsilon, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_conv_prepare_storage_f16(
    const void* input, const void* weight, void* window, void* q_out,
    void* k_out, void* v_out, const void* decay, void* alpha,
    int64_t tokens, int64_t k_heads, int64_t v_heads, float epsilon,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_prefill_storage_f16(
    const void* q, const void* k, const void* v, void* out,
    const void* gate_log, const void* beta, const void* cu_seqlens,
    void* state, void* tensor_map_workspace, int64_t tokens, int64_t q_heads,
    int64_t v_heads, int64_t num_seqs, float scale,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_causal_conv_forward_storage_f16(
    const void* input, const void* weight, void* output, void* window,
    int64_t tokens, int64_t channels, int64_t kernel_width,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_decay_and_beta_seq_storage_f16(
    const void* a, const void* b, const void* a_log, const void* dt_bias,
    void* decay, void* beta, int64_t tokens, int64_t heads,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_gated_norm_seq_storage_f16(
    const void* input, const void* gate, const void* weight, void* output,
    int64_t tokens, int64_t heads, int64_t head_dim, float epsilon,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_gated_norm_seq_f16_storage_f16(
    const void* input, const void* gate, const void* weight, void* output,
    int64_t tokens, int64_t heads, int64_t head_dim, float epsilon,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_l2_normalize_heads_storage_f16(void* data, int64_t heads,
                                              int64_t head_dim, float epsilon,
                                              apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_l2_normalize_heads_seq_storage_f16(
    void* data, int64_t tokens, int64_t heads, int64_t head_dim,
    int64_t row_stride, float epsilon, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_decay_and_beta_storage_f16(const void* a, const void* b,
                                          const void* a_log,
                                          const void* dt_bias, void* decay,
                                          void* beta, int64_t heads,
                                          apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_gdn_chunk_scan_storage_f16(
    const void* q, const void* k, const void* v, const void* g,
    const void* beta, void* out, void* state, int64_t seq_padded,
    int64_t v_heads, int64_t k_heads, int64_t chunk_size, int64_t k_dim,
    int64_t num_chunks, int64_t q_row_stride, int64_t k_row_stride,
    int64_t v_row_stride, apxinf_cuda_stream_t stream);

#ifdef __cplusplus
}
#endif
