#pragma once

#include "attention_types.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Prepared self-attention with explicit BF16 stages around FP32 softmax.
 * Callers retain workspace and tile buffers until the stream has consumed them. */
apxinf_status_t apxinf_materialized_bf16_attention_prepare(
    apxinf_runtime_t runtime, void* stream, void* workspace, size_t bytes,
    void** execution);
void apxinf_materialized_bf16_attention_destroy(void* execution);
apxinf_status_t apxinf_materialized_bf16_attention_enqueue(
    void* execution, const void* q, const void* k, const void* v, void* output,
    void* scores, void* probabilities, void* weighted, int tokens, int heads,
    int dim, int value_stride, float scale);

apxinf_status_t apxinf_attention_gate_launch(
    apxinf_runtime_t runtime, const apxinf_attention_gate_spec_t* spec,
    const apxinf_attention_gate_bindings_t* bindings);

typedef struct apxinf_attention_execution* apxinf_attention_execution_t;

// Read-only metadata query: no device allocation, launch, tuning or disk writes.
// Returns false unless this grouped descriptor preserves its actual M1 recipe.
apxinf_status_t apxinf_attention_scalar_rows_compatible(
    apxinf_runtime_t runtime, const apxinf_attention_spec_t* spec,
    const apxinf_attention_policy_t* policy,
    const apxinf_attention_bindings_t* bindings, uint32_t* compatible);

apxinf_status_t apxinf_attention_prepare(
    apxinf_runtime_t runtime, const apxinf_attention_spec_t* spec,
    const apxinf_attention_policy_t* policy,
    const apxinf_attention_bindings_t* bindings,
    apxinf_attention_execution_t* execution);
apxinf_status_t apxinf_attention_enqueue(apxinf_attention_execution_t execution);
// Final prepare only: bind before enqueue/capture. Caller retains the buffer
// for execution/graph lifetime and serializes users of the same scratch block.
uint64_t apxinf_attention_scratch_bytes(apxinf_attention_execution_t execution);
apxinf_status_t apxinf_attention_bind_scratch(apxinf_attention_execution_t execution, void* buffer, uint64_t bytes);
void apxinf_attention_destroy(apxinf_attention_execution_t execution);
const char* apxinf_attention_summary(apxinf_attention_execution_t execution);

apxinf_status_t apxinf_attention_test_validate_candidates(
    apxinf_runtime_t runtime, const apxinf_attention_spec_t* spec,
    const apxinf_attention_policy_t* policy,
    const apxinf_attention_bindings_t* bindings,
    const float* expected_output, uint64_t expected_output_len);

// Allocation-free Qwen3.8 decode fast path. The caller owns one reusable
// workspace and may enqueue consecutive attention layers on the same stream.
int64_t apxinf_decode_attention_workspace_bytes(void);
apxinf_status_t apxinf_decode_attention(
    apxinf_runtime_t runtime, const void* query, const void* key_cache,
    const void* value_cache, void* output, void* workspace,
    int64_t workspace_bytes, int64_t key_tokens, float scale,
    apxinf_cuda_stream_t stream);

// Direct causal BF16 FA2 prefill over head-major `[1, kv_heads, key_capacity,
// head_dim]` caches without gathering K/V into token-major scratch.
apxinf_status_t apxinf_prefill_head_major_attention(
    apxinf_runtime_t runtime, const void* query, const void* key_cache,
    const void* value_cache, void* output, void* softmax_lse,
    int64_t lse_bytes, int64_t query_tokens, int64_t key_tokens,
    int64_t key_capacity, int64_t query_heads, int64_t kv_heads,
    int64_t head_dim, float scale, apxinf_cuda_stream_t stream);

#ifdef __cplusplus
}
#endif
