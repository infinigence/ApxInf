#pragma once

#include <stdint.h>

#include "status.h"
#include "types.h"

/* Per-head query/key normalization and the fused norm+rope decode stage.
 *
 * These launches take BF16 buffers and read their position from a device
 * I32 tensor, so a captured decode graph stays valid as the position
 * advances.
 */
#define APXINF_QK_NORM_ROPE_VERSION 3u

#ifdef __cplusplus
extern "C" {
#endif

/* Fused per-head RMSNorm (weighted, bf16-rounded) + partial rope over
 * [tokens, heads, head_dim]. `positions` is I32 [tokens]. `input` and
 * `output` must not alias. */
apxinf_status_t apxinf_qk_norm_rope_fused(
    const void* input, const void* weight, const void* positions, void* output,
    int64_t tokens, int64_t heads, int64_t head_dim, int64_t rotary_dim,
    float theta, float epsilon, apxinf_cuda_stream_t stream);

/* Fused per-head RMSNorm + partial rope for q and k in one launch over
 * [tokens, q_heads + k_heads, head_dim]. Each side uses its own weight and
 * writes its own output; both sides share `head_dim` and `rotary_dim`.
 * `positions` is I32 [tokens]. `q_output` must not alias `q`, and `k_output`
 * must not alias `k`; `k_output` may be a pre-offset slice of the KV cache row
 * layout (the kernel adds no cache offset). */
apxinf_status_t apxinf_qk_norm_rope_pair(
    const void* q, const void* k, const void* q_weight, const void* k_weight,
    const void* positions, void* q_output, void* k_output, int64_t tokens,
    int64_t q_heads, int64_t k_heads, int64_t head_dim, int64_t rotary_dim,
    float theta, float epsilon, apxinf_cuda_stream_t stream);

/* Copy one `row_elems`-wide BF16 row of `src` into `cache`
 * [capacity, row_elems] at the row index read from `position` (I32 [1]). */
apxinf_status_t apxinf_qk_norm_rope_cache_append_row(
    const void* src, void* cache, const void* position, int64_t row_elems,
    int64_t capacity, apxinf_cuda_stream_t stream);

/* F16 counterpart that scatters one K row and one V row per launch. */
apxinf_status_t apxinf_qk_norm_rope_cache_append_row_dual(
    const void* src_k, const void* src_v, void* cache_k, void* cache_v,
    const void* position, int64_t row_elems, int64_t capacity,
    apxinf_cuda_stream_t stream);

#ifdef __cplusplus
}
#endif
