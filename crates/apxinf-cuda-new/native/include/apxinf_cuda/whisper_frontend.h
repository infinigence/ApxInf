#pragma once

#include <stdint.h>

#include "status.h"
#include "types.h"

/* Whisper log-mel frontend element-wise stages.
 *
 * The frontend reuses the GEMM operator for the DFT projections and the mel
 * filterbank; these launches cover the nonlinear stages between them:
 *
 *   power:   power[i] = re[i] * re[i] + im[i] * im[i]
 *            (float32 in, float32 out, count elements)
 *
 *   log_mel: out = (max(log10(clamp(spec, 1e-10)), global_max - 8) + 4) / 4
 *            cast to float16. The global max is reduced over the whole spec
 *            buffer on device (two passes: reduce, then transform).
 */
#define APXINF_WHISPER_FRONTEND_VERSION 1u

typedef struct {
  const void* re;
  const void* im;
  void* power;
  apxinf_cuda_stream_t stream;
} apxinf_whisper_power_bindings_t;

typedef struct {
  const void* spec;
  void* out_f16;
  void* max_scratch; /* float32, blocks+1: per-block maxima then global max */
  apxinf_cuda_stream_t stream;
} apxinf_whisper_log_mel_bindings_t;

typedef struct {
  const void* waveform; /* float32 [n_samples] */
  const void* hann;     /* float32 [n_fft] */
  void* frames;         /* float32 [frames, n_fft] */
  apxinf_cuda_stream_t stream;
} apxinf_whisper_frames_bindings_t;

#ifdef __cplusplus
extern "C" {
#endif

apxinf_status_t apxinf_whisper_frames_launch(
    apxinf_runtime_t runtime, int64_t n_samples, int64_t n_fft, int64_t hop,
    int64_t pad, int64_t frames,
    const apxinf_whisper_frames_bindings_t* bindings);

apxinf_status_t apxinf_whisper_power_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_power_bindings_t* bindings);

apxinf_status_t apxinf_magnitude_spectrum_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_power_bindings_t* bindings);

apxinf_status_t apxinf_log_clamp_f32_launch(
    apxinf_runtime_t runtime, int64_t count, float floor_value,
    const apxinf_whisper_power_bindings_t* bindings);

apxinf_status_t apxinf_tanh_bf16_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_power_bindings_t* bindings);

apxinf_status_t apxinf_temporal_statistics_bf16_launch(
    apxinf_runtime_t runtime, int64_t rows, int64_t cols,
    const apxinf_whisper_power_bindings_t* bindings);

/* Split a packed [T, 3E] QKV projection into contiguous
 * [T, E] Q, K, V tensors (single kernel, no per-token copies). */
typedef struct {
  const void* qkv;
  void* q;
  void* k;
  void* v;
  apxinf_cuda_stream_t stream;
} apxinf_whisper_qkv_split_bindings_t;

apxinf_status_t apxinf_whisper_qkv_split_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t embed,
    const apxinf_whisper_qkv_split_bindings_t* bindings);

/* Encoder element-wise helpers (F16). */
typedef struct {
  const void* a;
  const void* b;
  void* out;   /* out = a + b, element-wise, clamped to +-64504 (F16 max - 1000) */
  apxinf_cuda_stream_t stream;
} apxinf_whisper_add_bindings_t;

typedef struct {
  void* x;     /* in-place x *= scale (exact for power-of-two scales) */
  apxinf_cuda_stream_t stream;
} apxinf_whisper_scale_bindings_t;

apxinf_status_t apxinf_whisper_add_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_add_bindings_t* bindings);

apxinf_status_t apxinf_whisper_scale_launch(
    apxinf_runtime_t runtime, int64_t count, float scale,
    const apxinf_whisper_scale_bindings_t* bindings);

apxinf_status_t apxinf_whisper_log_mel_launch(
    apxinf_runtime_t runtime, int64_t rows, int64_t cols,
    const apxinf_whisper_log_mel_bindings_t* bindings);


/* Decoder helpers (F16). */

/* out[t, :] = table[ids[t], :] for an F16 [vocab, hidden] table and I32
 * ids [tokens]; out is [tokens, hidden] F16. No sqrt scaling (Whisper
 * scale_embedding is false). Out-of-range ids produce zeros. */
typedef struct {
  const void* table;
  const void* ids; /* int32 [tokens] */
  void* out;
  apxinf_cuda_stream_t stream;
} apxinf_whisper_gather_bindings_t;

/* Index of the largest F16 value in `count` contiguous logits (first
 * occurrence wins, matching torch.argmax). Writes one int32. */
typedef struct {
  const void* logits; /* __half [count] */
  void* index;        /* int32 [1] */
  apxinf_cuda_stream_t stream;
} apxinf_whisper_argmax_bindings_t;

apxinf_status_t apxinf_whisper_gather_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t hidden, int64_t vocab,
    const apxinf_whisper_gather_bindings_t* bindings);

apxinf_status_t apxinf_whisper_argmax_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_argmax_bindings_t* bindings);

/* Split a packed [T, 3E] QKV projection and apply the query scale in the same
 * pass. Bit-identical to apxinf_whisper_qkv_split_launch followed by
 * apxinf_whisper_scale_launch on Q for power-of-two scales. */
typedef struct {
  const void* qkv;
  void* q;
  void* k;
  void* v;
  apxinf_cuda_stream_t stream;
} apxinf_whisper_qkv_split_scale_bindings_t;

apxinf_status_t apxinf_whisper_qkv_split_scale_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t embed, float q_scale,
    const apxinf_whisper_qkv_split_scale_bindings_t* bindings);

/* Split a packed [T, 3E] QKV projection, apply the query scale, and scatter
 * the K/V rows into the per-layer caches at position[0], all in one pass.
 * Bit-identical to apxinf_whisper_qkv_split_scale_launch followed by a
 * cache row append of the split K/V. `row_elems` is one cache row (== embed),
 * `capacity` its row count. */
typedef struct {
  const void* qkv;
  void* q;
  void* k;
  void* v;
  void* cache_k;
  void* cache_v;
  const void* position; /* int32 [1] */
  apxinf_cuda_stream_t stream;
} apxinf_whisper_qkv_split_scale_append_bindings_t;

apxinf_status_t apxinf_whisper_qkv_split_scale_append_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t embed, float q_scale,
    int64_t row_elems, int64_t capacity,
    const apxinf_whisper_qkv_split_scale_append_bindings_t* bindings);

/* hidden = clamp(a + b, +-64504) and normalized = LayerNorm(hidden), with the
 * reduction order and F16 round-trip of apxinf_whisper_add_launch followed by
 * the generic layer-norm kernel. */
typedef struct {
  const void* a;
  const void* b;
  const void* weight;
  const void* bias;
  void* hidden;
  void* normalized;
  apxinf_cuda_stream_t stream;
} apxinf_whisper_add_layer_norm_bindings_t;

apxinf_status_t apxinf_whisper_add_layer_norm_launch(
    apxinf_runtime_t runtime, int64_t rows, int64_t cols, float eps,
    const apxinf_whisper_add_layer_norm_bindings_t* bindings);

/* out = w^T x for an F16 [kdim, n] row-major weight, an F16 [kdim] vector and
 * an F16 [n] output, accumulated in F32. One row of a projection (M = 1)
 * without the panel-GEMM footprint. */
typedef struct {
  const void* w;
  const void* x;
  void* out;
  const void* bias; /* optional [n] F16 bias, NULL for none */
  apxinf_cuda_stream_t stream;
} apxinf_whisper_gemv_bindings_t;

apxinf_status_t apxinf_whisper_gemv_launch(
    apxinf_runtime_t runtime, int64_t kdim, int64_t n,
    const apxinf_whisper_gemv_bindings_t* bindings);

/* Single-query cross-attention over a cached encoder K/V (F16, heads=20,
 * head_dim=64). The KV axis is split across eight partial-softmax CTAs per
 * head and folded in a second launch in fixed split order: no atomics, so
 * the output is a pure function of the inputs.
 *
 * layout 0 reads K/V as [1, kv, 20, 64]; layout 1 reads them head-major as
 * [20, kv, 64] (see apxinf_whisper_cross_attn_reorder_launch).
 * acc_partial is F32 [8, 20, 64], ml_partial F32 [8, 20, 2], both device
 * scratch with fixed addresses owned by the caller. */
typedef struct {
  const void* q;      /* [1, 1, 20, 64] F16 */
  const void* k;      /* layout 0: [1, kv, 20, 64]; layout 1: [20, kv, 64] */
  const void* v;      /* same shape as k */
  void* out;          /* [1, 1, 20, 64] F16 */
  void* acc_partial;  /* [8, 20, 64] F32 */
  void* ml_partial;   /* [8, 20, 2] F32 */
  int32_t layout;
  apxinf_cuda_stream_t stream;
} apxinf_whisper_cross_attn_bindings_t;

apxinf_status_t apxinf_whisper_cross_attn_decode_launch(
    apxinf_runtime_t runtime, int64_t kv_tokens, int64_t heads, int64_t head_dim,
    const apxinf_whisper_cross_attn_bindings_t* bindings);

/* One-shot [1, kv, 20, 64] -> [20, kv, 64] F16 reorder for layout 1. */
typedef struct {
  const void* src;
  void* dst;
  apxinf_cuda_stream_t stream;
} apxinf_whisper_cross_attn_reorder_bindings_t;

apxinf_status_t apxinf_whisper_cross_attn_reorder_launch(
    apxinf_runtime_t runtime, int64_t kv_tokens, int64_t heads, int64_t head_dim,
    const apxinf_whisper_cross_attn_reorder_bindings_t* bindings);

/* Decode-loop conditioning: consume the argmax the body just produced, append
 * it to the run's token list, advance the device position row and every layer's
 * attention metadata, then set the enclosing WHILE handle.
 *
 * `ctrl` is a host-mapped block laid out as
 *   int32 start_position, limit, count, stop; int32 tokens[448];
 * `ordered` is a [layers] array of per-layer [valid_key_tokens, query_start]
 * word pairs. */
typedef struct {
  void* pos_ids;            /* [1] I32 position row index */
  const void* ordered;      /* device address of a [layers] array of per-layer word pointers */
  int64_t layers;
  const void* index;        /* [1] I32 greedy token */
  void* ctrl;               /* host-mapped control block */
  apxinf_cuda_stream_t stream;
} apxinf_whisper_decode_advance_bindings_t;

apxinf_status_t apxinf_whisper_decode_advance_launch(
    apxinf_runtime_t runtime, uint64_t handle, int32_t eos,
    const apxinf_whisper_decode_advance_bindings_t* bindings);

/* CUDA 13 conditional (WHILE) scaffolding. The parent graph owns one
 * conditional node; its body graph is returned empty for the caller to fill
 * through cudaStreamBeginCaptureToGraph. The handle starts at 1 so the first
 * replay enters the body. */
apxinf_status_t apxinf_whisper_while_graph_create(
    apxinf_runtime_t runtime, void** parent_out, void** body_out,
    uint64_t* handle_out);

/* Node audit of a captured graph: total node count and memcpy node count. */
apxinf_status_t apxinf_whisper_graph_audit(void* graph, int64_t* nodes_out,
                                           int64_t* memcpy_out);

/* Decode micro-fusions (all opt-in on the Rust side, default off).
 * out = clamp(table[ids[t]] + positions[pos_ids[t]], +-64504) in one launch.
 * Element-wise identical to apxinf_whisper_gather_launch twice followed by
 * apxinf_whisper_add_launch; out-of-range indices still contribute zeros. */
typedef struct {
  const void* table;     /* F16 [vocab, hidden] */
  const void* ids;       /* int32 [tokens] */
  const void* positions; /* F16 [position_rows, hidden] */
  const void* pos_ids;   /* int32 [tokens] */
  void* out;             /* F16 [tokens, hidden] */
  apxinf_cuda_stream_t stream;
} apxinf_whisper_embed_add_bindings_t;

apxinf_status_t apxinf_whisper_embed_add_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t hidden, int64_t vocab,
    int64_t position_rows,
    const apxinf_whisper_embed_add_bindings_t* bindings);

/* The same embedding add, plus normalized = LayerNorm(hidden) with the
 * scalar thread mapping, passes and reduction of the generic layer-norm
 * operator (ops::layer_norm). One token per launch. */
typedef struct {
  const void* table;
  const void* ids;
  const void* positions;
  const void* pos_ids;
  const void* weight;
  const void* bias;
  void* hidden;
  void* normalized;
  apxinf_cuda_stream_t stream;
} apxinf_whisper_embed_add_layer_norm_bindings_t;

apxinf_status_t apxinf_whisper_embed_add_layer_norm_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t hidden, int64_t vocab,
    int64_t position_rows, float eps,
    const apxinf_whisper_embed_add_layer_norm_bindings_t* bindings);

/* Greedy argmax over clamp(logits + bias) followed by the decode advance step
 * in one launch: identical argmax to apxinf_whisper_argmax_launch over the
 * clamp-added row, then the apxinf_whisper_decode_advance_launch body. */
typedef struct {
  const void* logits;   /* F16 [count] */
  const void* bias;     /* F16 [count] */
  void* index;          /* int32 [1] */
  void* pos_ids;        /* int32 [1] */
  const void* ordered;  /* device address of a [layers] array of per-layer word pointers */
  int64_t layers;
  void* ctrl;           /* host-mapped control block */
  apxinf_cuda_stream_t stream;
} apxinf_whisper_argmax_advance_bindings_t;

apxinf_status_t apxinf_whisper_argmax_advance_launch(
    apxinf_runtime_t runtime, uint64_t handle, int32_t eos, int64_t count,
    const apxinf_whisper_argmax_advance_bindings_t* bindings);

#ifdef __cplusplus
}
#endif
