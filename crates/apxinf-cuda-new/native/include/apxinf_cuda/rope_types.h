#pragma once

#include <stdint.h>

/* Shares the dtype enum and status codes with the gemm family. */
#include "gemm_types.h"

/* RoPE / packed-QKV split family.
 *
 *   SPLIT_QKV_ROPE  qkv [tokens, q_heads*head_dim + 2*kv_heads*head_dim]
 *                   -> q [tokens, q_heads, head_dim]
 *                      k, v [*, kv_heads, head_dim] written at
 *                      kv_output_offset rows
 *                   Q and K are rotated; V is copied.
 *
 *   SPLIT_QKV_BIAS  qkv [tokens, 3 * head_dim * q_heads]
 *                   -> q, k, v [tokens, q_heads, head_dim], no rotation.
 *                   The vision tower's MHA layout: kv_heads == q_heads.
 *
 * `kv_output_offset` is what lets one kernel serve both prefill (offset 0,
 * fresh K/V buffers) and decode (offset = prefix length, appending into a KV
 * cache).  It is per-call data and lives in the bindings, so one prepared
 * execution is not pinned to a single decode step.
 */
typedef enum {
  APXINF_ROPE_SEMANTIC_SPLIT_QKV_ROPE = 0,
  APXINF_ROPE_SEMANTIC_SPLIT_QKV_BIAS = 1,
  /* Single-token BF16 decode. Q is rotated into q, K is rotated directly
     into the token-major cache, and V is appended to its cache. The current
     position is read from bindings.position at enqueue/replay time. */
  APXINF_ROPE_SEMANTIC_DECODE_QKV_CACHE = 2,
  /* Packed BF16 QKV split with two-axis H/W rotary positions. */
  APXINF_ROPE_SEMANTIC_SPLIT_QKV_AXIAL = 3,
  /* In-place partial interleaved temporal/height/width rotary embedding. */
  APXINF_ROPE_SEMANTIC_PARTIAL_MROPE = 4,
  /* Packed BF16 vision QKV split with either H/W position ids or a
     precomputed float2 rotation table. */
  APXINF_ROPE_SEMANTIC_SPLIT_QKV_VISION = 5,
  /* Packed BF16 GQA split with striped temporal/height/width positions and
     token-major K/V cache writes. */
  APXINF_ROPE_SEMANTIC_SPLIT_QKV_MROPE_CACHE = 6,
  /* Rotary embedding over one input/output tensor. Rotation source and
     convention distinguish 1D, multimodal and vision-axis forms. */
  APXINF_ROPE_SEMANTIC_APPLY = 7,
  /* Packed BF16 QKV split with Q into token-major rows and K/V rotated or
     copied directly into head-major caches [kv_heads, cache_capacity,
     head_dim]. `kv_output_offset` is the cache sequence index of token 0;
     `cache_capacity` is max_seq_len. */
  APXINF_ROPE_SEMANTIC_SPLIT_QKV_ROPE_HEAD_MAJOR_CACHE = 8,
} apxinf_rope_semantic_t;

typedef enum {
  APXINF_ROPE_LAYOUT_PACKED_QKV = 0,
  APXINF_ROPE_LAYOUT_SEPARATE_QKV = 1,
  APXINF_ROPE_LAYOUT_IN_PLACE = 2,
  APXINF_ROPE_LAYOUT_SINGLE_TENSOR = 3,
} apxinf_rope_layout_t;

typedef enum {
  APXINF_ROPE_CACHE_WRITE_NONE = 0,
  APXINF_ROPE_CACHE_WRITE_TOKEN_MAJOR = 1,
  APXINF_ROPE_CACHE_WRITE_HEAD_MAJOR = 2,
} apxinf_rope_cache_write_t;

typedef enum {
  APXINF_ROPE_ROTATION_NONE = 0,
  APXINF_ROPE_ROTATION_POSITION_OFFSET = 1,
  APXINF_ROPE_ROTATION_DEVICE_SCALAR = 2,
  APXINF_ROPE_ROTATION_AXIAL_IDS = 3,
  APXINF_ROPE_ROTATION_MULTIMODAL_IDS = 4,
  APXINF_ROPE_ROTATION_PRECOMPUTED_TABLE = 5,
  /* Same layout as MULTIMODAL_IDS, but positions are f32 (fps-modulated). */
  APXINF_ROPE_ROTATION_MULTIMODAL_F32_IDS = 6,
} apxinf_rope_rotation_source_t;

typedef enum {
  APXINF_ROPE_CONVENTION_NONE = 0,
  APXINF_ROPE_CONVENTION_HALF_SPLIT = 1,
  APXINF_ROPE_CONVENTION_HALF_SPLIT_AXIAL = 2,
  APXINF_ROPE_CONVENTION_HALF_SPLIT_INTERLEAVED_AXES = 3,
  /* Axial half-split rotation after the biased inputs are rounded to BF16. */
  APXINF_ROPE_CONVENTION_HALF_SPLIT_AXIAL_ROUNDED_INPUT = 4,
  APXINF_ROPE_CONVENTION_HALF_SPLIT_AXIAL_STAGED_FP32 = 5,
  APXINF_ROPE_CONVENTION_HALF_SPLIT_AXIAL_FREQUENCIES = 6,
} apxinf_rope_convention_t;

#define APXINF_ROPE_SPEC_VERSION 6u

typedef struct {
  uint32_t version;
  uint32_t semantic;
  uint32_t dtype;
  /* A null bias is a different kernel path, so it belongs to the identity. */
  uint32_t has_bias;
  uint32_t layout;
  uint32_t cache_write;
  uint32_t rotation_source;
  uint32_t rotary_convention;
  uint32_t q_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  /* Multimodal geometry, expressed in scalar dimensions/pairs. */
  uint32_t rotary_dim;
  uint32_t section_t;
  uint32_t section_h;
  uint32_t section_w;
  /* Largest guaranteed power-of-two byte alignment, capped at 256. */
  uint32_t qkv_alignment;
  uint32_t bias_alignment;
  uint32_t q_alignment;
  uint32_t kv_alignment;
  uint32_t rotation_alignment;
  int64_t tokens;
  int64_t cache_capacity;
} apxinf_rope_spec_t;

typedef struct {
  const void* qkv;
  const void* bias;
  /* Q output, or the in-place activation for PARTIAL_MROPE. */
  void* q;
  void* k;
  void* v;
  /* DECODE_QKV_CACHE-only K/V source rows. */
  const void* key_input;
  const void* value_input;
  /* Stable device position ids read at enqueue/replay time. u32 for the ID
     rotation sources; MULTIMODAL_F32_IDS reinterprets it as f32. */
  const uint32_t* position;
  /* PRECOMPUTED_TABLE: vision split uses its float2 axial table; standalone
     APPLY uses FP32 [tokens, 2, head_dim/2] cosine then sine, broadcast across
     heads, with separately rounded FP32 products/sum before BF16 conversion. */
  const void* rotation_table;
  apxinf_cuda_stream_t stream;
  /* RoPE base; unused by SPLIT_QKV_BIAS. */
  float theta;
  /* Absolute position of token 0; unused by SPLIT_QKV_BIAS. */
  int32_t position_offset;
  /* Row offset into the K/V destination; 0 for fresh buffers. */
  int32_t kv_output_offset;
} apxinf_rope_bindings_t;

// BF16 per-head RMSNorm rounded before FP32-table half-split RoPE.
// Dedicated fixed-operation ABI; existing RoPE v6 declarations are unchanged.
#define APXINF_RMS_PRECOMPUTED_ROPE_VERSION 1u
typedef struct {
  uint32_t version, heads, dim, reserved;
  int64_t tokens;
} apxinf_rms_precomputed_rope_spec_t;
typedef struct {
  const void* input;
  const void* weight;
  const void* table;
  void* output;
  apxinf_cuda_stream_t stream;
  float epsilon;
} apxinf_rms_precomputed_rope_bindings_t;
