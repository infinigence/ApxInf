#pragma once

#include <stdint.h>

#include "status.h"
#include "tuning_types.h"
#include "types.h"

typedef enum {
  APXINF_DTYPE_F32 = 0,
  APXINF_DTYPE_F16 = 1,
  APXINF_DTYPE_BF16 = 2,
  APXINF_DTYPE_E4M3 = 3,
  APXINF_DTYPE_I8 = 4,
  APXINF_DTYPE_I32 = 5,
  /* One byte holding two FP4 E2M1 values, low nibble first. Shapes describing
     an operand of this dtype are physical, so the mathematical K of a GEMM is
     twice the trailing extent of the stored tensor. */
  APXINF_DTYPE_E2M1_PAIR = 6,
} apxinf_dtype_t;

typedef enum {
  APXINF_GEMM_LAYOUT_KN = 0,
  APXINF_GEMM_LAYOUT_NK = 1,
  APXINF_GEMM_LAYOUT_GATE_UP_INTERLEAVED_256 = 2,
  APXINF_GEMM_LAYOUT_GATE_UP_ADJACENT = 3,
  /* Canonical B whose inline packing is disabled; the caller owns the
     physical layout and no candidate declares this layout. */
  APXINF_GEMM_LAYOUT_CANONICAL = 4,
  /* Returned to the model only after a failed in-place writeback; not a valid
     Spec layout. */
  APXINF_GEMM_LAYOUT_INVALID = 5,
  /* Prepared weight-only E2M1 and E4M3 blocks: [N/128,K/64,128,32/4].
     Logical tensor extents remain [N,K/2] and [N,K/16]. */
  APXINF_GEMM_LAYOUT_NVFP4_N128_K64 = 6,
} apxinf_gemm_layout_t;

typedef enum {
  APXINF_GEMM_NUMERICS_DEFAULT = 0,
  APXINF_GEMM_NUMERICS_LEGACY_CUBLAS = 1,
  APXINF_GEMM_NUMERICS_PAIRWISE_BF16_ODD = 2,
} apxinf_gemm_numerics_t;

typedef enum {
  APXINF_GEMM_QUANT_NONE = 0,
  APXINF_GEMM_QUANT_FP8_UNIT_SCALE = 1,
  APXINF_GEMM_QUANT_FP8_ROW_CHANNEL = 2,
  APXINF_GEMM_QUANT_W8A8_ROW_CHANNEL = 3,
  /* NVFP4: both operands are packed E2M1 with one unsigned-E4M3 scale per
     `sf_vec_size` elements along K. Any per-tensor scale the checkpoint
     carries is folded into `alpha`, so the block scales are the only extra
     bindings this contract needs. */
  APXINF_GEMM_QUANT_NVFP4_BLOCK = 4,
  /* BF16 A and output-major packed E2M1 B; only B is quantized.
     b_block_scales is row-major [N,K/sf_vec_size], b_scales is F32 [1]. */
  APXINF_GEMM_QUANT_BLOCK_SCALED_WEIGHT = 5,
} apxinf_gemm_quantization_t;

typedef enum {
  APXINF_GEMM_SEMANTIC_GEMM = 0,
  APXINF_GEMM_SEMANTIC_GEMM_BIAS_GELU = 1,
  APXINF_GEMM_SEMANTIC_GEMM_GEGLU = 2,
  APXINF_GEMM_SEMANTIC_GEMM_BIAS = 3,
  APXINF_GEMM_SEMANTIC_GEMM_BIAS_RESIDUAL = 4,
  /* BF16 GEMM followed by rounded SwiGLU. The B layout describes how gate and
     up columns are encoded. Output is [M,N]. */
  APXINF_GEMM_SEMANTIC_GEMM_SWIGLU = 5,
  APXINF_GEMM_SEMANTIC_GEMM_GELU_EXACT = 6,
  APXINF_GEMM_SEMANTIC_GEMM_RELU2 = 7,
} apxinf_gemm_semantic_t;

typedef struct {
  uint32_t version;
  uint32_t semantic;
  uint32_t a_dtype;
  uint32_t b_dtype;
  uint32_t accumulation_dtype;
  uint32_t output_dtype;
  uint32_t quantization;
  /* Physical B storage. KN is canonical; NK is accepted by contracts such as
     W8A8 and packed NVFP4 whose checkpoints are already output-major;
     GATE_UP_INTERLEAVED_256 and GATE_UP_ADJACENT are the paired-column
     encodings; CANONICAL disables inline packing for a caller-owned weight. */
  uint32_t b_layout;
  /* Provider-neutral numerical constraint. LEGACY_CUBLAS preserves the
     established BF16 reduction path while dispatch remains inside GEMM. */
  uint32_t numerics;
  /* Changes whether candidate preparation may hoist weight preprocessing.
     In-place weight preparation requires immutable B after preparation. */
  uint32_t b_is_immutable;
  /* Largest guaranteed power-of-two byte alignment, capped at 256. */
  uint32_t a_alignment;
  uint32_t b_alignment;
  uint32_t bias_alignment;
  uint32_t residual_alignment;
  uint32_t a_scales_alignment;
  uint32_t b_scales_alignment;
  uint32_t output_alignment;
  /* Block-scale alignments. Weight-only quantization has no A block scales. */
  uint32_t a_block_scales_alignment;
  uint32_t b_block_scales_alignment;
  /* Elements per block scale along K. Zero when the quantization contract has
     no block scales. This is part of the operand encoding, so it selects a
     candidate and belongs in the Spec rather than the bindings. */
  uint32_t sf_vec_size;
  int64_t m;
  int64_t n;
  int64_t k;
  /* Structural scale predicates, not scale values.  Some candidates only
     implement the unit case, so "is this scale exactly one" belongs to the
     operation identity while the scale itself is a per-call binding.  Keeping
     the value out of the Spec is what lets one tuned Recipe serve every layer
     that differs only by its calibration scale. */
  uint32_t alpha_is_unit;
  uint32_t output_scale_is_unit;
} apxinf_gemm_spec_t;

typedef apxinf_tuning_policy_t apxinf_gemm_policy_t;

typedef struct {
  const void* a;
  const void* b;
  /* Canonical callers may version their B allocation for execution caching. */
  uint64_t b_version;
  uint32_t b_is_immutable;
  const void* bias;
  const void* residual;
  const float* a_scales;
  /* Row/channel vector, or device global F32 [1] for weight-only B. */
  const float* b_scales;
  /* Unsigned-E4M3 block scales laid out in the candidate's expected atom
     order. Weight-only B uses canonical row-major block scales and no A scales. */
  const void* a_block_scales;
  const void* b_block_scales;
  void* output;
  apxinf_cuda_stream_t stream;
  /* Numeric scales are per-call data: they change the result but never which
     candidate is fastest, so they are bound at execution time. */
  float alpha;
  float output_scale;
} apxinf_gemm_bindings_t;
