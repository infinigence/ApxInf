#pragma once

#include <stdint.h>

#include "gemm_types.h"

/* Quantization and representation-conversion family.
 *
 * FIXED_E4M3       input [rows, input_cols] -> E4M3 [rows, output_cols]
 *                  (input_cols == output_cols), using bindings.scale.
 * ROWWISE_E4M3     BF16 input [rows, input_cols] -> E4M3
 *                  [rows, output_cols] plus F32 scales [rows].  Columns in
 *                  [input_cols, output_cols) are exactly zero.
 * CAST_F16_BF16    F16 input -> BF16 output, same shape.
 * CAST_BF16_F16    BF16 input -> F16 output, same shape.
 * CAST_BF16_F32    BF16 input -> F32 output, same shape.
 * CAST_F32_F16     F32 input -> F16 output, same shape.
 * CAST_F32_BF16    F32 input -> BF16 output, same shape.
 * DEQUANT_E4M3_BF16 E4M3 input -> BF16 output, same shape, using
 *                  bindings.scale as the dequantization multiplier.
 * SLICE_BF16       leading columns of a contiguous BF16 matrix.
 * ROWWISE_I8       BF16 input -> I8 output plus F32 scales [rows].
 * SILU_MUL_ROWWISE_I8
 *                  two BF16 inputs -> I8 output plus F32 scales [rows],
 *                  preserving the rounded SiLU-multiply contract.
 * ROTATE_ROWWISE_I8
 *                  BF16 input [rows, cols] -> I8 output plus F32 scales [rows].
 *                  Every 256-column group is first multiplied by the
 *                  normalized regular Hadamard matrix H (H == H^T, H*H == I)
 *                  in FP32, then each row is quantized as ROWWISE_I8.
 *                  cols must be a multiple of 256.
 */
typedef enum {
  APXINF_QUANTIZATION_SEMANTIC_FIXED_E4M3 = 0,
  APXINF_QUANTIZATION_SEMANTIC_ROWWISE_E4M3 = 1,
  APXINF_QUANTIZATION_SEMANTIC_CAST_F16_BF16 = 2,
  APXINF_QUANTIZATION_SEMANTIC_SLICE_BF16 = 3,
  APXINF_QUANTIZATION_SEMANTIC_ROWWISE_I8 = 4,
  APXINF_QUANTIZATION_SEMANTIC_CAST_BF16_F32 = 5,
  APXINF_QUANTIZATION_SEMANTIC_CAST_F32_BF16 = 6,
  APXINF_QUANTIZATION_SEMANTIC_SILU_MUL_ROWWISE_I8 = 7,
  APXINF_QUANTIZATION_SEMANTIC_ROTATE_ROWWISE_I8 = 8,
  APXINF_QUANTIZATION_SEMANTIC_DEQUANT_E4M3_BF16 = 9,
  APXINF_QUANTIZATION_SEMANTIC_CAST_BF16_F16 = 10,
  APXINF_QUANTIZATION_SEMANTIC_CAST_F32_F16 = 11,
} apxinf_quantization_semantic_t;

#define APXINF_QUANTIZATION_SPEC_VERSION 3u

typedef struct {
  uint32_t version;
  uint32_t semantic;
  uint32_t input_dtype;
  uint32_t output_dtype;
  uint32_t scale_dtype;
  uint32_t input_alignment;
  uint32_t secondary_alignment;
  uint32_t output_alignment;
  uint32_t scales_alignment;
  int64_t rows;
  int64_t input_cols;
  int64_t output_cols;
} apxinf_quantization_spec_t;

typedef struct {
  const void* input;
  /* Required only by SILU_MUL_ROWWISE_I8. */
  const void* secondary;
  void* output;
  /* Required only by the two ROWWISE semantics. */
  float* scales;
  apxinf_cuda_stream_t stream;
  /* Required by FIXED_E4M3 and DEQUANT_E4M3_BF16. Numeric values are call
     bindings rather than recipe identity because they do not affect candidate
     legality. */
  float scale;
} apxinf_quantization_bindings_t;
