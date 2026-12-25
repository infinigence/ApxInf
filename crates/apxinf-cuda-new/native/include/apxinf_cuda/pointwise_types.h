#pragma once

#include <stdint.h>

/* Shares the dtype enum and status codes with the gemm family. */
#include "gemm_types.h"

/* Element-wise family: one output element per input element (or per pair of
 * input elements for GeGLU), no cross-row reduction.
 *
 * Which bindings each semantic reads:
 *
 *   GEGLU             input [rows, 2 * cols]            -> output [rows, cols]
 *   BIAS_ACTIVATION   input [rows, cols], bias [cols]   -> output [rows, cols]
 *   EULER_UPDATE      input [rows, cols] (state),
 *                     secondary [rows, cols] (velocity) -> output [rows, cols]
 *   SWIGLU            input [rows, 2 * cols]            -> output [rows, cols]
 *   ADD_INTO          input [rows, cols]                 -> output [rows, cols]
 *   SWIGLU_ROWWISE_E4M3
 *                     input [rows, input_cols], optional bias [input_cols]
 *                     -> output [rows, cols], scales [rows]
 *   AFFINE            input [rows, cols], bias [2 * cols]
 *                     (scale then shift)                -> output [rows, cols]
 *   GLU_SEPARATE      input [rows, cols] (value),
 *                     secondary [rows, cols] (gate)     -> output [rows, cols]
 *   TANH_SIGMOID_GATE input [rows, 2 * cols] (a then b),
 *                     optional secondary [rows, 2 * cols]
 *                                                       -> output [rows, cols]
 *
 * `cols` is always the *output* width, so GeGLU's input is twice as wide.
 */
typedef enum {
  APXINF_POINTWISE_SEMANTIC_GEGLU = 0,
  APXINF_POINTWISE_SEMANTIC_BIAS_ACTIVATION = 1,
  APXINF_POINTWISE_SEMANTIC_EULER_UPDATE = 2,
  APXINF_POINTWISE_SEMANTIC_SWIGLU = 3,
  APXINF_POINTWISE_SEMANTIC_ADD_INTO = 4,
  APXINF_POINTWISE_SEMANTIC_SWIGLU_ROWWISE_E4M3 = 5,
  APXINF_POINTWISE_SEMANTIC_MULTIPLY = 6,
  APXINF_POINTWISE_SEMANTIC_AFFINE = 7,
  APXINF_POINTWISE_SEMANTIC_GLU_SEPARATE = 8,
  APXINF_POINTWISE_SEMANTIC_TANH_SIGMOID_GATE = 9,
} apxinf_pointwise_semantic_t;

/* Stable pointwise activation ABI encoding. */
typedef enum {
  APXINF_POINTWISE_ACTIVATION_NONE = 0,
  APXINF_POINTWISE_ACTIVATION_GELU = 1,
  APXINF_POINTWISE_ACTIVATION_SILU = 2,
  APXINF_POINTWISE_ACTIVATION_GELU_EXACT = 3,
  APXINF_POINTWISE_ACTIVATION_RELU = 4,
  APXINF_POINTWISE_ACTIVATION_MISH = 5,
  APXINF_POINTWISE_ACTIVATION_TANH = 6,
  APXINF_POINTWISE_ACTIVATION_LEAKY_RELU = 7,
  APXINF_POINTWISE_ACTIVATION_SIGMOID = 8,
  APXINF_POINTWISE_ACTIVATION_LEAKY_RELU_ONE_PERCENT = 9,
  /* relu(x)^2, one FP32 square of the clamped value, rounded once. */
  APXINF_POINTWISE_ACTIVATION_RELU_SQUARED = 10,
  APXINF_POINTWISE_ACTIVATION_GELU_TANH_EXP2 = 11,
} apxinf_pointwise_activation_t;

/* Rounding applied to input + bias inside BIAS_ACTIVATION before the
 * activation evaluates. SingleRound keeps the FP32 sum; RoundBiasSum
 * materializes the sum in the tensor dtype first, matching a deferred
 * producer bias that is read back through storage before an activation
 * consumes it. */
typedef enum {
  APXINF_POINTWISE_BIAS_ROUNDING_SINGLE_ROUND = 0,
  APXINF_POINTWISE_BIAS_ROUNDING_ROUND_BIAS_SUM = 1,
} apxinf_pointwise_bias_rounding_t;

#define APXINF_POINTWISE_SPEC_VERSION 3u

typedef struct {
  uint32_t version;
  uint32_t semantic;
  uint32_t dtype;
  uint32_t output_dtype;
  /* Only meaningful for BIAS_ACTIVATION. */
  uint32_t activation;
  /* A null bias is a different kernel path, so it belongs to the identity. */
  uint32_t has_bias;
  /* Only meaningful for BIAS_ACTIVATION; see the rounding enum above. */
  uint32_t bias_rounding;
  /* Largest guaranteed power-of-two byte alignment, capped at 256. */
  uint32_t input_alignment;
  uint32_t secondary_alignment;
  uint32_t bias_alignment;
  uint32_t output_alignment;
  int64_t rows;
  /* Output width.  GEGLU reads a [rows, 2 * cols] input. */
  int64_t cols;
  /* Physical input width and logical unpadded output width. */
  int64_t input_cols;
  int64_t logical_cols;
  /* Structural scale predicate, not the scale value. */
  uint32_t output_scale_is_unit;
} apxinf_pointwise_spec_t;

typedef struct {
  const void* input;
  /* EULER_UPDATE reads the velocity here; unused elsewhere. */
  const void* secondary;
  const void* bias;
  void* output;
  /* SWIGLU_ROWWISE_E4M3 writes one F32 scale per row. */
  void* scales;
  apxinf_cuda_stream_t stream;
  /* EULER_UPDATE step size; unused elsewhere. */
  float dt;
  /* LEAKY_RELU / LEAKY_RELU_ONE_PERCENT negative slope; unused elsewhere. */
  float negative_slope;
  float output_scale;
} apxinf_pointwise_bindings_t;
