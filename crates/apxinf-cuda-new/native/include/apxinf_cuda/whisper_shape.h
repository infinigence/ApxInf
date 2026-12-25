#pragma once

#include <stdint.h>

/* Single source of truth for whisper-large-v3-turbo kernel geometry.
 *
 * Every dimension the whisper kernels bake into shared-memory arrays, block
 * shapes, control-block layouts or index arithmetic lives here as one macro.
 * The Rust side mirrors these in `crates/apxinf-model/src/cuda_whisper/shape.rs`
 * and asserts agreement at model load through `apxinf_whisper_geometry()`, so a
 * checkpoint whose geometry differs from the compiled profile is rejected
 * instead of silently truncating.
 *
 * Adding a profile means adding a shape header and selecting it at build time;
 * it never means editing a literal inside a kernel.
 */

/* Encoder */
#define APXINF_WHISPER_D_MODEL 1280
#define APXINF_WHISPER_ENCODER_LAYERS 32
#define APXINF_WHISPER_DECODER_LAYERS 4
#define APXINF_WHISPER_HEADS 20
#define APXINF_WHISPER_HEAD_DIM 64
/* Encoder sequence length after the stride-2 conv2 (max_source_positions). */
#define APXINF_WHISPER_ENC_FRAMES 1500
/* Decoder max_target_positions and the greedy-loop token cap. */
#define APXINF_WHISPER_MAX_TARGET_POSITIONS 448
/* Partial-softmax CTAs per head in the split-KV decode cross-attention. */
#define APXINF_WHISPER_CROSS_SPLITS 8

/* Frontend */
#define APXINF_WHISPER_SAMPLES 480000
#define APXINF_WHISPER_N_FFT 400
#define APXINF_WHISPER_HOP 160
#define APXINF_WHISPER_MELS 128
#define APXINF_WHISPER_FRAMES 3000

/* Vocabulary and control tokens */
#define APXINF_WHISPER_VOCAB 51866
#define APXINF_WHISPER_SOT 50258
#define APXINF_WHISPER_LANG_ZH 50260
#define APXINF_WHISPER_TASK_TRANSCRIBE 50360
#define APXINF_WHISPER_NOTIMESTAMPS 50364
#define APXINF_WHISPER_EOS 50257

/* Control-block layout shared by decode_advance.cu and whisper_stages.cuh:
 * four int32 words followed by the run's token list. One definition, so the
 * host mapping, the argmax_advance kernel and the decode_advance kernel cannot
 * drift apart. */
#define APXINF_WHISPER_CTRL_WORDS 4

#ifdef __cplusplus
struct alignas(16) apxinf_whisper_decode_ctrl_t {
#else
typedef struct {
#endif
  int32_t start_position;
  int32_t limit;
  int32_t count;
  int32_t stop;
  int32_t tokens[APXINF_WHISPER_MAX_TARGET_POSITIONS];
#ifdef __cplusplus
};
#else
} apxinf_whisper_decode_ctrl_t;
#endif

#ifdef __cplusplus
static_assert(sizeof(apxinf_whisper_decode_ctrl_t) ==
                  (APXINF_WHISPER_CTRL_WORDS + APXINF_WHISPER_MAX_TARGET_POSITIONS) * 4,
              "whisper control block layout drifted");
static_assert(alignof(apxinf_whisper_decode_ctrl_t) == 16,
              "whisper control block must stay 16-byte aligned for the host mapping");
static_assert(APXINF_WHISPER_HEADS * APXINF_WHISPER_HEAD_DIM == APXINF_WHISPER_D_MODEL,
              "heads * head_dim must equal d_model");
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Compiled geometry, so the Rust loader can reject a checkpoint whose
 * config.json disagrees with the kernels it linked against. */
typedef struct {
  int64_t d_model;
  int64_t encoder_layers;
  int64_t decoder_layers;
  int64_t heads;
  int64_t head_dim;
  int64_t enc_frames;
  int64_t max_target_positions;
  int64_t cross_splits;
  int64_t samples;
  int64_t n_fft;
  int64_t hop;
  int64_t mels;
  int64_t frames;
  int64_t vocab;
  uint32_t frontend_version;
} apxinf_whisper_geometry_t;

/* Returns the geometry this library was compiled for. Never fails. */
apxinf_whisper_geometry_t apxinf_whisper_geometry(void);

#ifdef __cplusplus
}
#endif
