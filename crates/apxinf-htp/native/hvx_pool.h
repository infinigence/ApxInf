#ifndef APX_HVX_POOL_H
#define APX_HVX_POOL_H
#include <stdint.h>

// The single graph's RPC thread owns the pool for one request. It must already
// hold its own 128-byte HVX context. Admission may use fewer DSP threads than
// requested if extra contexts or threads are unavailable.
int apx_hvx_pool_begin(unsigned requested, int allow_hmx, int allow_gqa,
                       unsigned *active);
int apx_hvx_pool_end(void);
void apx_hvx_pool_shutdown(void);
// Drop the cached single-token activation pack whenever a non-LinearRows op
// may overwrite an activation buffer.
__attribute__((visibility("hidden")))
void apx_hvx_pool_pack_reset(void);
/* Arm the one-shot VTCM activation handoff produced by the immediately
 * preceding paired Gate/Up SwiGLU call (kept across the pack reset). */
__attribute__((visibility("hidden")))
void apx_hvx_pool_handoff_arm(void);
__attribute__((visibility("hidden")))
void apx_hvx_pool_set_w8a8(int allow_w8a8);
__attribute__((visibility("hidden")))
int apx_hmx_gqa_is_enabled(void);
void apx_hvx_linear_rows(float *out, const float *x, const uint8_t *weights,
                         unsigned cols, unsigned rows, unsigned type,
                         unsigned layout);
// Hidden to keep the dynamic symbol table and the existing kernel layout
// unchanged for single-token decode.
// Single-token tile projections that share one input activation and column
// count (q/k/v, gate/up) are dispatched as one balanced tile pass.
enum { APX_TILE_MULTI_MAX = 4 };
struct apx_tile_spec {
    float *out;
    const uint8_t *weights;
    unsigned cols, rows, type, layout;
};
__attribute__((visibility("hidden")))
void apx_hvx_linear_rows_tile_multi(const float *x,
                                    const struct apx_tile_spec *specs,
                                    unsigned count);
__attribute__((visibility("hidden")))
void apx_hvx_linear_rows_tile_multi_rms(const float *x, const float *w_rms,
                                        float rms_r,
                                        const struct apx_tile_spec *specs,
                                        unsigned count);
__attribute__((visibility("hidden")))
void apx_hvx_linear_rows_tile_pack_run(float *out, const float *x,
                                       const float *w_rms, float rms_r,
                                       const uint8_t *weights, unsigned cols,
                                       unsigned rows, unsigned type,
                                       unsigned layout);
__attribute__((visibility("hidden")))
int apx_hvx_linear_rows_tile_argmax(const float *x, const float *w_rms,
                                    float rms_r, const uint8_t *weights,
                                    unsigned cols, unsigned rows, unsigned type,
                                    unsigned layout, uint32_t *out_idx);
__attribute__((visibility("hidden")))
void apx_hvx_gate_up_swiglu_down_pack(const float *x, const float *w_rms,
                                      float rms_r, const float *down_key,
                                      const uint8_t *w_gate, const uint8_t *w_up,
                                      unsigned cols, unsigned rows,
                                      int down_need_q6);
__attribute__((visibility("hidden")))
void apx_hvx_linear_rows_batch(float *out, const float *x, const uint8_t *weights,
                               unsigned cols, unsigned rows, unsigned type,
                               unsigned tokens, unsigned x_stride, unsigned out_stride,
                               unsigned layout);
/* On success matmul(Up) is consumed by SwiGLU in the FP16 HMX writeback,
 * updating gate in place. On failure gate is unchanged. */
__attribute__((visibility("hidden")))
int apx_hmx_up_swiglu(float *gate, const float *x, const uint8_t *weights,
                       unsigned tokens, unsigned x_stride, unsigned out_stride);
/* Both weights are layout4 Q4_K, 2048 input x 6144 output. A nonzero
 * return leaves out untouched so the original tape can still run. */
__attribute__((visibility("hidden")))
int apx_hmx_gate_up_swiglu(float *out, const float *x, const uint8_t *gate,
                            const uint8_t *up, unsigned tokens,
                            unsigned x_stride, unsigned out_stride, int handoff);
__attribute__((visibility("hidden")))
int apx_hmx_w8a8_rms_pack(const float *norm_key, const float *x,
                          const float *w_rms, unsigned cols, float eps,
                          unsigned tokens, unsigned x_stride,
                          unsigned norm_stride);
__attribute__((visibility("hidden")))
int apx_hmx_w8a8_linear_add(float *dst_add, const float *x,
                            const uint8_t *weights, unsigned cols,
                            unsigned rows, unsigned type, unsigned tokens,
                            unsigned x_stride, unsigned out_stride,
                            unsigned layout);
__attribute__((visibility("hidden")))
int apx_hmx_w8a8_linear_add_rms_pack(float *dst_add, const float *x,
                                     const uint8_t *weights, unsigned cols,
                                     unsigned rows, unsigned type,
                                     unsigned tokens, unsigned x_stride,
                                     unsigned out_stride, unsigned layout,
                                     const float *norm_key, const float *w_rms,
                                     float eps, unsigned norm_stride,
                                     int for_gu);
__attribute__((visibility("hidden")))
int apx_hmx_w8a8_gate_up_swiglu(float *out, const float *x, const uint8_t *gate,
                                const uint8_t *up, unsigned tokens,
                                unsigned x_stride, unsigned out_stride,
                                int handoff, int write_fp32, unsigned layout);
__attribute__((visibility("hidden")))
void apx_hvx_swiglu_batch(float *gate, const float *up, unsigned n,
                          unsigned tokens, unsigned stride);
__attribute__((visibility("hidden")))
void apx_hvx_rms_batch(float *out, const float *x, const float *w, unsigned n,
                       float eps, unsigned tokens, unsigned x_stride,
                       unsigned out_stride);
__attribute__((visibility("hidden")))
void apx_hvx_add_batch(float *dst, const float *src, unsigned n,
                       unsigned tokens, unsigned stride);
__attribute__((visibility("hidden")))
void apx_hvx_gather_batch(float *out, const uint8_t *weights, unsigned cols,
                          unsigned type, const uint32_t *ids, unsigned tokens,
                          unsigned out_stride);
__attribute__((visibility("hidden")))
void apx_hvx_rope_batch(float *q, float *k, const float *v, const float *cos,
                        const float *sin, unsigned tokens, unsigned pos0,
                        unsigned qh, unsigned kh, unsigned d, unsigned head_half,
                        uint16_t *kc, uint16_t *vc, unsigned kv,
                        unsigned q_stride, unsigned k_stride, unsigned v_stride,
                        int write_k);
__attribute__((visibility("hidden")))
void apx_hvx_gqa_decode(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                        unsigned hq, unsigned hk, unsigned d, unsigned visible);
__attribute__((visibility("hidden")))
void apx_hvx_gqa_batch(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                       unsigned hq, unsigned hk, unsigned d, unsigned pos0,
                       unsigned tokens, unsigned x_stride, unsigned out_stride);

__attribute__((visibility("hidden"))) int apx_hvx_gqa_o_128(
    float *, const float *, const uint16_t *, const uint16_t *, float *,
    const uint8_t *, unsigned);
__attribute__((visibility("hidden")))
int apx_hmx_w8a8_linear_qkv(float *out, const float *x, const uint8_t *weights,
                            unsigned cols, unsigned rows, unsigned type,
                            unsigned tokens, unsigned x_stride, unsigned out_stride,
                            unsigned layout, int mode, uint16_t *kv_dst,
                            const float *cs, const float *sn, unsigned kv_stride);
__attribute__((visibility("hidden")))
int apx_hmx_gqa_wide_w8pack_ex(float *out, const float *q, const uint16_t *k,
                               const uint16_t *v, unsigned hq, unsigned hk,
                               unsigned d, unsigned pos0, unsigned tokens,
                               unsigned x_stride, unsigned out_stride,
                               int q_prepacked);
__attribute__((visibility("hidden"))) int apx_hmx_gqa_wide_w8pack(
    float *out, const float *q, const uint16_t *k, const uint16_t *v,
    unsigned hq, unsigned hk, unsigned d, unsigned pos0, unsigned tokens,
    unsigned x_stride, unsigned out_stride);
__attribute__((visibility("hidden"))) int apx_hvx_argmax_f32(
    const float *x, unsigned n, uint32_t *out_idx);
#endif
