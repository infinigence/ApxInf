#ifndef APX_HTP_OPS_H
#define APX_HTP_OPS_H
#include <stddef.h>
#include <stdint.h>

enum { APX_F32=0, APX_Q4_K=12, APX_Q6_K=14 };
size_t apx_row_bytes(unsigned type, unsigned columns);
size_t apx_row_bytes_hdr(unsigned type, unsigned columns);
// Round-3 compact 32-row tile layout (layout 4): lossless packed codes and
// interleaved fp16 scale/min headers, 32 output rows per tile.
enum { APX_TILE_ROWS = 32 };
#define APX_TILE_Q4_GROUP_BYTES 640u
#define APX_TILE_Q6_GROUP_BYTES 896u
// v0.4 HTP-native zero-bloat compact 32-row tile layout (layout 5) +
// optional offline W8A8 metadata trailer (never read during decode).
#define APX_COMPACT_Q4_SB_BYTES 4608u      /* 32x256 Q4_K = 36 x 128B (0% bloat) */
#define APX_COMPACT_Q6_PAIR_BYTES 13440u   /* 32x512 Q6_K = 105 x 128B (0% bloat) */
#define APX_COMPACT_Q6_SB_BYTES 6656u      /* 52 x 128B per 32x256 Q6_K half */
#define APX_W8A8_META_PAIR_BYTES 1536u     /* 12 x 128B per (pair, g) */
#define APX_TILE_VTCM_GROUP_VECS 12u
#define APX_TILE_VTCM_ACT_BYTES (6144u / 32u * APX_TILE_VTCM_GROUP_VECS * 128u)
// One slot per worker holds two double-buffer halves; each half is large
// enough for a pair of worst-case Q6_K tiles (cols=6144: 2*192*896 bytes).
#define APX_TILE_VTCM_BUF_BYTES (2u * (6144u / 32u) * APX_TILE_Q6_GROUP_BYTES)
#define APX_TILE_VTCM_SLOT_BYTES (2u * APX_TILE_VTCM_BUF_BYTES)
#define APX_TILE_MAX_LANES 6u
size_t apx_tile_bytes(unsigned type, unsigned cols);
size_t apx_tile_span_bytes(unsigned type, unsigned cols, unsigned rows);
size_t apx_tile_act_bytes(unsigned cols);
size_t apx_compact_tile_bytes(unsigned type, unsigned cols);
size_t apx_compact_span_bytes(unsigned type, unsigned cols, unsigned rows);
int apx_w8a8_has_meta(unsigned cols, unsigned rows);
size_t apx_w8a8_meta_bytes(unsigned type, unsigned cols, unsigned rows);
size_t apx_compact_total_bytes(unsigned type, unsigned cols, unsigned rows);
#if !defined(APX_HVX)
void apx_tile_convert_rows(const uint8_t *src, uint8_t *dst, unsigned type, unsigned cols);
void apx_linear_tile_host(float *out, const float *x, const uint8_t *w, unsigned cols,
                          unsigned type, unsigned first_row, unsigned end_row);
void apx_compact_convert_rows(const uint8_t *src, uint8_t *dst, unsigned type, unsigned cols);
void apx_linear_compact_host(float *out, const float *x, const uint8_t *w, unsigned cols,
                             unsigned type, unsigned first_row, unsigned end_row);
#endif
/* Fused single-token Add+SSQ / RMS-SSQ returning rsqrt(mean(x^2)+eps). */
float apx_add_ssq(float *dst, const float *src, const float *w_rms, unsigned n, float eps);
float apx_rms_ssq(const float *x, const float *w_rms, unsigned n, float eps);
#if defined(APX_HVX)
// VTCM broadcast activation pack and VTCM+UDMA double-buffered tile kernel
// (single token and multi-token batch). They are called by the HVX pool.
__attribute__((visibility("hidden")))
void apx_tile_pack_vtcm(const float *x, unsigned cols, void *vtcm_dst);
// Packs groups [unit0, unit1) of the flat (token, group) range into the
// expanded VTCM layout; used for lane-parallel activation packing.
__attribute__((visibility("hidden")))
void apx_tile_pack_vtcm_flat(const float *x, unsigned cols, void *vtcm_base,
                             size_t act_stride, unsigned tokens,
                             unsigned x_stride, unsigned unit0, unsigned unit1,
                             unsigned layout);
__attribute__((visibility("hidden")))
void apx_tile_pack_vtcm_flat_ex(const float *x, unsigned cols, void *vtcm_base,
                                size_t act_stride, unsigned tokens,
                                unsigned x_stride, unsigned unit0, unsigned unit1,
                                unsigned layout, int need_q6);
__attribute__((visibility("hidden")))
void apx_tile_rms_pack_vtcm_flat(const float *x, const float *w_rms, float rms_r,
                                 unsigned cols, void *vtcm_base,
                                 unsigned unit0, unsigned unit1,
                                 unsigned layout, int need_q6);
/* Optional collaborative pack performed in the shadow of the first weight UDMA. */
struct apx_tile_pack_hook {
    const float *x;
    const float *w_rms; /* NULL for plain pack, non-NULL for fused RMS+pack */
    float rms_r;
    unsigned cols;
    unsigned layout;
    int need_q6;
    void *act_dst;
    unsigned u0, u1;
    uint32_t *done_cnt;
    unsigned total_lanes;
};
/* Optional fused argmax accumulator for Decode lm_head (all == APX_ARGMAX_LOGITS). */
struct apx_tile_argmax_out {
    uint32_t idx;
    float val;
    int bad;
};
__attribute__((visibility("hidden")))
int apx_compact_linear_vtcm_ex(float *out, const uint8_t *actv, const uint8_t *w,
                               unsigned cols, unsigned type, unsigned first, unsigned end,
                               void *vtcm_slot, unsigned lane,
                               const struct apx_tile_pack_hook *hook,
                               struct apx_tile_argmax_out *amax_out);
__attribute__((visibility("hidden")))
int apx_compact_gate_up_swiglu_pack(uint8_t *act_down, const uint8_t *act_in,
                                    const uint8_t *w_gate, const uint8_t *w_up,
                                    unsigned cols, unsigned first, unsigned end,
                                    void *vtcm_slot, unsigned lane, int down_need_q6,
                                    const struct apx_tile_pack_hook *hook);
__attribute__((visibility("hidden")))
int apx_tile_linear_vtcm(float *out, const uint8_t *actv, const uint8_t *w,
                         unsigned cols, unsigned type, unsigned first, unsigned end,
                         void *vtcm_slot, unsigned lane);
__attribute__((visibility("hidden")))
int apx_tile_linear_vtcm_batch(float *out, const uint8_t *actv, uint32_t act_stride,
                               const uint8_t *w, unsigned cols, unsigned type,
                               unsigned first, unsigned end, unsigned tokens,
                               unsigned out_stride, void *vtcm_slot, unsigned lane);
__attribute__((visibility("hidden")))
int apx_compact_linear_vtcm(float *out, const uint8_t *actv, const uint8_t *w,
                            unsigned cols, unsigned type, unsigned first, unsigned end,
                            void *vtcm_slot, unsigned lane);
__attribute__((visibility("hidden")))
int apx_compact_linear_vtcm_batch(float *out, const uint8_t *actv, uint32_t act_stride,
                                  const uint8_t *w, unsigned cols, unsigned type,
                                  unsigned first, unsigned end, unsigned tokens,
                                  unsigned out_stride, void *vtcm_slot, unsigned lane);
#endif
// Packed per-32 int8 activation block spanning one 256-element K block.
#define APX_Q8_MAX_BLOCKS 128u
struct apx_q8_block {
    int8_t q[2][128];
    float ax[2][32];
    float bs[8];
} __attribute__((aligned(128)));
float apx_f16_value(uint16_t bits);
uint16_t apx_f16_bits(float x);
void apx_row_f32(float *out, const uint8_t *row, unsigned cols, unsigned type);
// Output-major packed weights, FP32 input and accumulation.
void apx_linear(float *out, const float *x, const uint8_t *w, unsigned cols,
                unsigned first_row, unsigned end_row, unsigned type);
// Q4_K rows in the code-first C1 layout: all 128-byte code blocks of a row,
// then its 16-byte headers (same row byte count as the GGUF layout).
__attribute__((visibility("hidden")))
void apx_linear_c1(float *out, const float *x, const uint8_t *w, unsigned cols,
                   unsigned first_row, unsigned end_row, unsigned type);
__attribute__((visibility("hidden")))
void apx_linear_c1_batch(float *out, const float *x, const uint8_t *w, unsigned cols,
                         unsigned first_row, unsigned end_row, unsigned type,
                         unsigned tokens, unsigned x_stride, unsigned out_stride);
__attribute__((visibility("hidden")))
void apx_q8_pack(const float *x, unsigned cols, struct apx_q8_block *pack);
__attribute__((visibility("hidden")))
void apx_linear_q8_hdr(float *out, const struct apx_q8_block *pack, const uint8_t *w,
                       unsigned cols, unsigned first_row, unsigned end_row);
// Q4_K rows in the code-first C1 layout with per-32 int8 activation
// quantization and HVX integer dot products (different arithmetic from
// apx_linear). Decodes the original 16-byte GGUF headers in place, so row
// bytes stay 144 per 256-element block.
__attribute__((visibility("hidden")))
void apx_linear_q8_c1(float *out, const struct apx_q8_block *pack, const uint8_t *w,
                      unsigned cols, unsigned first_row, unsigned end_row);
__attribute__((visibility("hidden")))
void apx_linear_q8_hdr_batch(float *out, const struct apx_q8_block *pack,
                             const uint8_t *w, unsigned cols, unsigned first_row,
                             unsigned end_row, unsigned tokens, unsigned x_stride,
                             unsigned out_stride);
// Multi-token form: evaluates each token's dot product for rows
// [first_row,end_row). On HVX, supported Q4_K/Q6_K shapes pack activations to
// int8 per 32-wide group and use integer dot products (different arithmetic
// from apx_linear); other shapes use the FP32 batch kernel. Token t uses
// x + t*x_stride and writes out + t*out_stride. Hidden and defined near the
// end of ops.c.
__attribute__((visibility("hidden")))
void apx_linear_batch(float *out, const float *x, const uint8_t *w, unsigned cols,
                      unsigned first_row, unsigned end_row, unsigned type,
                      unsigned tokens, unsigned x_stride, unsigned out_stride);
// Shared-pack multi-token Q4_K path used by the HVX worker pool. The caller
// packs one <=32-token batch of x once, then all workers read the shared pack.
__attribute__((visibility("hidden")))
void apx_q4k_pack_batch(const float *x, unsigned cols, unsigned tokens,
                        unsigned x_stride);
__attribute__((visibility("hidden")))
void apx_linear_batch_q4k_packed(float *out, const uint8_t *w, unsigned cols,
                                 unsigned first_row, unsigned end_row,
                                 unsigned tokens, unsigned out_stride,
                                 unsigned layout);
void apx_rms(float *out, const float *x, const float *w, unsigned n, float eps);
void apx_rope(float *x, const float *cos, const float *sin, unsigned heads, unsigned d);
void apx_add(float *dst, const float *src, unsigned n);
void apx_swiglu(float *gate, const float *up, unsigned n);
/* FP16 HMX tile output, 6144 columns; [begin, end) counts token pairs. */
__attribute__((visibility("hidden")))
void apx_hmx_up_swiglu_range(float *gate, unsigned stride, const uint8_t *out_vtcm,
                             unsigned tokens, unsigned begin, unsigned end);
__attribute__((visibility("hidden")))
void apx_hmx_gate_up_swiglu_range(float *out, unsigned stride, const uint8_t *gate,
                                  const uint8_t *up, unsigned tokens, unsigned begin, unsigned end,
                                  int pack);
__attribute__((visibility("hidden")))
void apx_swiglu_lane_batch(float *gate, const float *up, unsigned n,
                           unsigned tokens, unsigned stride,
                           unsigned lane, unsigned lanes);
__attribute__((visibility("hidden")))
void apx_add_lane_batch(float *dst, const float *src, unsigned n,
                        unsigned tokens, unsigned stride,
                        unsigned lane, unsigned lanes);
__attribute__((visibility("hidden")))
void apx_rope_lane_batch(float *q, float *k, const float *v, const float *cos,
                         const float *sin, unsigned tokens, unsigned pos0,
                         unsigned qh, unsigned kh, unsigned d, unsigned head_half,
                         uint16_t *kc, uint16_t *vc, unsigned kv,
                         unsigned q_stride, unsigned k_stride, unsigned v_stride,
                         unsigned lane, unsigned lanes, int write_k);
// Q/out [hq,d], K/V [position,hkv,d], stable trailing-query causal attention.
// On the HVX fast path (d=128) scores needs 2*ceil(visible/32)*32 floats
// (128-byte aligned) when visible>128; smaller visible uses a stack buffer.
void apx_gqa(float *out, const float *q, const uint16_t *k, const uint16_t *v,
             float *scores, unsigned hq, unsigned hk, unsigned d, unsigned visible);
// RoPE on Q/K plus FP16 cache writes of K/V; HVX when pointers are 128-byte
// aligned.
__attribute__((visibility("hidden")))
void apx_rope_kv(float *q, float *k, const float *v, const float *cos, const float *sin,
                 unsigned qh, unsigned kh, unsigned d, uint16_t *kc, uint16_t *vc);
// Lane-parallel hidden GQA entries used by the HVX worker pool and graph.
__attribute__((visibility("hidden")))
void apx_gqa_lane_decode(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                         float *scratch, unsigned hq, unsigned hk, unsigned d,
                         unsigned visible, unsigned lane, unsigned lanes);
__attribute__((visibility("hidden")))
void apx_gqa_lane_batch(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                        float *scratch, unsigned hq, unsigned hk, unsigned d,
                        unsigned pos0, unsigned tokens, unsigned x_stride,
                        unsigned out_stride, unsigned lane, unsigned lanes);
__attribute__((visibility("hidden")))
void apx_gqa_old_pair_lane(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                           float *scratch, unsigned hq, unsigned hk, unsigned pos0,
                           unsigned tokens, unsigned x_stride, unsigned out_stride,
                           unsigned lane, unsigned lanes);
// Position-vectorized batch GQA (d=128). The pool lays out K^T, paired V and
// half-precision Q in the lower VTCM region, runs the prepass across lanes,
// then runs compute tiles of two query heads sharing one KV head.
struct apx_gqa_batch_geom {
    unsigned maxvis, nblk, nsuper, wstride;
    unsigned k_units, v_units, q_units, prep_units;
    unsigned per_token, tasks;
    size_t off_vk, off_vp, off_qh, bytes;
};
__attribute__((visibility("hidden")))
int apx_gqa_batch_geom(unsigned hq, unsigned hk, unsigned d, unsigned pos0,
                       unsigned tokens, struct apx_gqa_batch_geom *g);
__attribute__((visibility("hidden")))
void apx_gqa_batch_prep_lane(uint8_t *vt, const float *q, const uint16_t *k,
                             const uint16_t *v, unsigned hq, unsigned hk, unsigned d,
                             unsigned pos0, unsigned tokens, unsigned x_stride,
                             unsigned lane, unsigned lanes);
__attribute__((visibility("hidden")))
void apx_gqa_batch_comp_lane(const uint8_t *vt, float *out, float *scratch,
                             const float *q, const uint16_t *k, const uint16_t *v,
                             unsigned hq, unsigned hk, unsigned d, unsigned pos0,
                             unsigned tokens, unsigned x_stride, unsigned out_stride,
                             unsigned lane, unsigned lanes);
int apx_argmax_f32_range(const float *x, unsigned start, unsigned end,
                         uint32_t *out_idx, float *out_val);
#endif
