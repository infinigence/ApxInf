#ifndef APX_HMX_W8A8_H
#define APX_HMX_W8A8_H

#include <stddef.h>
#include <stdint.h>

/* Independent v79 INT-HMX W8A8 prefill projection module.
 *
 * Uses paired 64-column x 64-row INT8 HMX matmul (`activation.ub:deep:cm` x
 * `weight.b:deep` -> 4 bias banks -> `cvt.ub:cm` 16-bit split output).
 * Streams existing layout4 Q4_K/Q6_K 32-row tiles from DDR via UDMA
 * double-buffering and rescales directly into interleaved paired weight.b:deep
 * tiles on the HVX pool (zero extra interleave pass).
 *
 * Supported projection shapes:
 *   cols in {2048, 6144} -> n_groups = cols / 2048 in {1, 3} (full 64 K-tiles each)
 *   rows % 64 == 0, rows in [64, 6144] -> even ncol in [2, 192]
 *   tokens in [2, 512] -> n_row_tiles_64 = (tokens + 63) / 64 in [1, 8]
 */
enum {
    APX_W8A8_KGROUP_TILES = 64u,
    APX_W8A8_ACT_TILE_BYTES = 2048u,   /* 64 rows x 32 K (u8, :cm) */
    APX_W8A8_WT_TILE_BYTES = 1024u,    /* 32 cols x 32 K (s8) */
    APX_W8A8_WT_PAIR_BYTES = 2048u,    /* 2 paired 32-col tiles interleaved per K-tile */
    APX_W8A8_OUT_TILE_BYTES = 2048u,   /* 64 rows x 32 cols (u8/s8 split byte, :cm) */
    APX_W8A8_BIAS_BANK_BYTES = 256u,   /* 128B exp + 128B int32 bias */
    APX_W8A8_BIAS_PAIR_BYTES = 1024u,  /* 4 consecutive banks: p_hi, p_lo, s_hi, s_lo */
    APX_W8A8_ALIGN = 256u
};

struct apx_hmx_w8a8_plan {
    unsigned cols, rows, type, layout;
    unsigned n_k_tiles, n_groups;
    unsigned ncol, npairs;
    unsigned tokens, n_row_tiles_64;
    unsigned group_bytes;

    unsigned act_off, act_bytes;
    unsigned da_off, da_bytes;
    unsigned out_off, out_bytes;
    unsigned dw_off, dw_bytes;
    unsigned bias_off, bias_bytes;

    unsigned wbuf_off[2], cbuf_off[2];
    unsigned chunk_pairs, n_chunks;
    unsigned chunk_weight_stride; /* bytes per 32-col tile in source layout */
    unsigned out_streamed, out_group_pairs, ssq_off, amax_off, lt_hf_off;
};

struct apx_hmx_w8a8_gu_plan {
    struct apx_hmx_w8a8_plan base;
    unsigned lanes;
    unsigned streamed_groups;
    unsigned act_in_off, act_in_bytes;
    unsigned act_down_off, act_down_bytes;
    unsigned da_down_off, da_down_bytes;
    unsigned glu_tmp_off, glu_tmp_bytes;
    unsigned da_in_off, da_in_bytes;
    unsigned dw_gate_off, dw_up_off, dw_bytes;
    unsigned gate_out_off, up_out_off, out_bytes;
    unsigned chunk_streamed, amax_off, glu_fp16_off;
};

/* Portable planner: shared by cDSP and host unit tests. */
int apx_hmx_w8a8_plan_compute(unsigned cols, unsigned rows, unsigned type,
                              size_t vtcm_cap, unsigned tokens, unsigned layout,
                              struct apx_hmx_w8a8_plan *p);

int apx_hmx_w8a8_gu_plan_compute(size_t vtcm_cap, unsigned tokens,
                                 unsigned lanes, unsigned layout,
                                 struct apx_hmx_w8a8_gu_plan *gu);

unsigned apx_hmx_w8a8_out_units(const struct apx_hmx_w8a8_plan *p);

/* Portable scalar reference for layout4 Q4_K / Q6_K W8A8 rescale + bias +
 * 16-bit split reconstruction (used by ops_test.c). */
#if !defined(__hexagon__)
int apx_hmx_w8a8_ref_linear(float *out, const float *x, const uint8_t *w_layout4,
                            unsigned cols, unsigned rows, unsigned type,
                            unsigned tokens, unsigned x_stride, unsigned out_stride);
#endif

#if defined(__hexagon__) && __HEXAGON_ARCH__ == 79
#define APX_W8A8_HIDDEN __attribute__((visibility("hidden")))

APX_W8A8_HIDDEN void apx_hmx_w8a8_pack_act_range(
    const float *x, unsigned cols, unsigned tokens, unsigned x_stride,
    uint8_t *act_vtcm, float *da_vtcm, unsigned n_row_tiles_64,
    unsigned lane, unsigned nlanes);

APX_W8A8_HIDDEN void apx_hmx_w8a8_rms_pack_range(
    const float *x, const float *w_rms, unsigned cols, float eps,
    unsigned tokens, unsigned x_stride, uint8_t *act_vtcm, float *da_vtcm,
    unsigned n_row_tiles_64, unsigned lane, unsigned nlanes);

APX_W8A8_HIDDEN void apx_hmx_w8a8_rescale_range(
    const uint8_t *src_cbuf, uint8_t *dst_wbuf, float *dw_vtcm, uint8_t *bias_vtcm,
    const uint8_t *w8_meta, const struct apx_hmx_w8a8_plan *p, unsigned pair0,
    unsigned npairs_chunk, unsigned unit0, unsigned unit1);

APX_W8A8_HIDDEN void apx_hmx_w8a8_rescale_q4_sb_range(
    const uint8_t *src_cbuf, uint8_t *dst_wbuf, float *dw_vtcm, uint8_t *bias_vtcm,
    const uint8_t *w8_meta, const struct apx_hmx_w8a8_plan *p, unsigned pair0,
    unsigned npairs_chunk, unsigned sb0, unsigned sb1);

enum {
    APX_W8_EPI_NONE = 0,
    APX_W8_EPI_V_KV_FP16 = 1,
    APX_W8_EPI_K_ROPE_FP16 = 2,
    APX_W8_EPI_Q_ROPE_F32 = 3,
    APX_W8_EPI_Q_ROPE_TILE = 4,
    APX_W8_EPI_Q_ROPE_TILE_DDR = 5
};
struct apx_hmx_w8a8_qkv_epi {
    int mode;
    uint16_t *kv_dst;
    const float *cs;
    const float *sn;
    unsigned kv_stride;
};

APX_W8A8_HIDDEN void apx_hmx_w8a8_out_range(
    float *out, unsigned out_stride, const uint8_t *out_vtcm,
    const float *da_vtcm, const float *dw_vtcm,
    const struct apx_hmx_w8a8_plan *p, unsigned unit0, unsigned unit1,
    int add_inplace);

APX_W8A8_HIDDEN void apx_hmx_w8a8_out_chunk_range(
    float *out, unsigned out_stride, const uint8_t *obuf,
    const float *da_vtcm, const float *dw_vtcm,
    const struct apx_hmx_w8a8_plan *p, unsigned pair0, unsigned chunk_np,
    unsigned unit0, unsigned unit1, int add_inplace);

APX_W8A8_HIDDEN void apx_hmx_w8a8_out_group_add_rms_range(
    float *out, unsigned out_stride, uint8_t *vtcm,
    const struct apx_hmx_w8a8_plan *p, const float *w_rms,
    unsigned g_pair0, unsigned g_np, unsigned unit0, unsigned unit1);

APX_W8A8_HIDDEN void apx_hmx_w8a8_rms_pack_pass2_range(
    const float *x, unsigned x_stride, uint8_t *vtcm,
    const struct apx_hmx_w8a8_plan *p, const float *w_rms, float eps,
    unsigned act_dst_off, unsigned da_dst_off, unsigned lane, unsigned nlanes);

APX_W8A8_HIDDEN void apx_hmx_w8a8_gu_chunk_swiglu_range(
    uint8_t *vtcm, const struct apx_hmx_w8a8_gu_plan *gu,
    const uint8_t *gate_chunk, const uint8_t *up_chunk,
    unsigned pair0, unsigned np, unsigned lane, unsigned nlanes);

APX_W8A8_HIDDEN void apx_hmx_w8a8_gu_pass2_pack_range(
    uint8_t *vtcm, const struct apx_hmx_w8a8_gu_plan *gu,
    unsigned g_down, unsigned lane, unsigned nlanes);

APX_W8A8_HIDDEN void apx_hmx_w8a8_gu_half1_swiglu_pack_range(
    uint8_t *vtcm, const struct apx_hmx_w8a8_gu_plan *gu,
    const uint8_t *gate_chunk, const uint8_t *up_chunk,
    unsigned g_down, unsigned pair0, unsigned np,
    unsigned lane, unsigned nlanes);

APX_W8A8_HIDDEN void apx_hmx_w8a8_out_qkv_range(
    float *out, unsigned out_stride, const uint8_t *out_vtcm,
    const float *da_vtcm, const float *dw_vtcm,
    const struct apx_hmx_w8a8_plan *p, unsigned unit0, unsigned unit1,
    const struct apx_hmx_w8a8_qkv_epi *epi);

APX_W8A8_HIDDEN void apx_hmx_w8a8_run_chunk(
    const uint8_t *act_vtcm, const uint8_t *wbuf, const uint8_t *bias_vtcm,
    uint8_t *out_vtcm, const struct apx_hmx_w8a8_plan *p,
    unsigned pair0, unsigned npairs_chunk);

APX_W8A8_HIDDEN void apx_hmx_w8a8_gu_swiglu_pack_range(
    float *out_fp32, unsigned out_stride, int write_fp32, uint8_t *vtcm,
    const struct apx_hmx_w8a8_gu_plan *gu, unsigned lane, unsigned nlanes,
    unsigned g_only);

APX_W8A8_HIDDEN void apx_hmx_w8a8_copy_vtcm_range(
    uint8_t *dst, const uint8_t *src, unsigned u0, unsigned u1);

APX_W8A8_HIDDEN void apx_hmx_w8a8_out_add_rms_pack_range(
    float *out, unsigned out_stride, uint8_t *vtcm,
    const struct apx_hmx_w8a8_plan *p, const float *w_rms, float eps,
    unsigned act_dst_off, unsigned da_dst_off, unsigned lane, unsigned nlanes);

#endif

#endif /* APX_HMX_W8A8_H */
