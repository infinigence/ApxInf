#ifndef APX_HMX_PREFILL_H
#define APX_HMX_PREFILL_H
#include <stddef.h>
#include <stdint.h>

/* Independent v79 HMX prefill projection path.
 *
 * The lower VTCM region [0, capacity) holds fixed fp16 HMX buffers; the
 * existing tile path keeps its six slots above that region.  All offsets are
 * within the 8 MiB VTCM allocation.
 */
enum {
    APX_HMX_OFF_BIAS = 0u,
    APX_HMX_OFF_ACT = 0x800u,
    APX_HMX_OFF_ACT2048 = 0x800u,
    APX_HMX_OFF_ACT6144 = 0x20800u,
    APX_HMX_OFF_OUT = 0x80800u,
    /* Up to four 32-token halves (128 tokens) share one weight pass. */
    APX_HMX_MAX_OUT_BYTES = 6144u * 64u * 4u,
    APX_HMX_ALIGN = 128u
};
/* Number of 32-token token tiles ("halves") that share one weight pass. */
static inline unsigned apx_hmx_halves(unsigned tokens) {
    return (tokens + 31u) / 32u;
}

struct apx_hmx_plan {
    unsigned cols, rows, type, G, ncol;
    unsigned group_bytes;
    unsigned act_off, act_half_bytes, halves;
    unsigned out_off, out_bytes;
    unsigned wbuf_off[2], cbuf_off[2];
    unsigned chunk_weight_stride;
    unsigned chunk_cols, n_chunks;
};
/* Portable planner: shared by the cDSP path and host-side unit tests. */
int apx_hmx_plan_compute(unsigned cols, unsigned rows, unsigned type,
                         size_t vtcm_cap, unsigned tokens,
                         struct apx_hmx_plan *p);

/* Fixed Q4_K Gate/Up shape. Both projections use p; the extra Gate tile
 * buffer starts at *gate_off and is disjoint from all buffers in p. */
int apx_hmx_gate_up_plan(size_t vtcm_cap, unsigned tokens,
                         struct apx_hmx_plan *p, size_t *gate_off);

/* Down consumer plan for the fused SwiGLU -> Down handoff.  The packed fp16
 * activation lives in the Gate/Up output-tile region at act_off and Down's
 * fp32 output is written into the dead Gate/Up activation region at out_off.
 * Both regions are disjoint and the weight workspace starts after both. */
int apx_hmx_down_handoff_plan(size_t vtcm_cap, unsigned cols, unsigned rows,
                              unsigned type, unsigned tokens,
                              unsigned act_off, unsigned out_off,
                              struct apx_hmx_plan *p);

/* HMX tiled causal GQA geometry (fp16 spatial-major tiles in VTCM). */
struct apx_hmx_gqa_plan {
    unsigned hq, hk, d, pos0, tokens, x_stride, out_stride;
    unsigned maxvis, nblk, nh, group, pairs, lanes;
    unsigned q_off, k_off, v_off, sp_off, o_off, sm_off;
    unsigned prep_units, soft_units, out_units;
};

/* VTCM-tiled UDMA-overlapped HMX FlashAttention-2 / FlashDecoding geometry. */
enum {
    APX_HMX_FLASH_PREFILL_BKV = 1408u,
    APX_HMX_FLASH_PREFILL_BNBLK = 44u,
    APX_HMX_FLASH_PREFILL_BKV_512 = 896u,
    APX_HMX_FLASH_PREFILL_BNBLK_512 = 28u,
    APX_HMX_FLASH_SUB_NH = 2u,
    APX_HMX_FLASH_DEC_BKV = 1024u,
    APX_HMX_FLASH_DEC_BNBLK = 32u,
};
struct apx_hmx_flash_plan {
    unsigned hq, hk, d, pos0, tokens, x_stride, out_stride;
    unsigned maxvis, nh, sub_nh, group, lanes;
    unsigned b_kv, b_nblk;
    unsigned q_off, k_off, v_off;
    unsigned sp_off[2], o_off[2];
    unsigned oacc_off;
    unsigned raw_k_off[2], raw_v_off[2];
    unsigned m_off, l_off, a_off, b_off;
    unsigned ml_bytes, sm_off;
};
struct apx_hmx_flash_wave {
    unsigned kh, h0, nh_w, buf, wave_nblk, k0, klen, o_off;
};

#if defined(__hexagon__) && __HEXAGON_ARCH__ == 79
#define APX_HMX_HIDDEN __attribute__((visibility("hidden")))
APX_HMX_HIDDEN int apx_hmx_plan(unsigned cols, unsigned rows, unsigned type,
                                size_t vtcm_cap, unsigned tokens,
                                struct apx_hmx_plan *p);
/* Lazy HMX worker session; start acquires the resource lock on the worker
 * thread, stop joins it and releases that lock. */
APX_HMX_HIDDEN int apx_hmx_worker_start(void *vtcm_base);
APX_HMX_HIDDEN int apx_hmx_worker_stop(void);
APX_HMX_HIDDEN int apx_hmx_worker_started(void);
APX_HMX_HIDDEN int apx_hmx_submit(const uint8_t *act, const uint8_t *wbuf, void *out,
                                  unsigned k_tiles, unsigned c0, unsigned ncols,
                                  unsigned halves, unsigned act_half_bytes,
                                  unsigned out_half_bytes);
struct apx_hmx_w8a8_plan;
APX_HMX_HIDDEN int apx_hmx_w8a8_submit(const uint8_t *act_vtcm,
                                       const uint8_t *wbuf,
                                       const uint8_t *bias_vtcm,
                                       uint8_t *out_vtcm,
                                       const struct apx_hmx_w8a8_plan *p,
                                       unsigned pair0, unsigned npairs_chunk);
APX_HMX_HIDDEN int apx_hmx_gqa_submit_qk_all(uint8_t *vt,
                                             const struct apx_hmx_gqa_plan *gp);
APX_HMX_HIDDEN int apx_hmx_gqa_submit_pv_all(uint8_t *vt,
                                             const struct apx_hmx_gqa_plan *gp);
APX_HMX_HIDDEN int apx_hmx_gqa_submit_qk_kh(uint8_t *vt,
                                            const struct apx_hmx_gqa_plan *gp,
                                            unsigned kh);
APX_HMX_HIDDEN int apx_hmx_gqa_submit_pv_kh(uint8_t *vt,
                                            const struct apx_hmx_gqa_plan *gp,
                                            unsigned kh);
APX_HMX_HIDDEN int apx_hmx_wait(void);
APX_HMX_HIDDEN void apx_hmx_write_bias(void *vtcm_base);
/* HVX lane ranges over flat unit indices. */
APX_HMX_HIDDEN void apx_hmx_pack_range(const float *x, unsigned cols, uint8_t *act,
                                       unsigned tokens, unsigned x_stride,
                                       unsigned unit0, unsigned unit1);
APX_HMX_HIDDEN void apx_hmx_pack_wide_range(const float *x, unsigned cols,
                                            uint8_t *act, unsigned act_half_bytes,
                                            unsigned tokens, unsigned x_stride,
                                            unsigned unit0, unsigned unit1);
APX_HMX_HIDDEN void apx_hmx_deq_range(const uint8_t *src, uint8_t *dst, unsigned type,
                                      unsigned begin, unsigned end);
APX_HMX_HIDDEN void apx_hmx_out_range(float *out, unsigned out_stride,
                                      const uint8_t *out_vtcm, unsigned rows,
                                      unsigned tokens, unsigned unit0, unsigned unit1);
APX_HMX_HIDDEN int apx_hmx_dma_start(void *dst, const void *src, unsigned bytes);
APX_HMX_HIDDEN int apx_hmx_dma_start_pair(void *dst0, const void *src0, unsigned bytes0,
                                          void *dst1, const void *src1, unsigned bytes1);
APX_HMX_HIDDEN uint32_t apx_hmx_dma_wait(void);
APX_HMX_HIDDEN int apx_hmx_gqa_plan(unsigned hq, unsigned hk, unsigned d,
                                    unsigned pos0, unsigned tokens,
                                    unsigned x_stride, unsigned out_stride,
                                    size_t vtcm_cap, unsigned lanes,
                                    struct apx_hmx_gqa_plan *p);
APX_HMX_HIDDEN void apx_hmx_gqa_prep_range(uint8_t *vt,
                                           const struct apx_hmx_gqa_plan *p,
                                           const float *q, const uint16_t *k,
                                           const uint16_t *v, unsigned u0,
                                           unsigned u1);
APX_HMX_HIDDEN void apx_hmx_gqa_soft_range(uint8_t *vt,
                                           const struct apx_hmx_gqa_plan *p,
                                           unsigned kh, unsigned half,
                                           unsigned lane, unsigned u0,
                                           unsigned u1);
APX_HMX_HIDDEN void apx_hmx_gqa_out_range(const uint8_t *vt,
                                          const struct apx_hmx_gqa_plan *p,
                                          float *out, unsigned kh,
                                          unsigned half, unsigned u0,
                                          unsigned u1);
APX_HMX_HIDDEN int apx_hmx_gqa_wide_plan(unsigned hq, unsigned hk, unsigned d,
                                         unsigned pos0, unsigned tokens,
                                         unsigned x_stride, unsigned out_stride,
                                         size_t vtcm_cap, unsigned lanes,
                                         struct apx_hmx_gqa_plan *p);
APX_HMX_HIDDEN void apx_hmx_gqa_prep_kh_range(uint8_t *vt,
                                               const struct apx_hmx_gqa_plan *p,
                                               const float *q, const uint16_t *k,
                                               const uint16_t *v, unsigned kh,
                                               unsigned u0, unsigned u1);
APX_HMX_HIDDEN void apx_hmx_gqa_soft_wide_range(uint8_t *vt,
                                                const struct apx_hmx_gqa_plan *p,
                                                unsigned lane, unsigned u0,
                                                unsigned u1);
APX_HMX_HIDDEN void apx_hmx_gqa_soft_wide_kh_range(uint8_t *vt,
                                                   const struct apx_hmx_gqa_plan *p,
                                                   unsigned kh, unsigned lane,
                                                   unsigned u0, unsigned u1);
APX_HMX_HIDDEN void apx_hmx_gqa_out_wide_range(const uint8_t *vt,
                                               const struct apx_hmx_gqa_plan *p,
                                               float *out, unsigned u0,
                                               unsigned u1);
APX_HMX_HIDDEN void apx_hmx_gqa_out_wide_kh_range(const uint8_t *vt,
                                                  const struct apx_hmx_gqa_plan *p,
                                                  float *out, unsigned kh,
                                                  unsigned u0, unsigned u1);
APX_HMX_HIDDEN void apx_hmx_gqa_out_w8pack_kh0_range(uint8_t *vt,
                                                     const struct apx_hmx_gqa_plan *p,
                                                     unsigned lane, unsigned nlanes);
APX_HMX_HIDDEN void apx_hmx_gqa_out_w8pack_kh1_range(uint8_t *vt,
                                                     const struct apx_hmx_gqa_plan *p,
                                                     unsigned lane, unsigned nlanes);
APX_HMX_HIDDEN void apx_hmx_gqa_out_w8pack_range(uint8_t *vt,
                                                 const struct apx_hmx_gqa_plan *p,
                                                 unsigned lane, unsigned nlanes);
/* FlashAttention-2 prefill (tokens 2..128 q_tile, pos0+tokens > 512) & FlashDecoding (tokens=1, visible > 512). */
APX_HMX_HIDDEN int apx_hmx_flash_plan(unsigned hq, unsigned hk, unsigned d,
                                      unsigned pos0, unsigned tokens,
                                      unsigned x_stride, unsigned out_stride,
                                      size_t vtcm_cap, unsigned lanes,
                                      struct apx_hmx_flash_plan *p);
APX_HMX_HIDDEN int apx_hmx_flash_decode_plan(unsigned hq, unsigned hk, unsigned d,
                                             unsigned visible, size_t vtcm_cap,
                                             unsigned lanes,
                                             struct apx_hmx_flash_plan *p);
APX_HMX_HIDDEN int apx_hmx_flash_submit_qk(uint8_t *vt,
                                           const struct apx_hmx_flash_plan *fp,
                                           const struct apx_hmx_flash_wave *fw);
APX_HMX_HIDDEN int apx_hmx_flash_submit_pv(uint8_t *vt,
                                           const struct apx_hmx_flash_plan *fp,
                                           const struct apx_hmx_flash_wave *fw);
APX_HMX_HIDDEN int apx_hmx_flash_submit_pv_qk(uint8_t *vt,
                                              const struct apx_hmx_flash_plan *fp,
                                              const struct apx_hmx_flash_wave *fw_pv,
                                              const struct apx_hmx_flash_wave *fw_qk);
APX_HMX_HIDDEN int apx_hmx_flash_dec_submit_qk(uint8_t *vt,
                                               const struct apx_hmx_flash_plan *fp,
                                               unsigned k_nblk);
APX_HMX_HIDDEN int apx_hmx_flash_dec_submit_pv(uint8_t *vt,
                                               const struct apx_hmx_flash_plan *fp,
                                               unsigned k_nblk);
APX_HMX_HIDDEN void apx_hmx_flash_prep_q_range(uint8_t *vt,
                                               const struct apx_hmx_flash_plan *p,
                                               const float *q, unsigned u0,
                                               unsigned u1);
APX_HMX_HIDDEN void apx_hmx_flash_prep_k_range(uint8_t *vt,
                                               const struct apx_hmx_flash_plan *p,
                                               unsigned raw_idx, unsigned klen,
                                               unsigned kh_sel,
                                               unsigned u0, unsigned u1);
APX_HMX_HIDDEN void apx_hmx_flash_prep_v_range(uint8_t *vt,
                                               const struct apx_hmx_flash_plan *p,
                                               unsigned raw_v_idx, unsigned klen,
                                               unsigned kh_sel,
                                               unsigned u0, unsigned u1);
APX_HMX_HIDDEN void apx_hmx_flash_soft_range(uint8_t *vt,
                                             const struct apx_hmx_flash_plan *p,
                                             const struct apx_hmx_flash_wave *w,
                                             unsigned lane, unsigned u0,
                                             unsigned u1);
APX_HMX_HIDDEN void apx_hmx_flash_oacc_range(uint8_t *vt,
                                             const struct apx_hmx_flash_plan *p,
                                             const struct apx_hmx_flash_wave *w,
                                             unsigned u0, unsigned u1);
APX_HMX_HIDDEN void apx_hmx_flash_out_range(const uint8_t *vt,
                                            const struct apx_hmx_flash_plan *p,
                                            float *out, unsigned u0,
                                            unsigned u1);
APX_HMX_HIDDEN void apx_hmx_flash_out_w8pack_range(uint8_t *vt,
                                                   const struct apx_hmx_flash_plan *p,
                                                   uint8_t *act_dst,
                                                   float *da_dst,
                                                   unsigned q_tokens,
                                                   unsigned lane,
                                                   unsigned nlanes);
APX_HMX_HIDDEN void apx_hmx_flash_dec_prep_q(uint8_t *vt,
                                             const struct apx_hmx_flash_plan *p,
                                             const float *q);
APX_HMX_HIDDEN void apx_hmx_flash_dec_soft_range(uint8_t *vt,
                                                 const struct apx_hmx_flash_plan *p,
                                                 unsigned klen, unsigned lane,
                                                 unsigned u0, unsigned u1);
APX_HMX_HIDDEN void apx_hmx_flash_dec_oacc_range(uint8_t *vt,
                                                 const struct apx_hmx_flash_plan *p,
                                                 unsigned u0, unsigned u1);
APX_HMX_HIDDEN void apx_hmx_flash_dec_out(const uint8_t *vt,
                                          const struct apx_hmx_flash_plan *p,
                                          float *out);
#else
/* Host build isolation: HMX/HVX code is cDSP-only; these stubs keep the
 * portable host tests linkable if the module is compiled there. */
static inline int apx_hmx_plan(unsigned cols, unsigned rows, unsigned type,
                               size_t vtcm_cap, unsigned tokens,
                               struct apx_hmx_plan *p) {
    return apx_hmx_plan_compute(cols, rows, type, vtcm_cap, tokens, p);
}
static inline int apx_hmx_worker_start(void *vtcm_base) { (void)vtcm_base; return -1; }
static inline int apx_hmx_worker_stop(void) { return 0; }
static inline int apx_hmx_worker_started(void) { return 0; }
static inline int apx_hmx_submit(const uint8_t *act, const uint8_t *wbuf, void *out,
                                 unsigned k_tiles, unsigned c0, unsigned ncols,
                                 unsigned halves, unsigned act_half_bytes,
                                 unsigned out_half_bytes) {
    (void)act; (void)wbuf; (void)out; (void)k_tiles; (void)c0; (void)ncols;
    (void)halves; (void)act_half_bytes; (void)out_half_bytes;
    return -1;
}
static inline int apx_hmx_wait(void) { return -1; }
static inline void apx_hmx_write_bias(void *vtcm_base) { (void)vtcm_base; }
static inline void apx_hmx_pack_range(const float *x, unsigned cols, uint8_t *act,
                                      unsigned tokens, unsigned x_stride,
                                      unsigned unit0, unsigned unit1) {
    (void)x; (void)cols; (void)act; (void)tokens; (void)x_stride;
    (void)unit0; (void)unit1;
}
static inline void apx_hmx_pack_wide_range(const float *x, unsigned cols,
                                           uint8_t *act, unsigned act_half_bytes,
                                           unsigned tokens, unsigned x_stride,
                                           unsigned unit0, unsigned unit1) {
    (void)x; (void)cols; (void)act; (void)act_half_bytes; (void)tokens;
    (void)x_stride; (void)unit0; (void)unit1;
}
static inline void apx_hmx_deq_range(const uint8_t *src, uint8_t *dst, unsigned type,
                                     unsigned begin, unsigned end) {
    (void)src; (void)dst; (void)type; (void)begin; (void)end;
}
static inline void apx_hmx_out_range(float *out, unsigned out_stride,
                                     const uint8_t *out_vtcm, unsigned rows,
                                     unsigned tokens, unsigned unit0, unsigned unit1) {
    (void)out; (void)out_stride; (void)out_vtcm; (void)rows; (void)tokens;
    (void)unit0; (void)unit1;
}
static inline int apx_hmx_dma_start(void *dst, const void *src, unsigned bytes) {
    (void)dst; (void)src; (void)bytes;
    return -1;
}
static inline uint32_t apx_hmx_dma_wait(void) { return 1; }
static inline int apx_hmx_gqa_plan(unsigned hq, unsigned hk, unsigned d,
                                   unsigned pos0, unsigned tokens,
                                   unsigned x_stride, unsigned out_stride,
                                   size_t vtcm_cap, unsigned lanes,
                                   struct apx_hmx_gqa_plan *p) {
    (void)hq; (void)hk; (void)d; (void)pos0; (void)tokens; (void)x_stride;
    (void)out_stride; (void)vtcm_cap; (void)lanes; (void)p;
    return -1;
}
static inline void apx_hmx_gqa_prep_range(uint8_t *vt,
                                          const struct apx_hmx_gqa_plan *p,
                                          const float *q, const uint16_t *k,
                                          const uint16_t *v, unsigned u0,
                                          unsigned u1) {
    (void)vt; (void)p; (void)q; (void)k; (void)v; (void)u0; (void)u1;
}
static inline void apx_hmx_gqa_soft_range(uint8_t *vt,
                                          const struct apx_hmx_gqa_plan *p,
                                          unsigned kh, unsigned half,
                                          unsigned lane, unsigned u0,
                                          unsigned u1) {
    (void)vt; (void)p; (void)kh; (void)half; (void)lane; (void)u0; (void)u1;
}
static inline void apx_hmx_gqa_out_range(const uint8_t *vt,
                                         const struct apx_hmx_gqa_plan *p,
                                         float *out, unsigned kh,
                                         unsigned half, unsigned u0,
                                         unsigned u1) {
    (void)vt; (void)p; (void)out; (void)kh; (void)half; (void)u0; (void)u1;
}
#endif

/* Internal p128 staged GQA handoff: fixed 32×2048 half and aligned regions. */
__attribute__((visibility("hidden"))) unsigned r16_stage_copy_range(
    const uint8_t *, uint8_t *, unsigned, unsigned, unsigned, unsigned);
__attribute__((visibility("hidden"))) void r16_stage_restore_range(
    float *, unsigned, const uint8_t *, unsigned, unsigned, unsigned);
#endif
