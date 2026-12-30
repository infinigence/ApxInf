/* Independent v79 HMX prefill projection module.
 *
 * Streams compact layout4 Q4_K/Q6_K 32-row tiles from DDR into VTCM through
 * UDMA (double buffered), dequantizes each group to fp16 spatial-major on
 * the HVX pool lanes, runs the HMX fp16 matmul on one dedicated HMX worker,
 * and converts the fp16 spatial-major result back to the row-major fp32
 * output contract on all pool lanes.  No external inference library is used.
 */
#include "hmx_prefill.h"
#include "hmx_w8a8.h"
#include "ops.h"

/* ---- VTCM plan / three-stage pipeline layout (host-testable) ----
 * tokens<=32 uses the original single-half layout; 33..128 tokens share one
 * weight pass across 2..4 32-token halves. */
static int hmx_plan_tail(struct apx_hmx_plan *p, size_t vtcm_cap,
                         uint32_t wbase) {
    if (vtcm_cap > 0xffffffffu) vtcm_cap = 0xffffffffu;
    if ((uint64_t)wbase > (uint64_t)vtcm_cap) return -3;
    uint32_t maxfit = 0;
    for (uint32_t c = 1; c <= p->ncol; ++c) {
        const uint64_t W = (uint64_t)c * p->G * 2048u;
        const uint64_t C = (uint64_t)c * p->G * p->group_bytes;
        const uint64_t end = (uint64_t)wbase + 2u * W + 2u * C;
        if (end <= (uint64_t)vtcm_cap) maxfit = c;
        else break;
    }
    if (!maxfit) return -3;
    uint32_t desired = (p->ncol <= 8u) ? p->ncol : (p->ncol + 7u) / 8u;
    uint32_t eff = desired < maxfit ? desired : maxfit;
    uint32_t nch = (p->ncol + eff - 1u) / eff;
    uint32_t chunk = (p->ncol + nch - 1u) / nch;
    if (chunk > maxfit) chunk = maxfit;
    p->chunk_cols = chunk;
    p->n_chunks = (p->ncol + chunk - 1u) / chunk;
    /* Keep at least two pipeline chunks whenever there is more than one
     * output col-tile (a lone chunk can corrupt tail tiles). */
    if (p->n_chunks == 1u && p->ncol > 1u) {
        chunk = (p->ncol + 1u) / 2u;
        if (chunk < 1u) chunk = 1u;
        if (chunk > maxfit) chunk = maxfit;
        p->chunk_cols = chunk;
        p->n_chunks = (p->ncol + chunk - 1u) / chunk;
    }
    if (p->chunk_cols == 0 || p->chunk_cols > maxfit) return -4;
    const uint32_t W = p->chunk_cols * p->G * 2048u;
    const uint32_t C = p->chunk_cols * p->G * p->group_bytes;
    p->wbuf_off[0] = wbase;
    p->wbuf_off[1] = wbase + W;
    p->cbuf_off[0] = wbase + 2u * W;
    p->cbuf_off[1] = wbase + 2u * W + C;
    p->chunk_weight_stride = p->G * p->group_bytes;
    const uint64_t end = (uint64_t)wbase + 2u * W + 2u * C;
    if (end > (uint64_t)vtcm_cap) return -5;
    return 0;
}
int apx_hmx_plan_compute(unsigned cols, unsigned rows, unsigned type,
                         size_t vtcm_cap, unsigned tokens,
                         struct apx_hmx_plan *p) {
    if (!p || (type != APX_Q4_K && type != APX_Q6_K)) return -1;
    if (cols != 2048u && cols != 6144u) return -1;
    if (!rows || (rows % 32u) || rows > 6144u) return -1;
    if (!tokens || tokens > 128u) return -1;
    p->cols = cols;
    p->rows = rows;
    p->type = type;
    p->G = cols / 32u;
    p->ncol = rows / 32u;
    p->group_bytes = (type == APX_Q6_K) ? APX_TILE_Q6_GROUP_BYTES
                                        : APX_TILE_Q4_GROUP_BYTES;
    if (tokens > 32u) {
        /* Two to four 32-token activation and output halves share one weight
         * pass (33..64 -> 2, 65..96 -> 3, 97..128 -> 4). */
        p->halves = apx_hmx_halves(tokens);
        p->act_half_bytes = cols * 64u;
        p->act_off = APX_HMX_OFF_ACT;
        p->out_off = p->act_off + p->halves * p->act_half_bytes;
        p->out_bytes = p->ncol * 2048u * p->halves;
    } else {
        /* Preserve the single-half layout byte-for-byte for <=32 tokens. */
        p->halves = 1u;
        p->act_half_bytes = 0u;
        p->act_off = (cols == 2048u) ? APX_HMX_OFF_ACT2048
                                     : APX_HMX_OFF_ACT6144;
        p->out_off = APX_HMX_OFF_OUT;
        p->out_bytes = p->ncol * 2048u;
    }
    if (p->out_bytes > APX_HMX_MAX_OUT_BYTES) return -2;
    const uint32_t wbase = (p->out_off + p->out_bytes + 2047u) & ~2047u;
    return hmx_plan_tail(p, vtcm_cap, wbase);
}

/* Down plan for the direct SwiGLU -> Down activation handoff.  The packed
 * fp16 activation sits at act_off (the consumed Gate/Up Up-tile region) and
 * the fp32 result is written at out_off (the dead Gate/Up activation region).
 * Both regions must be disjoint and aligned; weight buffers follow the
 * larger end so the chunk split matches the canonical plan. */
int apx_hmx_down_handoff_plan(size_t vtcm_cap, unsigned cols, unsigned rows,
                              unsigned type, unsigned tokens,
                              unsigned act_off, unsigned out_off,
                              struct apx_hmx_plan *p) {
    if (!p || (type != APX_Q4_K && type != APX_Q6_K)) return -1;
    if (cols != 6144u) return -1;
    if (!rows || (rows % 32u) || rows > 6144u) return -1;
    if (tokens < 2u || tokens > 128u) return -1;
    if ((act_off & (APX_HMX_ALIGN - 1u)) ||
        (out_off & (APX_HMX_ALIGN - 1u))) return -1;
    p->cols = cols;
    p->rows = rows;
    p->type = type;
    p->G = cols / 32u;
    p->ncol = rows / 32u;
    p->group_bytes = (type == APX_Q6_K) ? APX_TILE_Q6_GROUP_BYTES
                                        : APX_TILE_Q4_GROUP_BYTES;
    p->halves = (tokens > 32u) ? apx_hmx_halves(tokens) : 1u;
    p->act_half_bytes = (tokens > 32u) ? cols * 64u : 0u;
    p->act_off = act_off;
    p->out_off = out_off;
    p->out_bytes = p->ncol * 2048u * p->halves;
    if (p->out_bytes > APX_HMX_MAX_OUT_BYTES) return -2;
    const uint64_t act_end = (uint64_t)act_off +
                             (uint64_t)p->halves * cols * 64u;
    const uint64_t out_end = (uint64_t)out_off + p->out_bytes;
    const uint64_t cap = vtcm_cap > 0xffffffffu ? 0xffffffffu : (uint64_t)vtcm_cap;
    if (act_end > cap || out_end > cap) return -2;
    if (act_end > (uint64_t)out_off && out_end > (uint64_t)act_off) return -1;
    const uint64_t max_end = act_end > out_end ? act_end : out_end;
    if (max_end > UINT64_MAX - 2047u) return -2;
    const uint64_t wbase = (max_end + 2047u) & ~(uint64_t)2047u;
    if (wbase > cap) return -2;
    return hmx_plan_tail(p, vtcm_cap, (uint32_t)wbase);
}

/* Keep Gate's FP16 tiles above the shared FP16 pipeline workspace. */
int apx_hmx_gate_up_plan(size_t vtcm_cap, unsigned tokens,
                         struct apx_hmx_plan *p, size_t *gate_off) {
    if (tokens <= 1u || tokens > 128u || !gate_off) return -1;
    const size_t bytes = apx_hmx_halves(tokens) * 6144u * 64u;
    const size_t cap = vtcm_cap & ~(size_t)(APX_HMX_ALIGN - 1u);
    if (bytes >= cap) return -1;
    const size_t off = cap - bytes;
    const int rc = apx_hmx_plan_compute(2048u, 6144u, APX_Q4_K, off, tokens, p);
    if (rc) return rc;
    *gate_off = off;
    return 0;
}

#if !defined(__hexagon__) || __HEXAGON_ARCH__ != 79
typedef int apx_hmx_prefill_not_cdsp;
#else

#include "platform.h"
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <qurt_memory.h>
#include <qurt_sem.h>
#include <qurt_thread.h>
#include <HAP_compute_res.h>
#include <string.h>

extern void apx_hmx_f16_tile(const void *act, uint32_t ctrl, const void *wt,
                             void *out, const void *bias, uint32_t zero);
extern void apx_hmx_f16_load_bias(const void *bias);
extern void apx_hmx_f16_tile_nobias(const void *act, uint32_t ctrl,
                                    const void *wt, void *out);
extern void apx_hmx_f16_tile2_nobias(const void *act, const void *wt,
                                     uint32_t ctrl2, void *out);
extern void apx_hmx_f16_qk_row(const void *qa_g, const void *kw,
                               void *sp_g, uint32_t hl_nblk);
extern void apx_hmx_f16_qk_half(const void *qa, const void *kw,
                                void *sp, uint32_t hl_nblk,
                                uint32_t sp_g_stride);
extern void apx_hmx_f16_pv_half1(const void *sp, const void *vw, void *ob,
                                 uint32_t hl_nblk, uint32_t sp_g_stride,
                                 uint32_t vw_dt_stride);
extern void apx_hmx_f16_pv_half2(const void *sp, const void *vw, void *ob,
                                 uint32_t hl_nblk, uint32_t sp_g_stride,
                                 uint32_t vw_dt_stride);
extern void apx_hmx_f16_begin(const void *bias);
extern void apx_hmx_f16_accum(const void *act, const void *wt, uint32_t range);
extern void apx_hmx_f16_store(void *out, uint32_t zero);

static inline HVX_Vector hmx_ld128(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 128), 128);
    return v;
}
static inline void hmx_st128(void *p, HVX_Vector v) {
    __builtin_memcpy(__builtin_assume_aligned(p, 128), &v, 128);
}
static inline HVX_Vector hmx_splat(uint32_t u) {
    return Q6_V_vsplat_R((int)u);
}

/* ---- activation pack (fp32 rows -> fp16 spatial-major 128B chunks) ----
 * One unit is one 128B chunk: kt = u >> 4 (32-k tile), p = u & 15
 * (token pair 2p/2p+1).  Each 32-bit lane j holds token 2p at k=32*kt+j in
 * the low halfword and token 2p+1 in the high halfword.  Rows >= tokens are
 * zero-filled. */
void apx_hmx_pack_range(const float *x, unsigned cols, uint8_t *act,
                        unsigned tokens, unsigned x_stride,
                        unsigned unit0, unsigned unit1) {
    const unsigned total = (cols / 32u) * 16u;
    if (unit1 > total) unit1 = total;
    if (unit0 > unit1) return;
    const HVX_Vector zero = Q6_V_vsplat_R(0);
    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned kt = u >> 4;
        const unsigned p = u & 15u;
        const unsigned r0 = p * 2u;
        const unsigned r1 = r0 + 1u;
        const float *p0 = x + (size_t)r0 * x_stride + (size_t)kt * 32u;
        const float *p1 = x + (size_t)r1 * x_stride + (size_t)kt * 32u;
        const HVX_Vector v0 = r0 < tokens ? hmx_ld128(p0) : zero;
        const HVX_Vector v1 = r1 < tokens ? hmx_ld128(p1) : zero;
        const HVX_Vector hf = Q6_Vhf_vcvt_VsfVsf(v0, v1);
        hmx_st128(act + (size_t)kt * 2048u + (size_t)p * 128u, hf);
    }
}

/* Full 32-row halves of 2048 columns have exactly 1024 pack units each.
 * Keep induction in offsets: the final post-step may advance beyond the
 * last source row, so form pointers only for units that are loaded/stored. */
static __attribute__((noinline)) void apx_hmx_pack_full_halves_range(
        const float *x, uint8_t *act, unsigned tokens, unsigned x_stride,
        unsigned unit0, unsigned unit1) {
    const unsigned total = 1024u * (tokens >> 5u);
    if (unit1 > total) unit1 = total;
    if (unit0 >= unit1) return;
    unsigned kt = (unit0 & 1023u) >> 4u;
    unsigned p = unit0 & 15u;
    const size_t half_rows = (size_t)32u * x_stride;
    const size_t row_pair_step = (size_t)2u * x_stride;
    size_t seg_row = (size_t)(unit0 >> 10u) * half_rows + (size_t)kt * 32u;
    size_t seg_dst = (size_t)(unit0 - p) * 128u;
    for (unsigned u = unit0; u < unit1;) {
        const unsigned avail = 16u - p;
        const unsigned rem = unit1 - u;
        const unsigned count = avail < rem ? avail : rem;
        size_t row0 = seg_row + (size_t)p * row_pair_step;
        size_t row1 = row0 + x_stride;
        size_t dst = seg_dst + (size_t)p * 128u;
#pragma clang loop unroll(disable)
        for (unsigned j = 0; j < count; ++j) {
            const HVX_Vector v0 = hmx_ld128(x + row0);
            const HVX_Vector v1 = hmx_ld128(x + row1);
            const HVX_Vector hf = Q6_Vhf_vcvt_VsfVsf(v0, v1);
            hmx_st128(act + dst, hf);
            row0 += row_pair_step;
            row1 += row_pair_step;
            dst += 128u;
        }
        u += count;
        p = 0;
        seg_row += 32u;
        seg_dst += 2048u;
        if (++kt == 64u) {
            kt = 0;
            seg_row += half_rows - 2048u;
        }
    }
}

/* 33..128-token activation pack: two to four spatial-major 32-token halves
 * in consecutive act buffers.  Rows past `tokens` in the last half are zero. */
void apx_hmx_pack_wide_range(const float *x, unsigned cols, uint8_t *act,
                             unsigned act_half_bytes, unsigned tokens,
                             unsigned x_stride, unsigned unit0, unsigned unit1) {
    if (cols == 2048u && (tokens == 64u || tokens == 128u) &&
        act_half_bytes == 131072u && x_stride >= cols &&
        x_stride <= (SIZE_MAX / sizeof(float) - 2048u) / 128u) {
        apx_hmx_pack_full_halves_range(x, act, tokens, x_stride, unit0, unit1);
        return;
    }
    const unsigned kts = cols / 32u;
    const unsigned per = kts * 16u;
    const unsigned halves = apx_hmx_halves(tokens);
    const unsigned total = per * halves;
    if (unit1 > total) unit1 = total;
    if (unit0 > unit1) return;
    const HVX_Vector zero = Q6_V_vsplat_R(0);
    /* Incremental (half, kt, p) counters avoid a division per unit. */
    unsigned half = unit0 / per;
    unsigned uu = unit0 - half * per;
    unsigned kt = uu >> 4;
    unsigned p = uu & 15u;
    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned r0 = half * 32u + p * 2u;
        const unsigned r1 = r0 + 1u;
        const float *hb = x + (size_t)(half * 32u) * x_stride + (size_t)kt * 32u;
        const float *p0 = hb + (size_t)(p * 2u) * x_stride;
        const float *p1 = hb + (size_t)(p * 2u + 1u) * x_stride;
        const HVX_Vector v0 = r0 < tokens ? hmx_ld128(p0) : zero;
        const HVX_Vector v1 = r1 < tokens ? hmx_ld128(p1) : zero;
        const HVX_Vector hf = Q6_Vhf_vcvt_VsfVsf(v0, v1);
        hmx_st128(act + (size_t)half * act_half_bytes +
                  (size_t)kt * 2048u + (size_t)p * 128u, hf);
        if (++p == 16u) {
            p = 0;
            if (++kt == kts) {
                kt = 0;
                ++half;
            }
        }
    }
}

/* ---- layout4 Q4_K/Q6_K group dequant (bit-exact fp16) ---- */
/* Q4_K compact group (640B) -> one 32x32 fp16 spatial-major tile (2048B).
 * Chunk (128B) lane r holds k=2p in the low halfword and k=2p+1 in the
 * high halfword: fp16(sf[r]*q - mn[r]). */
static const _Alignas(128) uint16_t deq_lut_fp16[64] = {
    0x0000, 0, 0x3c00, 0, 0x4000, 0, 0x4200, 0,
    0x4400, 0, 0x4500, 0, 0x4600, 0, 0x4700, 0,
    0x4800, 0, 0x4880, 0, 0x4900, 0, 0x4980, 0,
    0x4a00, 0, 0x4a80, 0, 0x4b00, 0, 0x4b80, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

static __attribute__((noinline)) void hmx_deq_group_q4(const uint8_t *grp, uint8_t *out) {
    HVX_Vector hdr = hmx_ld128(grp);
    HVX_Vector lut = hmx_ld128(deq_lut_fp16);
    HVX_VectorPair sp = Q6_Wsf_vcvt_Vhf(hdr);
    HVX_Vector mn = Q6_V_hi_W(sp);
    HVX_Vector sf_h = Q6_Vh_vshuffe_VhVh(hdr, hdr);
    HVX_Vector mask = hmx_splat(0x0f0f0f0fu);
    for (unsigned j = 0; j < 4u; ++j) {
        HVX_Vector raw = hmx_ld128(grp + 128u + j * 128u);
        HVX_Vector vlo = Q6_V_vand_VV(raw, mask);
        HVX_Vector vhi = Q6_Vub_vlsr_VubR(raw, 4);
        HVX_Vector idxA = Q6_Vh_vshuffe_VhVh(vhi, vlo);
        HVX_Vector idxB = Q6_Vh_vshuffo_VhVh(vhi, vlo);
        HVX_VectorPair pa = Q6_Wh_vlut16_VbVhR(idxA, lut, 0);
        HVX_VectorPair pb = Q6_Wh_vlut16_VbVhR(idxB, lut, 0);
        HVX_Vector q[4];
        q[0] = Q6_V_lo_W(pa);
        q[1] = Q6_V_hi_W(pa);
        q[2] = Q6_V_lo_W(pb);
        q[3] = Q6_V_hi_W(pb);
        for (unsigned tt = 0; tt < 4u; ++tt) {
            HVX_VectorPair mp = Q6_Wqf32_vmpy_VhfVhf(sf_h, q[tt]);
            HVX_Vector v0 = Q6_Vqf32_vsub_Vqf32Vsf(Q6_V_lo_W(mp), mn);
            HVX_Vector v1 = Q6_Vqf32_vsub_Vqf32Vsf(Q6_V_hi_W(mp), mn);
            HVX_Vector hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v1, v0));
            hmx_st128(out + (4u * j + tt) * 128u, hf);
        }
    }
}

/* Q6_K compact group (896B) -> one 32x32 fp16 spatial-major tile (2048B). */
static __attribute__((noinline)) void hmx_deq_group_q6(const uint8_t *grp,
                                                       uint8_t *out) {
    HVX_Vector hdr = hmx_ld128(grp);
    HVX_VectorPair sp = Q6_Wsf_vcvt_Vhf(hdr);
    HVX_Vector sfh[2];
    sfh[0] = Q6_V_lo_W(sp);
    sfh[1] = Q6_V_hi_W(sp);
    HVX_Vector mask4 = hmx_splat(0xfu);
    HVX_Vector maskff0 = hmx_splat(0xff0u);
    HVX_Vector mask30 = hmx_splat(0x30u);
    HVX_Vector k32 = hmx_splat(32u);
    for (unsigned h = 0; h < 2u; ++h) {
        const uint8_t *base = grp + 128u + h * 384u;
        HVX_Vector l0 = hmx_ld128(base);
        HVX_Vector l1 = hmx_ld128(base + 128u);
        HVX_Vector hv = hmx_ld128(base + 256u);
        for (unsigned cj = 0; cj < 2u; ++cj) {
            HVX_Vector lw = cj ? l1 : l0;
            HVX_Vector hb = cj ? Q6_Vuw_vlsr_VuwR(hv, 16) : hv;
            HVX_Vector be = hb;
            HVX_Vector bo = Q6_Vuw_vlsr_VuwR(hb, 8);
            HVX_Vector be4 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(be, 4), maskff0);
            HVX_Vector bo4 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(bo, 4), maskff0);
            for (unsigned tt = 0; tt < 4u; ++tt) {
                HVX_Vector x = tt ? Q6_Vuw_vlsr_VuwR(lw, (int)(8u * tt)) : lw;
                HVX_Vector low0 = Q6_V_vand_VV(x, mask4);
                HVX_Vector low1 =
                    Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x, 4), mask4);
                HVX_Vector hi0 =
                    Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(be4, (int)(2u * tt)), mask30);
                HVX_Vector hi1 =
                    Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(bo4, (int)(2u * tt)), mask30);
                HVX_Vector u0 = Q6_V_vor_VV(low0, hi0);
                HVX_Vector u1 = Q6_V_vor_VV(low1, hi1);
                HVX_Vector s0 = Q6_Vw_vsub_VwVw(u0, k32);
                HVX_Vector s1 = Q6_Vw_vsub_VwVw(u1, k32);
                HVX_Vector f0 = Q6_Vsf_equals_Vw(s0);
                HVX_Vector f1 = Q6_Vsf_equals_Vw(s1);
                HVX_Vector v0 = Q6_Vqf32_vmpy_VsfVsf(sfh[h], f0);
                HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(sfh[h], f1);
                HVX_Vector hf =
                    Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v1, v0));
                hmx_st128(out + (8u * h + 4u * cj + tt) * 128u, hf);
            }
        }
    }
}

void apx_hmx_deq_range(const uint8_t *src, uint8_t *dst, unsigned type,
                       unsigned begin, unsigned end) {
    if (type == APX_Q4_K) {
        for (unsigned u = begin; u < end; ++u)
            hmx_deq_group_q4(src + (size_t)u * APX_TILE_Q4_GROUP_BYTES,
                             dst + (size_t)u * 2048u);
    } else {
        for (unsigned u = begin; u < end; ++u)
            hmx_deq_group_q6(src + (size_t)u * APX_TILE_Q6_GROUP_BYTES,
                             dst + (size_t)u * 2048u);
    }
}

/* ---- fp16 spatial-major HMX output -> fp32 row-major output ----
 * The output buffer holds one 32-token half for <=32 tokens and two to four
 * adjacent halves (half0 tiles, half1 tiles, ...) for 33..128 tokens.  One
 * unit is one 128B chunk within a 2048B output col-tile: tile = u >> 4,
 * p = u & 15. */
void apx_hmx_out_range(float *out, unsigned out_stride, const uint8_t *out_vtcm,
                       unsigned rows, unsigned tokens,
                       unsigned unit0, unsigned unit1) {
    const unsigned ncol = rows / 32u;
    if (tokens <= 32u) {
        /* Single-half layout: original per-unit mapping. */
        const unsigned total1 = ncol * 16u;
        if (unit1 > total1) unit1 = total1;
        if (unit0 > unit1) return;
        for (unsigned u = unit0; u < unit1; ++u) {
            const unsigned ct = u >> 4;
            const unsigned p = u & 15u;
            const unsigned m0 = p * 2u;
            const unsigned m1 = m0 + 1u;
            if (m0 >= tokens) continue;
            HVX_Vector hf = hmx_ld128(out_vtcm + (size_t)ct * 2048u +
                                      (size_t)p * 128u);
            HVX_VectorPair sp = Q6_Wsf_vcvt_Vhf(hf);
            HVX_Vector f0 = Q6_V_lo_W(sp);
            HVX_Vector f1 = Q6_V_hi_W(sp);
            hmx_st128(out + (size_t)m0 * out_stride + (size_t)ct * 32u, f0);
            if (m1 < tokens)
                hmx_st128(out + (size_t)m1 * out_stride + (size_t)ct * 32u, f1);
        }
        return;
    }
    const unsigned half_tiles = ncol;
    const unsigned halves = apx_hmx_halves(tokens);
    const unsigned total = half_tiles * 16u * halves;
    if (unit1 > total) unit1 = total;
    if (unit0 > unit1) return;
    /* Output tiles are only ever 32 rows wide and half portions beyond the
     * token count are skipped, so units past the active halves do nothing. */
    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned tile = u >> 4;
        const unsigned p = u & 15u;
        const unsigned half = tile / half_tiles;
        const unsigned ct = tile - half * half_tiles;
        const unsigned m0 = half * 32u + p * 2u;
        const unsigned m1 = m0 + 1u;
        if (m0 >= tokens) continue;
        HVX_Vector hf = hmx_ld128(out_vtcm + (size_t)tile * 2048u +
                                  (size_t)p * 128u);
        HVX_VectorPair sp = Q6_Wsf_vcvt_Vhf(hf);
        HVX_Vector f0 = Q6_V_lo_W(sp);
        HVX_Vector f1 = Q6_V_hi_W(sp);
        hmx_st128(out + (size_t)m0 * out_stride + (size_t)ct * 32u, f0);
        if (m1 < tokens)
            hmx_st128(out + (size_t)m1 * out_stride + (size_t)ct * 32u, f1);
    }
}

void apx_hmx_write_bias(void *vtcm_base) {
    volatile uint32_t *w = (volatile uint32_t *)vtcm_base;
    for (unsigned i = 0; i < 64u; ++i)
        w[i] = (i < 32u) ? 0x00003c00u : 0u;
}

/* ---- VTCM plan entry point ---- */
int apx_hmx_plan(unsigned cols, unsigned rows, unsigned type, size_t vtcm_cap,
                 unsigned tokens, struct apx_hmx_plan *p) {
    return apx_hmx_plan_compute(cols, rows, type, vtcm_cap, tokens, p);
}

/* ---- UDMA helpers (independent implementation) ---- */
struct apx_hmx_dma_desc {
    void *next;
    uint32_t flags;
    void *src;
    void *dst;
} __attribute__((aligned(128)));
static struct apx_hmx_dma_desc g_hmx_dma __attribute__((aligned(128)));
static struct apx_hmx_dma_desc g_hmx_dma_pair[2] __attribute__((aligned(128)));

int apx_hmx_dma_start(void *dst, const void *src, unsigned bytes) {
    if (!bytes || bytes > 0xffffffu || !dst || !src) return -1;
    g_hmx_dma.next = NULL;
    g_hmx_dma.flags = (bytes & 0xffffffu) | (1u << 28) | (1u << 29);
    g_hmx_dma.src = (void *)(uintptr_t)src;
    g_hmx_dma.dst = dst;
    __asm__ volatile("dccleana(%0)\n\tsyncht\n\t" :: "r"(&g_hmx_dma) : "memory");
    __asm__ volatile("" ::: "memory");
    Q6_dmstart_A((void *)(uintptr_t)&g_hmx_dma);
    __asm__ volatile("" ::: "memory");
    return 0;
}

int apx_hmx_dma_start_pair(void *dst0, const void *src0, unsigned bytes0,
                           void *dst1, const void *src1, unsigned bytes1) {
    if (!bytes0 || bytes0 > 0xffffffu || !dst0 || !src0 ||
        !bytes1 || bytes1 > 0xffffffu || !dst1 || !src1)
        return -1;
    g_hmx_dma_pair[0].next = &g_hmx_dma_pair[1];
    g_hmx_dma_pair[0].flags = (bytes0 & 0xffffffu) | (1u << 28) | (1u << 29);
    g_hmx_dma_pair[0].src = (void *)(uintptr_t)src0;
    g_hmx_dma_pair[0].dst = dst0;
    g_hmx_dma_pair[1].next = NULL;
    g_hmx_dma_pair[1].flags = (bytes1 & 0xffffffu) | (1u << 28) | (1u << 29);
    g_hmx_dma_pair[1].src = (void *)(uintptr_t)src1;
    g_hmx_dma_pair[1].dst = dst1;
    __asm__ volatile("dccleana(%0)\n\tdccleana(%1)\n\tsyncht\n\t"
                     :: "r"(&g_hmx_dma_pair[0]), "r"(&g_hmx_dma_pair[1]) : "memory");
    __asm__ volatile("" ::: "memory");
    Q6_dmstart_A((void *)(uintptr_t)&g_hmx_dma_pair[0]);
    __asm__ volatile("" ::: "memory");
    return 0;
}

uint32_t apx_hmx_dma_wait(void) {
    const uint32_t st = (uint32_t)Q6_R_dmwait();
    __asm__ volatile("" ::: "memory");
    return st;
}

/* ---- persistent HMX worker thread ---- */
#define APX_HMX_STACK (32u * 1024u)
static _Alignas(128) uint8_t g_hmx_stack[APX_HMX_STACK];

struct apx_hmx_job {
    int is_w8a8;
    const uint8_t *act;
    const uint8_t *wbuf;
    const uint8_t *bias;
    uint8_t *out;
    uint32_t k_tiles;
    uint32_t c0;
    uint32_t ncols;
    uint32_t halves;
    uint32_t act_half_bytes;
    uint32_t out_half_bytes;
    const struct apx_hmx_w8a8_plan *w8p;
    const struct apx_hmx_gqa_plan *gplan;
    const struct apx_hmx_flash_plan *fplan;
    const struct apx_hmx_flash_wave *fwave;
    const struct apx_hmx_flash_wave *fwave2;
    uint32_t pair0;
    uint32_t npairs_chunk;
    uint32_t gkh;
};

struct apx_hmx_worker {
    qurt_thread_t tid;
    qurt_sem_t go;
    qurt_sem_t done;
    volatile int stop;
    int started;
    unsigned int ctx;
    uint8_t *base;
    int lockrc;
    int unlockrc;
    int joinrc;
    struct apx_hmx_job job;
    uint32_t host_gen;
    _Alignas(128) uint32_t go_gen;
    _Alignas(128) uint32_t done_gen;
    _Alignas(128) uint32_t sleeping;
};
static struct apx_hmx_worker g_hmx;

static inline void hmx_signal_go(void) {
    __atomic_store_n(&g_hmx.go_gen, ++g_hmx.host_gen, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_hmx.sleeping, __ATOMIC_SEQ_CST))
        qurt_sem_up(&g_hmx.go);
}

static void hmx_run_tiles(const uint8_t *act, uint8_t *out,
                          const uint8_t *wbuf, uint32_t c0, uint32_t ncols,
                          uint32_t k_tiles, const uint8_t *bias) {
    const uint64_t col_bytes = (uint64_t)k_tiles * 2048u;
    for (uint32_t lc = 0; lc < ncols; ++lc) {
        const uint8_t *wp = wbuf + (uint64_t)lc * col_bytes;
        uint8_t *op = out + (uint64_t)(c0 + lc) * 2048u;
        if (k_tiles <= 32u) {
            apx_hmx_f16_tile(act, 2048u * k_tiles - 1u, wp, op, bias, 0u);
        } else {
            apx_hmx_f16_begin(bias);
            uint32_t nt = k_tiles;
            const uint8_t *ap = act;
            const uint8_t *wq = wp;
            while (nt) {
                const uint32_t cc = nt > 32u ? 32u : nt;
                apx_hmx_f16_accum(ap, wq, 2048u * cc - 1u);
                ap += (uint64_t)cc * 2048u;
                wq += (uint64_t)cc * 2048u;
                nt -= cc;
            }
            apx_hmx_f16_store(op, 0u);
        }
    }
}

static void hmx_do_job(struct apx_hmx_worker *w) {
    const struct apx_hmx_job *j = &w->job;
    if (j->is_w8a8 == 1) {
        apx_hmx_w8a8_run_chunk(j->act, j->wbuf, j->bias, j->out,
                               j->w8p, j->pair0, j->npairs_chunk);
        __asm__ volatile("syncht" ::: "memory");
        return;
    }
    const uint8_t *bias = w->base + APX_HMX_OFF_BIAS;
    if (j->is_w8a8 == 2) {
        const struct apx_hmx_gqa_plan *gp = j->gplan;
        uint8_t *vt = j->out;
        const unsigned hk = gp->hk, nh = gp->nh, group = gp->group, nblk = gp->nblk;
        const unsigned kh0 = (j->gkh < hk) ? j->gkh : 0u;
        const unsigned kh1 = (j->gkh < hk) ? (j->gkh + 1u) : hk;
        apx_hmx_f16_load_bias(bias);
        for (unsigned kh = kh0; kh < kh1; ++kh) {
            const uint8_t *kw = vt + gp->k_off + (size_t)kh * nblk * 4u * 2048u;
            for (unsigned half = 0; half < nh; ++half) {
                unsigned vis_end = gp->pos0 + (half + 1u) * 32u;
                if (vis_end > gp->maxvis) vis_end = gp->maxvis;
                const unsigned vis_nblk = (vis_end + 31u) / 32u;
                const uint8_t *qa = vt + gp->q_off + (size_t)(kh * nh + half) * group * 8192u;
                uint8_t *sp = vt + gp->sp_off + (size_t)(kh * nh + half) * group * nblk * 2048u;
                for (unsigned g = 0; g < group; ++g) {
                    const uint8_t *qa_g = qa + (size_t)g * 8192u;
                    uint8_t *sp_g = sp + (size_t)g * nblk * 2048u;
                    if (vis_nblk)
                        apx_hmx_f16_qk_row(qa_g, kw, sp_g, vis_nblk);
                }
            }
        }
        __asm__ volatile("syncht" ::: "memory");
        return;
    }
    if (j->is_w8a8 == 3) {
        const struct apx_hmx_gqa_plan *gp = j->gplan;
        uint8_t *vt = j->out;
        const unsigned hk = gp->hk, nh = gp->nh, group = gp->group, nblk = gp->nblk;
        const unsigned kh0 = (j->gkh < hk) ? j->gkh : 0u;
        const unsigned kh1 = (j->gkh < hk) ? (j->gkh + 1u) : hk;
        apx_hmx_f16_load_bias(bias);
        for (unsigned kh = kh0; kh < kh1; ++kh) {
            const uint8_t *vw = vt + gp->v_off + (size_t)kh * 4u * nblk * 2048u;
            for (unsigned half = 0; half < nh; ++half) {
                unsigned vis_end = gp->pos0 + (half + 1u) * 32u;
                if (vis_end > gp->maxvis) vis_end = gp->maxvis;
                const unsigned vis_nblk = (vis_end + 31u) / 32u;
                const uint8_t *sp = vt + gp->sp_off + (size_t)(kh * nh + half) * group * nblk * 2048u;
                uint8_t *ob = vt + gp->o_off + (size_t)(kh * nh + half) * group * 4u * 2048u;
                for (unsigned g = 0; g < group; ++g) {
                    const uint8_t *sp_g = sp + (size_t)g * nblk * 2048u;
                    for (unsigned dt = 0; dt < 4u; ++dt) {
                        apx_hmx_f16_tile_nobias(sp_g, 2048u * vis_nblk - 1u,
                                                vw + (size_t)dt * nblk * 2048u,
                                                ob + (size_t)(g * 4u + dt) * 2048u);
                    }
                }
            }
        }
        __asm__ volatile("syncht" ::: "memory");
        return;
    }
    if (j->is_w8a8 == 4 || j->is_w8a8 == 5 || j->is_w8a8 == 8) {
        const struct apx_hmx_flash_plan *fp = j->fplan;
        uint8_t *vt = j->out;
        const unsigned nh = fp->nh, bnblk = fp->b_nblk;
        apx_hmx_f16_load_bias(bias);
        if (j->is_w8a8 == 5 || j->is_w8a8 == 8) {
            const struct apx_hmx_flash_wave *fw = j->fwave;
            const unsigned kh = fw->kh;
            const uint8_t *vw = vt + fp->v_off + (size_t)kh * 4u * bnblk * 2048u;
            for (unsigned hl = 0; hl < fw->nh_w; ++hl) {
                const unsigned half = fw->h0 + hl;
                unsigned vis_end = fp->pos0 + (half + 1u) * 32u;
                if (vis_end > fp->maxvis) vis_end = fp->maxvis;
                if (vis_end <= fw->k0) continue;
                unsigned hl_nblk = (vis_end - fw->k0 + 31u) >> 5u;
                if (hl_nblk > fw->wave_nblk) hl_nblk = fw->wave_nblk;
                const uint8_t *sp = vt + fp->sp_off[fw->buf] + (size_t)hl * 8u * bnblk * 2048u;
                uint8_t *ob = vt + fw->o_off + (size_t)hl * 8u * 4u * 2048u;
                const uint32_t stride_g = bnblk * 2048u;
                if (hl_nblk <= 32u)
                    apx_hmx_f16_pv_half1(sp, vw, ob, hl_nblk, stride_g, stride_g);
                else
                    apx_hmx_f16_pv_half2(sp, vw, ob, hl_nblk, stride_g, stride_g);
            }
        }
        const struct apx_hmx_flash_wave *fw_qk =
            (j->is_w8a8 == 4) ? j->fwave : ((j->is_w8a8 == 8) ? j->fwave2 : NULL);
        if (fw_qk) {
            const unsigned kh = fw_qk->kh;
            const uint8_t *kw = vt + fp->k_off + (size_t)kh * bnblk * 4u * 2048u;
            for (unsigned hl = 0; hl < fw_qk->nh_w; ++hl) {
                const unsigned half = fw_qk->h0 + hl;
                unsigned vis_end = fp->pos0 + (half + 1u) * 32u;
                if (vis_end > fp->maxvis) vis_end = fp->maxvis;
                if (vis_end <= fw_qk->k0) continue;
                unsigned hl_nblk = (vis_end - fw_qk->k0 + 31u) >> 5u;
                if (hl_nblk > fw_qk->wave_nblk) hl_nblk = fw_qk->wave_nblk;
                if (!hl_nblk) continue;
                const uint8_t *qa = vt + fp->q_off + (size_t)(kh * nh + half) * 8u * 8192u;
                uint8_t *sp = vt + fp->sp_off[fw_qk->buf] + (size_t)hl * 8u * bnblk * 2048u;
                apx_hmx_f16_qk_half(qa, kw, sp, hl_nblk, bnblk * 2048u);
            }
        }
        __asm__ volatile("syncht" ::: "memory");
        return;
    }
    if (j->is_w8a8 == 6) {
        const struct apx_hmx_flash_plan *fp = j->fplan;
        uint8_t *vt = j->out;
        const unsigned k_nblk = j->gkh, bnblk = fp->b_nblk;
        apx_hmx_f16_load_bias(bias);
        if (k_nblk) {
            for (unsigned kh = 0; kh < 2u; ++kh) {
                const uint8_t *qa = vt + fp->q_off + (size_t)kh * 8192u;
                const uint8_t *kw = vt + fp->k_off + (size_t)kh * bnblk * 4u * 2048u;
                uint8_t *sp = vt + fp->sp_off[0] + (size_t)kh * bnblk * 2048u;
                apx_hmx_f16_qk_row(qa, kw, sp, k_nblk);
            }
        }
        __asm__ volatile("syncht" ::: "memory");
        return;
    }
    if (j->is_w8a8 == 7) {
        const struct apx_hmx_flash_plan *fp = j->fplan;
        uint8_t *vt = j->out;
        const unsigned k_nblk = j->gkh, bnblk = fp->b_nblk;
        apx_hmx_f16_load_bias(bias);
        for (unsigned kh = 0; kh < 2u; ++kh) {
            const uint8_t *sp = vt + fp->sp_off[0] + (size_t)kh * bnblk * 2048u;
            const uint8_t *vw = vt + fp->v_off + (size_t)kh * 4u * bnblk * 2048u;
            uint8_t *ob = vt + fp->o_off[0] + (size_t)kh * 4u * 2048u;
            for (unsigned dt = 0; dt < 4u; ++dt)
                apx_hmx_f16_tile_nobias(sp, 2048u * k_nblk - 1u,
                                        vw + (size_t)dt * bnblk * 2048u,
                                        ob + (size_t)dt * 2048u);
        }
        __asm__ volatile("syncht" ::: "memory");
        return;
    }
    if (j->halves <= 1u) {
        hmx_run_tiles(j->act, j->out, j->wbuf, j->c0, j->ncols, j->k_tiles,
                      bias);
    } else {
        for (uint32_t h = 0; h < j->halves; ++h) {
            const uint8_t *act = j->act + (size_t)h * j->act_half_bytes;
            uint8_t *out = j->out + (size_t)h * j->out_half_bytes;
            hmx_run_tiles(act, out, j->wbuf, j->c0, j->ncols, j->k_tiles,
                          bias);
        }
    }
    __asm__ volatile("syncht" ::: "memory");
}

static void hmx_worker_main(void *arg) {
    (void)arg;
    struct apx_hmx_worker *w = &g_hmx;
    w->lockrc = HAP_compute_res_hmx_lock(w->ctx);
    w->unlockrc = -999;
    qurt_sem_up(&w->done);
    if (w->lockrc != 0) {
        qurt_sem_down(&w->go);
        return;
    }
    uint32_t seen = 0u;
    for (;;) {
        uint32_t g = 0u;
        int got = 0;
        for (unsigned s = 0; s < 1024u; ++s) {
            g = __atomic_load_n(&w->go_gen, __ATOMIC_ACQUIRE);
            if (g != seen) { got = 1; break; }
            __asm__ volatile("pause(#16)" ::: "memory");
        }
        if (!got) {
            __atomic_store_n(&w->sleeping, 1u, __ATOMIC_SEQ_CST);
            while ((g = __atomic_load_n(&w->go_gen, __ATOMIC_SEQ_CST)) == seen) {
                qurt_sem_down(&w->go);
                __atomic_store_n(&w->sleeping, 1u, __ATOMIC_SEQ_CST);
            }
            __atomic_store_n(&w->sleeping, 0u, __ATOMIC_RELEASE);
        }
        seen = g;
        if (w->stop) break;
        hmx_do_job(w);
        __atomic_store_n(&w->done_gen, seen, __ATOMIC_RELEASE);
    }
    w->unlockrc = HAP_compute_res_hmx_unlock(w->ctx);
}

int apx_hmx_worker_started(void) { return g_hmx.started; }

int apx_hmx_worker_start(void *vtcm_base) {
    if (g_hmx.started) return 0;
    if (!vtcm_base) return -1;
    g_hmx.tid = 0;
    g_hmx.stop = 0;
    g_hmx.started = 0;
    g_hmx.ctx = apx_platform_compute_ctx();
    g_hmx.base = (uint8_t *)vtcm_base;
    g_hmx.lockrc = -999;
    g_hmx.unlockrc = -999;
    g_hmx.joinrc = -999;
    g_hmx.host_gen = 0u;
    g_hmx.go_gen = 0u;
    g_hmx.done_gen = 0u;
    g_hmx.sleeping = 0u;
    qurt_sem_init_val(&g_hmx.go, 0);
    qurt_sem_init_val(&g_hmx.done, 0);
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_name(&attr, "apx_hmx");
    const int priority = qurt_thread_get_priority(qurt_thread_get_id());
    if (priority >= 1 && priority <= 254)
        qurt_thread_attr_set_priority(&attr, (unsigned short)priority);
    qurt_thread_attr_set_detachstate(&attr,
                                     QURT_THREAD_ATTR_CREATE_JOINABLE);
    qurt_thread_attr_set_stack_addr(&attr, g_hmx_stack);
    qurt_thread_attr_set_stack_size(&attr, APX_HMX_STACK);
    if (qurt_thread_create(&g_hmx.tid, &attr, hmx_worker_main, NULL)) {
        qurt_sem_destroy(&g_hmx.go);
        qurt_sem_destroy(&g_hmx.done);
        g_hmx.ctx = 0;
        return -1;
    }
    g_hmx.started = 1;
    qurt_sem_down(&g_hmx.done);
    if (g_hmx.lockrc != 0) {
        g_hmx.stop = 1;
        qurt_sem_up(&g_hmx.go);
        int st = 0;
        g_hmx.joinrc = qurt_thread_join(g_hmx.tid, &st);
        qurt_sem_destroy(&g_hmx.go);
        qurt_sem_destroy(&g_hmx.done);
        g_hmx.started = 0;
        g_hmx.ctx = 0;
        return -2;
    }
    return 0;
}

int apx_hmx_worker_stop(void) {
    if (!g_hmx.started) return 0;
    g_hmx.stop = 1;
    hmx_signal_go();
    int st = 0;
    g_hmx.joinrc = qurt_thread_join(g_hmx.tid, &st);
    qurt_sem_destroy(&g_hmx.go);
    qurt_sem_destroy(&g_hmx.done);
    g_hmx.started = 0;
    g_hmx.ctx = 0;
    int rc = g_hmx.joinrc ? g_hmx.joinrc : (st ? st : 0);
    if (g_hmx.unlockrc != 0 && rc == 0) rc = g_hmx.unlockrc;
    return rc;
}

int apx_hmx_submit(const uint8_t *act, const uint8_t *wbuf, void *out,
                   unsigned k_tiles, unsigned c0, unsigned ncols,
                   unsigned halves, unsigned act_half_bytes,
                   unsigned out_half_bytes) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 0;
    g_hmx.job.act = act;
    g_hmx.job.wbuf = wbuf;
    g_hmx.job.out = (uint8_t *)out;
    g_hmx.job.k_tiles = k_tiles;
    g_hmx.job.c0 = c0;
    g_hmx.job.ncols = ncols;
    g_hmx.job.halves = halves;
    g_hmx.job.act_half_bytes = act_half_bytes;
    g_hmx.job.out_half_bytes = out_half_bytes;
    hmx_signal_go();
    return 0;
}

int apx_hmx_w8a8_submit(const uint8_t *act_vtcm, const uint8_t *wbuf,
                        const uint8_t *bias_vtcm, uint8_t *out_vtcm,
                        const struct apx_hmx_w8a8_plan *p,
                        unsigned pair0, unsigned npairs_chunk) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 1;
    g_hmx.job.act = act_vtcm;
    g_hmx.job.wbuf = wbuf;
    g_hmx.job.bias = bias_vtcm;
    g_hmx.job.out = out_vtcm;
    g_hmx.job.w8p = p;
    g_hmx.job.pair0 = pair0;
    g_hmx.job.npairs_chunk = npairs_chunk;
    hmx_signal_go();
    return 0;
}

int apx_hmx_gqa_submit_qk_all(uint8_t *vt, const struct apx_hmx_gqa_plan *gp) {
    return apx_hmx_gqa_submit_qk_kh(vt, gp, 0xffffffffu);
}

int apx_hmx_gqa_submit_pv_all(uint8_t *vt, const struct apx_hmx_gqa_plan *gp) {
    return apx_hmx_gqa_submit_pv_kh(vt, gp, 0xffffffffu);
}

int apx_hmx_gqa_submit_qk_kh(uint8_t *vt, const struct apx_hmx_gqa_plan *gp, unsigned kh) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 2;
    g_hmx.job.out = vt;
    g_hmx.job.gplan = gp;
    g_hmx.job.gkh = kh;
    hmx_signal_go();
    return 0;
}

int apx_hmx_gqa_submit_pv_kh(uint8_t *vt, const struct apx_hmx_gqa_plan *gp, unsigned kh) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 3;
    g_hmx.job.out = vt;
    g_hmx.job.gplan = gp;
    g_hmx.job.gkh = kh;
    hmx_signal_go();
    return 0;
}

int apx_hmx_flash_submit_qk(uint8_t *vt, const struct apx_hmx_flash_plan *fp,
                            const struct apx_hmx_flash_wave *fw) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 4;
    g_hmx.job.out = vt;
    g_hmx.job.fplan = fp;
    g_hmx.job.fwave = fw;
    hmx_signal_go();
    return 0;
}

int apx_hmx_flash_submit_pv(uint8_t *vt, const struct apx_hmx_flash_plan *fp,
                            const struct apx_hmx_flash_wave *fw) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 5;
    g_hmx.job.out = vt;
    g_hmx.job.fplan = fp;
    g_hmx.job.fwave = fw;
    g_hmx.job.fwave2 = NULL;
    hmx_signal_go();
    return 0;
}

int apx_hmx_flash_submit_pv_qk(uint8_t *vt, const struct apx_hmx_flash_plan *fp,
                               const struct apx_hmx_flash_wave *fw_pv,
                               const struct apx_hmx_flash_wave *fw_qk) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 8;
    g_hmx.job.out = vt;
    g_hmx.job.fplan = fp;
    g_hmx.job.fwave = fw_pv;
    g_hmx.job.fwave2 = fw_qk;
    hmx_signal_go();
    return 0;
}

int apx_hmx_flash_dec_submit_qk(uint8_t *vt, const struct apx_hmx_flash_plan *fp,
                                unsigned k_nblk) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 6;
    g_hmx.job.out = vt;
    g_hmx.job.fplan = fp;
    g_hmx.job.gkh = k_nblk;
    hmx_signal_go();
    return 0;
}

int apx_hmx_flash_dec_submit_pv(uint8_t *vt, const struct apx_hmx_flash_plan *fp,
                                unsigned k_nblk) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 7;
    g_hmx.job.out = vt;
    g_hmx.job.fplan = fp;
    g_hmx.job.gkh = k_nblk;
    hmx_signal_go();
    return 0;
}

int apx_hmx_wait(void) {
    if (!g_hmx.started) return -1;
    const uint32_t want = g_hmx.host_gen;
    while (__atomic_load_n(&g_hmx.done_gen, __ATOMIC_ACQUIRE) != want) {
        __asm__ volatile("pause(#16)" ::: "memory");
    }
    return 0;
}
/* ==== HMX tiled causal GQA ====
 * Q: [kh][half][g][kt(4)][2048] (head stride 8192)
 * K^T weights: [kh][ct(nblk)][dt(4)][2048]
 * V weights:   [kh][dt(4)][kt(nblk)][2048]
 * SP scores/P: [g][kt(nblk)][2048] (reused per (kh,half))
 * O output:    [g][dt(4)][2048] (reused per (kh,half))
 */
typedef uint32_t hmg_u32v __attribute__((vector_size(128)));
static inline HVX_Vector hmg_load(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 128), 128);
    return v;
}
static inline void hmg_store(void *p, HVX_Vector v) {
    __builtin_memcpy(__builtin_assume_aligned(p, 128), &v, 128);
}
static inline void hmg_l2fetch(const void *p, uint32_t width, uint32_t stride, uint32_t height) {
    const uint64_t ctrl = Q6_P_combine_RR((int)stride, Q6_R_combine_RlRl((int)width, (int)height));
    Q6_l2fetch_AP((void *)(uintptr_t)p, ctrl);
}
static inline HVX_Vector hmg_splatf(float f) {
    int32_t bits; __builtin_memcpy(&bits, &f, 4);
    return Q6_V_vsplat_R((int)bits);
}
static inline HVX_Vector hmg_sf_add(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_vadd_VsfVsf(a, b);
}
static inline HVX_Vector hmg_sf_sub(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_vsub_VsfVsf(a, b);
}
static inline HVX_Vector hmg_sf_mul(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_vmpy_VsfVsf(a, b);
}
static inline HVX_Vector hmg_exp_poly(HVX_Vector r) {
    HVX_Vector p = Q6_V_vsplat_R((int)0x3ab60b61u);
    p = hmg_sf_add(hmg_sf_mul(p, r), Q6_V_vsplat_R((int)0x3c088889u));
    p = hmg_sf_add(hmg_sf_mul(p, r), Q6_V_vsplat_R((int)0x3d2aaaabu));
    p = hmg_sf_add(hmg_sf_mul(p, r), Q6_V_vsplat_R((int)0x3e2aaaabu));
    p = hmg_sf_add(hmg_sf_mul(p, r), Q6_V_vsplat_R((int)0x3f000000u));
    p = hmg_sf_add(hmg_sf_mul(p, r), Q6_V_vsplat_R((int)0x3f800000u));
    p = hmg_sf_add(hmg_sf_mul(p, r), Q6_V_vsplat_R((int)0x3f800000u));
    return p;
}
static void hmg_tr32(HVX_Vector v[32]) {
    HVX_Vector t[32];
#define HMG_TR32_STAGE(D) do { \
        for (unsigned g = 0; g < 32u; g += 2u * (D)) { \
            for (unsigned i = 0; i < (D); i++) { \
                const HVX_VectorPair pr = \
                    Q6_W_vdeal_VVR(v[g + i + (D)], v[g + i], 4u * (D)); \
                t[g + i] = Q6_V_lo_W(pr); \
                t[g + i + (D)] = Q6_V_hi_W(pr); \
            } \
        } \
        for (unsigned i = 0; i < 32u; i++) v[i] = t[i]; \
    } while (0)
    HMG_TR32_STAGE(16u);
    HMG_TR32_STAGE(8u);
    HMG_TR32_STAGE(4u);
    HMG_TR32_STAGE(2u);
    HMG_TR32_STAGE(1u);
#undef HMG_TR32_STAGE
}
static _Alignas(128) const int32_t hmg_lane_id[32] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
static inline float hmg_lane0_f(HVX_Vector v) {
    const int32_t bits = Q6_R_vextract_VR(v, 0);
    float f; __builtin_memcpy(&f, &bits, 4); return f;
}
static inline HVX_Vector hmg_exp_w(HVX_Vector s, HVX_Vector max_sf,
                                   HVX_Vector scale_sf, HVX_Vector log2e_sf,
                                   HVX_Vector magic_sf, HVX_Vector hi_sf,
                                   HVX_Vector lo_sf, HVX_Vector neg80_sf,
                                   HVX_Vector bias127) {
    const HVX_Vector d = Q6_Vsf_vfmax_VsfVsf(
        hmg_sf_mul(hmg_sf_sub(s, max_sf), scale_sf), neg80_sf);
    const HVX_Vector y = hmg_sf_mul(d, log2e_sf);
    const HVX_Vector z = hmg_sf_add(y, magic_sf);
    const HVX_Vector nf = hmg_sf_sub(z, magic_sf);
    HVX_Vector r = hmg_sf_sub(d, hmg_sf_mul(nf, hi_sf));
    r = hmg_sf_sub(r, hmg_sf_mul(nf, lo_sf));
    const HVX_Vector p = hmg_exp_poly(r);
    const HVX_Vector sbs = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(z, bias127), 23);
    return hmg_sf_mul(p, sbs);
}
static inline float hmg_rcp_f(float s) {
    if (!(s > 0.0f)) return 0.0f;
    uint32_t bits;
    __builtin_memcpy(&bits, &s, 4);
    bits = 0x7ef311c3u - bits;
    float y;
    __builtin_memcpy(&y, &bits, 4);
    y = y * (2.0f - s * y);
    y = y * (2.0f - s * y);
    y = y * (2.0f - s * y);
    return y;
}
static __attribute__((noinline)) void hmg_prep_k(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                       const uint16_t *k, unsigned kh, unsigned ct) {
    const unsigned nblk = p->nblk, hk = p->hk;
    const uint8_t *kb = (const uint8_t *)(k + (size_t)kh * 128u);
    const unsigned kv_stride = hk * 128u;
    uint8_t *kd = vt + p->k_off + (size_t)(kh * nblk + ct) * 4u * 2048u;
    for (unsigned h = 0; h < 2u; h++) {
        HVX_Vector v[32];
        for (unsigned j = 0; j < 32u; j++) {
            const unsigned pos = ct * 32u + j;
            if (pos < p->maxvis) {
                v[j] = hmg_load(kb + (size_t)pos * kv_stride * 2u + h * 128u);
            } else {
                v[j] = Q6_V_vzero();
            }
        }
        hmg_tr32(v);
        for (unsigned j = 0; j < 32u; j++) {
            const unsigned dt = h * 2u + (j >> 4);
            const unsigned c = j & 15u;
            hmg_store(kd + (size_t)dt * 2048u + (size_t)c * 128u, v[j]);
        }
    }
}
static __attribute__((noinline)) void hmg_prep_v(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                       const uint16_t *v, unsigned kh, unsigned kt) {
    const unsigned nblk = p->nblk, hk = p->hk;
    const uint8_t *vb = (const uint8_t *)(v + (size_t)kh * 128u);
    const unsigned kv_stride = hk * 128u;
    uint8_t *vd = vt + p->v_off + (size_t)kh * 4u * nblk * 2048u;
    const HVX_Vector zero = Q6_V_vzero();
    for (unsigned c = 0; c < 16u; c++) {
        const unsigned p0 = kt * 32u + 2u * c, p1 = p0 + 1u;
        const HVX_Vector a01 = (p0 < p->maxvis) ? hmg_load(vb + (size_t)p0 * kv_stride * 2u) : zero;
        const HVX_Vector a23 = (p0 < p->maxvis) ? hmg_load(vb + (size_t)p0 * kv_stride * 2u + 128u) : zero;
        const HVX_Vector b01 = (p1 < p->maxvis) ? hmg_load(vb + (size_t)p1 * kv_stride * 2u) : zero;
        const HVX_Vector b23 = (p1 < p->maxvis) ? hmg_load(vb + (size_t)p1 * kv_stride * 2u + 128u) : zero;
        const HVX_VectorPair pr01 = Q6_W_vshuff_VVR(b01, a01, -2);
        const HVX_VectorPair pr23 = Q6_W_vshuff_VVR(b23, a23, -2);
        hmg_store(vd + (size_t)(0u * nblk + kt) * 2048u + (size_t)c * 128u, Q6_V_lo_W(pr01));
        hmg_store(vd + (size_t)(1u * nblk + kt) * 2048u + (size_t)c * 128u, Q6_V_hi_W(pr01));
        hmg_store(vd + (size_t)(2u * nblk + kt) * 2048u + (size_t)c * 128u, Q6_V_lo_W(pr23));
        hmg_store(vd + (size_t)(3u * nblk + kt) * 2048u + (size_t)c * 128u, Q6_V_hi_W(pr23));
    }
}
static __attribute__((noinline)) void hmg_prep_q(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                       const float *q, unsigned kh, unsigned g, unsigned half) {
    const unsigned nh = p->nh;
    const unsigned h = kh * p->group + g;
    uint8_t *qd = vt + p->q_off +
                  (size_t)(kh * nh + half) * p->group * 8192u +
                  (size_t)g * 8192u;
    const HVX_Vector zero = Q6_V_vzero();
    for (unsigned pp = 0; pp < 16u; pp++) {
        const unsigned t0 = half * 32u + 2u * pp, t1 = t0 + 1u;
        if (t0 + 2u < p->tokens)
            hmg_l2fetch(q + (size_t)(t0 + 2u) * p->x_stride + (size_t)h * 128u,
                        512u, p->x_stride * 4u, 2u);
        const float *q0 = q + (size_t)t0 * p->x_stride + (size_t)h * 128u;
        const float *q1 = q + (size_t)t1 * p->x_stride + (size_t)h * 128u;
        const int act0 = t0 < p->tokens, act1 = t1 < p->tokens;
        for (unsigned kt = 0; kt < 4u; kt++) {
            const HVX_Vector v0 = act0 ? hmg_load(q0 + kt * 32u) : zero;
            const HVX_Vector v1 = act1 ? hmg_load(q1 + kt * 32u) : zero;
            hmg_store(qd + (size_t)kt * 2048u + (size_t)pp * 128u,
                      Q6_Vhf_vcvt_VsfVsf(v0, v1));
        }
    }
}
static void hmg_soft_task(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                          unsigned half, unsigned lane, unsigned g,
                          unsigned pp) {
    const unsigned nblk = p->nblk;
    const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
    const unsigned vis0 = p->pos0 + t0 + 1u, vis1 = p->pos0 + t1 + 1u;
    const int act0 = (t0 < p->tokens) && (vis0 > 32u);
    const int act1 = (t1 < p->tokens) && (vis1 > 32u);
    uint8_t *sp = vt + p->sp_off + (size_t)g * nblk * 2048u;
    float *sm = (float *)(vt + p->sm_off) + (size_t)lane * nblk * 64u;
    const HVX_Vector zero = Q6_V_vzero();
    if (!act0 && !act1) {
        for (unsigned kt = 0; kt < nblk; kt++)
            hmg_store(sp + (size_t)kt * 2048u + (size_t)pp * 128u, zero);
        return;
    }
    const HVX_Vector negbig = hmg_splatf(-1.0e30f);
    const HVX_Vector lanev = hmg_load(hmg_lane_id);
    HVX_Vector mx0 = negbig, mx1 = negbig;
    for (unsigned kt = 0; kt < nblk; kt++) {
        const HVX_VectorPair spv = Q6_Wsf_vcvt_Vhf(
            hmg_load(sp + (size_t)kt * 2048u + (size_t)pp * 128u));
        HVX_Vector s0 = Q6_V_lo_W(spv), s1 = Q6_V_hi_W(spv);
        if (act0) {
            const int lim = (int)vis0 - (int)(kt * 32u);
            if (lim <= 0) {
                s0 = negbig;
            } else if (lim < 32) {
                const HVX_VectorPred keep =
                    Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim), lanev);
                s0 = Q6_V_vmux_QVV(keep, s0, negbig);
            }
            mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, s0);
            hmg_store(sm + (size_t)kt * 64u, s0);
        }
        if (act1) {
            const int lim = (int)vis1 - (int)(kt * 32u);
            if (lim <= 0) {
                s1 = negbig;
            } else if (lim < 32) {
                const HVX_VectorPred keep =
                    Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim), lanev);
                s1 = Q6_V_vmux_QVV(keep, s1, negbig);
            }
            mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, s1);
            hmg_store(sm + (size_t)kt * 64u + 32u, s1);
        }
    }
    mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, Q6_V_vror_VR(mx0, 64));
    mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, Q6_V_vror_VR(mx0, 32));
    mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, Q6_V_vror_VR(mx0, 16));
    mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, Q6_V_vror_VR(mx0, 8));
    mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, Q6_V_vror_VR(mx0, 4));
    mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, Q6_V_vror_VR(mx1, 64));
    mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, Q6_V_vror_VR(mx1, 32));
    mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, Q6_V_vror_VR(mx1, 16));
    mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, Q6_V_vror_VR(mx1, 8));
    mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, Q6_V_vror_VR(mx1, 4));
    const HVX_Vector max0 = Q6_V_vsplat_R((int)Q6_R_vextract_VR(mx0, 0));
    const HVX_Vector max1 = Q6_V_vsplat_R((int)Q6_R_vextract_VR(mx1, 0));
    const HVX_Vector scale_sf = hmg_splatf(0.08838834764831845f);
    const HVX_Vector log2e_sf = Q6_V_vsplat_R((int)0x3fb8aa3bu);
    const HVX_Vector magic_sf = Q6_V_vsplat_R((int)0x4b400000u);
    const HVX_Vector hi_sf = Q6_V_vsplat_R((int)0x3f317200u);
    const HVX_Vector lo_sf = Q6_V_vsplat_R((int)0x35bfbe8eu);
    const HVX_Vector neg80_sf = Q6_V_vsplat_R((int)0xC2A00000u);
    const HVX_Vector bias127 = Q6_V_vsplat_R(127);
    HVX_Vector sum0 = zero, sum1 = zero;
    for (unsigned kt = 0; kt < nblk; kt++) {
        if (act0) {
            const HVX_Vector w = hmg_exp_w(hmg_load(sm + (size_t)kt * 64u),
                                           max0, scale_sf, log2e_sf, magic_sf,
                                           hi_sf, lo_sf, neg80_sf, bias127);
            sum0 = hmg_sf_add(sum0, w);
            hmg_store(sm + (size_t)kt * 64u, w);
        }
        if (act1) {
            const HVX_Vector w = hmg_exp_w(
                hmg_load(sm + (size_t)kt * 64u + 32u), max1, scale_sf,
                log2e_sf, magic_sf, hi_sf, lo_sf, neg80_sf, bias127);
            sum1 = hmg_sf_add(sum1, w);
            hmg_store(sm + (size_t)kt * 64u + 32u, w);
        }
    }
    sum0 = hmg_sf_add(sum0, Q6_V_vror_VR(sum0, 64));
    sum0 = hmg_sf_add(sum0, Q6_V_vror_VR(sum0, 32));
    sum0 = hmg_sf_add(sum0, Q6_V_vror_VR(sum0, 16));
    sum0 = hmg_sf_add(sum0, Q6_V_vror_VR(sum0, 8));
    sum0 = hmg_sf_add(sum0, Q6_V_vror_VR(sum0, 4));
    sum1 = hmg_sf_add(sum1, Q6_V_vror_VR(sum1, 64));
    sum1 = hmg_sf_add(sum1, Q6_V_vror_VR(sum1, 32));
    sum1 = hmg_sf_add(sum1, Q6_V_vror_VR(sum1, 16));
    sum1 = hmg_sf_add(sum1, Q6_V_vror_VR(sum1, 8));
    sum1 = hmg_sf_add(sum1, Q6_V_vror_VR(sum1, 4));
    float inv0 = 0.0f, inv1 = 0.0f;
    if (act0) {
        const float s = hmg_lane0_f(sum0);
        if (s > 0.0f) inv0 = 1.0f / s;
    }
    if (act1) {
        const float s = hmg_lane0_f(sum1);
        if (s > 0.0f) inv1 = 1.0f / s;
    }
    const HVX_Vector inv0v = hmg_splatf(inv0);
    const HVX_Vector inv1v = hmg_splatf(inv1);
    for (unsigned kt = 0; kt < nblk; kt++) {
        HVX_Vector w0 = zero, w1 = zero;
        if (act0)
            w0 = hmg_sf_mul(hmg_load(sm + (size_t)kt * 64u), inv0v);
        if (act1)
            w1 = hmg_sf_mul(hmg_load(sm + (size_t)kt * 64u + 32u), inv1v);
        hmg_store(sp + (size_t)kt * 2048u + (size_t)pp * 128u,
                  Q6_Vhf_vcvt_VsfVsf(w0, w1));
    }
}
int apx_hmx_gqa_plan(unsigned hq, unsigned hk, unsigned d, unsigned pos0,
                     unsigned tokens, unsigned x_stride, unsigned out_stride,
                     size_t vtcm_cap, unsigned lanes,
                     struct apx_hmx_gqa_plan *p) {
    if (!p || d != 128u || !hk || !hq || hq % hk || tokens < 2u || tokens > 64u ||
        !lanes || lanes > 6u || pos0 + tokens > 512u)
        return 1;
    const unsigned group = hq / hk;
    if (!group || (group & 1u)) return 1;
    if ((x_stride & 31u) || (out_stride & 31u) || x_stride < hq * 128u ||
        out_stride < hq * 128u)
        return 1;
    const unsigned maxvis = pos0 + tokens;
    const unsigned nblk = (maxvis + 31u) / 32u;
    const unsigned nh = tokens > 32u ? 2u : 1u;
    size_t off = 0x800u;
    p->q_off = (unsigned)off; off += (size_t)hq * nh * 8192u;
    p->k_off = (unsigned)off; off += (size_t)hk * nblk * 4u * 2048u;
    p->v_off = (unsigned)off; off += (size_t)hk * nblk * 4u * 2048u;
    p->sp_off = (unsigned)off; off += (size_t)group * nblk * 2048u;
    p->o_off = (unsigned)off; off += (size_t)group * 4u * 2048u;
    off = (off + 127u) & ~(size_t)127u;
    p->sm_off = (unsigned)off; off += (size_t)lanes * nblk * 256u;
    if (off > (vtcm_cap & ~(size_t)127u)) return 1;
    p->hq = hq; p->hk = hk; p->d = d; p->pos0 = pos0; p->tokens = tokens;
    p->x_stride = x_stride; p->out_stride = out_stride;
    p->maxvis = maxvis; p->nblk = nblk; p->nh = nh; p->group = group;
    p->pairs = group / 2u; p->lanes = lanes;
    p->prep_units = 2u * hk * nblk + hq * nh;
    p->soft_units = group * 16u;
    p->out_units = group * 64u;
    return 0;
}
void apx_hmx_gqa_prep_range(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                            const float *q, const uint16_t *k,
                            const uint16_t *v, unsigned u0, unsigned u1) {
    if (u1 > p->prep_units) u1 = p->prep_units;
    const unsigned nblk = p->nblk;
    const unsigned ku = p->hk * nblk;
    for (unsigned u = u0; u < u1; u++) {
        if (u < ku) {
            hmg_prep_k(vt, p, k, u / nblk, u % nblk);
        } else if (u < 2u * ku) {
            const unsigned uv = u - ku;
            hmg_prep_v(vt, p, v, uv / nblk, uv % nblk);
        } else {
            const unsigned uq = u - 2u * ku;
            const unsigned h = uq / p->nh;
            hmg_prep_q(vt, p, q, h / p->group, h % p->group, uq % p->nh);
        }
    }
}
__attribute__((noinline,visibility("hidden"))) void r20_soft_range_generic(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                            unsigned kh, unsigned half, unsigned lane,
                            unsigned u0, unsigned u1) {
    (void)kh;
    if (u1 > p->soft_units) u1 = p->soft_units;
    for (unsigned u = u0; u < u1; u++)
        hmg_soft_task(vt, p, half, lane, u >> 4, u & 15u);
}
void apx_hmx_gqa_out_range(const uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                           float *out, unsigned kh, unsigned half, unsigned u0,
                           unsigned u1) {
    if (u1 > p->out_units) u1 = p->out_units;
    for (unsigned u = u0; u < u1; u++) {
        const unsigned g = u >> 6, r = u & 63u, dt = r >> 4, pp = r & 15u;
        const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
        const unsigned vis0 = p->pos0 + t0 + 1u, vis1 = p->pos0 + t1 + 1u;
        const int act0 = (t0 < p->tokens) && (vis0 > 32u);
        const int act1 = (t1 < p->tokens) && (vis1 > 32u);
        if (!act0 && !act1) continue;
        const HVX_VectorPair spv = Q6_Wsf_vcvt_Vhf(
            hmg_load(vt + p->o_off + (size_t)(g * 4u + dt) * 2048u +
                     (size_t)pp * 128u));
        const unsigned h = kh * p->group + g;
        if (act0)
            hmg_store(out + (size_t)t0 * p->out_stride + (size_t)h * 128u +
                          dt * 32u,
                      Q6_V_lo_W(spv));
        if (act1)
            hmg_store(out + (size_t)t1 * p->out_stride + (size_t)h * 128u +
                          dt * 32u,
                      Q6_V_hi_W(spv));
    }
}
/* Narrow R16 stage helpers. The caller exclusively owns VTCM, supplies
 * aligned non-aliasing regions, verifies the exact 16/2/128 graph signature,
 * covers disjoint job ranges and does not publish a half before all six
 * lanes and the producing HMX wave have finished. */
#define R16_HALF_BYTES 131072u
#define R16_CHUNKS_PER_HALF 1024u
#define R16_CHUNKS_PER_KV 512u

__attribute__((noinline,visibility("hidden"))) unsigned r16_stage_copy_range(
        const uint8_t *restrict pv, uint8_t *restrict act,
        unsigned half, unsigned kh, unsigned u0, unsigned u1) {
    if (half==0u) return 0u; /* OLD is sole writer */
    const HVX_Vector exp=Q6_Vh_vsplat_R(0x7c00), negzero=Q6_Vh_vsplat_R(0x8000);
    const HVX_Vector z=Q6_V_vzero(), ones=Q6_V_vsplat_R(-1);
    HVX_Vector bad=z;
    uint8_t *dst=act+(size_t)half*R16_HALF_BYTES+(size_t)kh*65536u;
    for (unsigned u=u0;u<u1;++u) {
        HVX_Vector v;
        memcpy(&v,__builtin_assume_aligned(pv+128u*u,128),128);
        const HVX_Vector e=Q6_V_vand_VV(v,exp);
        const HVX_VectorPred q0=Q6_Q_vcmp_eq_VhVh(v,negzero);
        const HVX_VectorPred q1=Q6_Q_vcmp_eq_VhVh(e,exp);
        bad=Q6_V_vor_VV(bad,Q6_V_vmux_QVV(Q6_Q_or_QQ(q0,q1),ones,z));
        memcpy(__builtin_assume_aligned(dst+128u*u,128),&v,128);
    }
    _Alignas(128) uint32_t flags[32];
    memcpy(flags,&bad,128);
    unsigned any=0;
    for (unsigned i=0;i<32u;++i) any|=flags[i];
    return any!=0u;
}

__attribute__((noinline,visibility("hidden"))) void r16_stage_restore_range(
        float *restrict out, unsigned stride, const uint8_t *restrict act,
        unsigned full_half, unsigned u0, unsigned u1) {
    const uint8_t *base=act+(size_t)full_half*R16_HALF_BYTES;
    for (unsigned u=u0;u<u1;++u) {
        const unsigned pair=u&15u, tile=u>>4u;
        const unsigned t=full_half*32u+pair*2u;
        const size_t off=(size_t)t*stride+tile*32u;
        HVX_Vector v;
        memcpy(&v,__builtin_assume_aligned(base+128u*u,128),128);
        const HVX_VectorPair w=Q6_Wsf_vcvt_Vhf(v);
        const HVX_Vector a=Q6_V_lo_W(w), b=Q6_V_hi_W(w);
        memcpy(__builtin_assume_aligned(out+off,128),&a,128);
        memcpy(__builtin_assume_aligned(out+off+stride,128),&b,128);
    }
}

/* Offline fixed geometry experiment; same FP32 operations as the fallback. */
static inline HVX_Vector r20_reduce(HVX_Vector x, int is_max) {
#define R20_ROLL(N) do { \
    const HVX_Vector y = Q6_V_vror_VR(x, N); \
    x = is_max ? Q6_Vsf_vfmax_VsfVsf(x, y) : hmg_sf_add(x, y); \
} while (0)
    R20_ROLL(64); R20_ROLL(32); R20_ROLL(16); R20_ROLL(8); R20_ROLL(4);
#undef R20_ROLL
    return x;
}

static __attribute__((noinline,section(".apx_gqa_fixed"))) void r20_soft4(uint8_t *sp, unsigned vis0) {
    const HVX_Vector negbig = hmg_splatf(-1.0e30f);
    const HVX_Vector indices = hmg_load(hmg_lane_id);
    HVX_Vector mx0 = negbig, mx1 = negbig;
    HVX_Vector left[4], right[4];
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < 4; ++j) {
        const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(hmg_load(sp + 2048u * j));
        HVX_Vector a = Q6_V_lo_W(pair), b = Q6_V_hi_W(pair);
        if (j >= 2) {
            const int lim = (int)vis0 - (int)(32u * j);
            const HVX_VectorPred q0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim), indices);
            const HVX_VectorPred q1 = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim + 1), indices);
            a = Q6_V_vmux_QVV(q0, a, negbig);
            b = Q6_V_vmux_QVV(q1, b, negbig);
        }
        left[j] = a; right[j] = b;
        mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, a);
        mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, b);
    }
    const HVX_Vector max0 = Q6_V_vsplat_R(Q6_R_vextract_VR(r20_reduce(mx0, 1), 0));
    const HVX_Vector max1 = Q6_V_vsplat_R(Q6_R_vextract_VR(r20_reduce(mx1, 1), 0));
    const HVX_Vector scale = hmg_splatf(0.08838834764831845f);
    const HVX_Vector log2e = Q6_V_vsplat_R(0x3fb8aa3b);
    const HVX_Vector magic = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector hi = Q6_V_vsplat_R(0x3f317200);
    const HVX_Vector lo = Q6_V_vsplat_R(0x35bfbe8e);
    const HVX_Vector neg80 = Q6_V_vsplat_R((int)0xc2a00000u);
    const HVX_Vector bias = Q6_V_vsplat_R(127);
    HVX_Vector sum0 = Q6_V_vzero(), sum1 = Q6_V_vzero();
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < 4; ++j) {
        const HVX_Vector a = hmg_exp_w(left[j], max0, scale, log2e, magic, hi, lo, neg80, bias);
        const HVX_Vector b = hmg_exp_w(right[j], max1, scale, log2e, magic, hi, lo, neg80, bias);
        sum0 = hmg_sf_add(sum0, a); sum1 = hmg_sf_add(sum1, b);
        left[j] = a; right[j] = b;
    }
    const float s0 = hmg_lane0_f(r20_reduce(sum0, 0));
    const float s1 = hmg_lane0_f(r20_reduce(sum1, 0));
    const HVX_Vector inv0 = hmg_splatf(s0 > 0.0f ? 1.0f / s0 : 0.0f);
    const HVX_Vector inv1 = hmg_splatf(s1 > 0.0f ? 1.0f / s1 : 0.0f);
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < 4; ++j) {
        const HVX_Vector a = hmg_sf_mul(left[j], inv0);
        const HVX_Vector b = hmg_sf_mul(right[j], inv1);
        hmg_store(sp + 2048u * j, Q6_Vhf_vcvt_VsfVsf(a, b));
    }
}

/* The direct-O path exclusively relocates pos64 scratch to O's first weight
 * buffer, after 128*2048 FP16 activations and results. The ordinary planner
 * supplies sm_off=0x80800 for this exact shape. Do not infer the handoff from
 * pos64 alone (continued prefill also uses pos64). Unknown plans use the
 * generic routine and retain their own scratch untouched by this selector. */
enum { R20_SOFT_DIRECT_OFF = APX_HMX_OFF_ACT + 2u * 128u * 2048u * 2u };

__attribute__((section(".apx_gqa_fixed")))
void apx_hmx_gqa_soft_range(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                            unsigned kh, unsigned half, unsigned lane,
                            unsigned u0, unsigned u1) {
    if (p->sm_off != R20_SOFT_DIRECT_OFF || p->hq != 16u || p->hk != 2u ||
        p->lanes != 6u || p->pos0 != 64u || p->tokens != 64u ||
        p->nblk != 4u || p->group != 8u || half >= 2u ||
        p->x_stride != 2048u || p->out_stride != 2048u) {
        r20_soft_range_generic(vt, p, kh, half, lane, u0, u1);
        return;
    }
    if (u1 > p->soft_units) u1 = p->soft_units;
    uint8_t *sp = vt + p->sp_off;
    for (unsigned u = u0; u < u1; ++u) {
        const unsigned pair = u & 15u;
        r20_soft4(sp + (size_t)(u >> 4) * 8192u + (size_t)pair * 128u,
                  65u + half * 32u + 2u * pair);
    }
}

/* ==== Wide Batched 4-Phase HMX GQA (tokens <= 256, 0 __divsf3) ==== */
int apx_hmx_gqa_wide_plan(unsigned hq, unsigned hk, unsigned d, unsigned pos0,
                          unsigned tokens, unsigned x_stride, unsigned out_stride,
                          size_t vtcm_cap, unsigned lanes,
                          struct apx_hmx_gqa_plan *p) {
    if (!p || d != 128u || !hk || !hq || hq % hk || tokens < 2u || tokens > 256u ||
        !lanes || lanes > 6u || pos0 + tokens > 512u)
        return 1;
    const unsigned group = hq / hk;
    if (!group || (group & 1u)) return 1;
    if ((x_stride & 31u) || (out_stride & 31u) || x_stride < hq * 128u ||
        out_stride < hq * 128u)
        return 1;
    const unsigned maxvis = pos0 + tokens;
    const unsigned nblk = (maxvis + 31u) / 32u;
    const unsigned nh = (tokens + 31u) / 32u;
    size_t off = 0x800u;
    p->q_off = (unsigned)off; off += (size_t)hq * nh * 8192u;
    p->k_off = (unsigned)off; off += (size_t)hk * nblk * 4u * 2048u;
    p->v_off = (unsigned)off; off += (size_t)hk * nblk * 4u * 2048u;
    p->sp_off = (unsigned)off; off += (size_t)hk * nh * group * nblk * 2048u;
    p->o_off = (unsigned)off; off += (size_t)hk * nh * group * 4u * 2048u;
    off = (off + 127u) & ~(size_t)127u;
    p->sm_off = (unsigned)off;
    off += (size_t)lanes * nblk * 256u;
    if (off > (vtcm_cap & ~(size_t)127u)) return 1;
    p->hq = hq; p->hk = hk; p->d = d; p->pos0 = pos0; p->tokens = tokens;
    p->x_stride = x_stride; p->out_stride = out_stride;
    p->maxvis = maxvis; p->nblk = nblk; p->nh = nh; p->group = group;
    p->pairs = group / 2u; p->lanes = lanes;
    p->prep_units = 2u * hk * nblk + hq * nh;
    p->soft_units = hk * nh * group * 16u;
    p->out_units = hk * nh * group * 16u;
    return 0;
}

void apx_hmx_gqa_prep_kh_range(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                               const float *q, const uint16_t *k,
                               const uint16_t *v, unsigned kh,
                               unsigned u0, unsigned u1) {
    const unsigned nblk = p->nblk, nh = p->nh, qu = p->group * nh;
    const unsigned q0 = 2u * nblk;
    const unsigned total = q0 + qu;
    if (u1 > total) u1 = total;
    unsigned g_idx = 0u, half_idx = 0u;
    if (u1 > q0) {
        const unsigned uq0 = (u0 > q0) ? (u0 - q0) : 0u;
        g_idx = uq0 / nh;
        half_idx = uq0 - g_idx * nh;
    }
    for (unsigned u = u0; u < u1; ++u) {
        if (u < nblk) hmg_prep_k(vt, p, k, kh, u);
        else if (u < q0) hmg_prep_v(vt, p, v, kh, u - nblk);
        else {
            hmg_prep_q(vt, p, q, kh, g_idx, half_idx);
            if (++half_idx == nh) { half_idx = 0u; ++g_idx; }
        }
    }
}
static inline HVX_Vector hmg_exp_w4_sf(
    HVX_Vector s, HVX_Vector max_sf, HVX_Vector scale_qf, HVX_Vector log2e_sf,
    HVX_Vector magic_sf, HVX_Vector ln2_sf, HVX_Vector neg80_sf,
    HVX_Vector c4_sf, HVX_Vector c3_sf, HVX_Vector c2_sf, HVX_Vector one_sf,
    HVX_Vector zero) {
    const HVX_Vector d = Q6_Vsf_vfmax_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
            Q6_Vqf32_vsub_VsfVsf(s, max_sf), scale_qf)),
        neg80_sf);
    const HVX_Vector y_qf = Q6_Vqf32_vmpy_VsfVsf(d, log2e_sf);
    const HVX_Vector z = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(y_qf, magic_sf));
    const HVX_Vector nf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(z, magic_sf));
    const HVX_Vector r = Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(d, zero), Q6_Vqf32_vmpy_VsfVsf(nf, ln2_sf));
    const HVX_Vector r_sf = Q6_Vsf_equals_Vqf32(r);
    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r_sf, c4_sf), c3_sf);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, r), c2_sf);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, r), one_sf);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, r), one_sf);
    return Q6_Vw_vadd_VwVw(Q6_Vsf_equals_Vqf32(p), Q6_Vw_vasl_VwR(z, 23));
}

static __attribute__((noinline)) void hmg_soft_wide_unit(
    uint8_t *sp, float *sm, unsigned vis_nblk, unsigned vis0, unsigned vis1,
    int act0, int act1) {
    const HVX_Vector zero = Q6_V_vzero();
    if (!act0 && !act1) {
        for (unsigned kt = 0; kt < vis_nblk; ++kt)
            hmg_store(sp + (size_t)kt * 2048u, zero);
        return;
    }
    const HVX_Vector negbig = hmg_splatf(-1.0e30f);
    const HVX_Vector lanev = hmg_load(hmg_lane_id);
    HVX_Vector mx0 = negbig, mx1 = negbig;
    if (act0 && act1) {
        const unsigned full_nblk = (vis0 >> 5u) < vis_nblk ? (vis0 >> 5u) : vis_nblk;
        for (unsigned kt = 0; kt < full_nblk; ++kt) {
            const HVX_VectorPair spv = Q6_Wsf_vcvt_Vhf(hmg_load(sp + (size_t)kt * 2048u));
            const HVX_Vector s0 = Q6_V_lo_W(spv), s1 = Q6_V_hi_W(spv);
            mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, s0);
            mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, s1);
            hmg_store(sm + (size_t)kt * 64u, s0);
            hmg_store(sm + (size_t)kt * 64u + 32u, s1);
        }
        for (unsigned kt = full_nblk; kt < vis_nblk; ++kt) {
            const HVX_VectorPair spv = Q6_Wsf_vcvt_Vhf(hmg_load(sp + (size_t)kt * 2048u));
            HVX_Vector s0 = Q6_V_lo_W(spv), s1 = Q6_V_hi_W(spv);
            const int lim0 = (int)vis0 - (int)(kt * 32u);
            if (lim0 <= 0) s0 = negbig;
            else if (lim0 < 32) s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim0), lanev), s0, negbig);
            const int lim1 = (int)vis1 - (int)(kt * 32u);
            if (lim1 <= 0) s1 = negbig;
            else if (lim1 < 32) s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim1), lanev), s1, negbig);
            mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, s0);
            mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, s1);
            hmg_store(sm + (size_t)kt * 64u, s0);
            hmg_store(sm + (size_t)kt * 64u + 32u, s1);
        }
    } else {
        for (unsigned kt = 0; kt < vis_nblk; ++kt) {
            const HVX_VectorPair spv = Q6_Wsf_vcvt_Vhf(hmg_load(sp + (size_t)kt * 2048u));
            HVX_Vector s0 = Q6_V_lo_W(spv), s1 = Q6_V_hi_W(spv);
            if (act0) {
                const int lim = (int)vis0 - (int)(kt * 32u);
                if (lim <= 0) s0 = negbig;
                else if (lim < 32) s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim), lanev), s0, negbig);
                mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, s0);
                hmg_store(sm + (size_t)kt * 64u, s0);
            }
            if (act1) {
                const int lim = (int)vis1 - (int)(kt * 32u);
                if (lim <= 0) s1 = negbig;
                else if (lim < 32) s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(lim), lanev), s1, negbig);
                mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, s1);
                hmg_store(sm + (size_t)kt * 64u + 32u, s1);
            }
        }
    }
    const HVX_Vector max0 = Q6_V_vsplat_R((int)Q6_R_vextract_VR(r20_reduce(mx0, 1), 0));
    const HVX_Vector max1 = Q6_V_vsplat_R((int)Q6_R_vextract_VR(r20_reduce(mx1, 1), 0));
    const HVX_Vector scale_qf = Q6_Vqf32_vadd_VsfVsf(hmg_splatf(0.08838834764831845f), zero);
    const HVX_Vector log2e_sf = Q6_V_vsplat_R((int)0x3fb8aa3bu);
    const HVX_Vector magic_sf = Q6_V_vsplat_R((int)0x4b400000u);
    const HVX_Vector ln2_sf = Q6_V_vsplat_R((int)0x3f317218u);
    const HVX_Vector neg80_sf = Q6_V_vsplat_R((int)0xc2a00000u);
    const HVX_Vector c4_sf = Q6_V_vsplat_R((int)0x3d2aaaabu);
    const HVX_Vector c3_sf = Q6_V_vsplat_R((int)0x3e2aaaabu);
    const HVX_Vector c2_sf = Q6_V_vsplat_R((int)0x3f000000u);
    const HVX_Vector one_sf = Q6_V_vsplat_R((int)0x3f800000u);
    HVX_Vector sum0_sf = zero, sum1_sf = zero;
    if (act0 && act1 && vis_nblk > 0u) {
        /* Peel kt=0 so sum0_qf/sum1_qf never start from Q6_V_vzero() across loop PHI. */
        const HVX_Vector w00 = hmg_exp_w4_sf(
            hmg_load(sm), max0, scale_qf, log2e_sf, magic_sf, ln2_sf,
            neg80_sf, c4_sf, c3_sf, c2_sf, one_sf, zero);
        const HVX_Vector w10 = hmg_exp_w4_sf(
            hmg_load(sm + 32u), max1, scale_qf, log2e_sf, magic_sf, ln2_sf,
            neg80_sf, c4_sf, c3_sf, c2_sf, one_sf, zero);
        HVX_Vector sum0_qf = Q6_Vqf32_vadd_VsfVsf(w00, zero);
        HVX_Vector sum1_qf = Q6_Vqf32_vadd_VsfVsf(w10, zero);
        hmg_store(sm, w00);
        hmg_store(sm + 32u, w10);
        for (unsigned kt = 1u; kt < vis_nblk; ++kt) {
            const HVX_Vector w0 = hmg_exp_w4_sf(
                hmg_load(sm + (size_t)kt * 64u), max0, scale_qf, log2e_sf, magic_sf,
                ln2_sf, neg80_sf, c4_sf, c3_sf, c2_sf, one_sf, zero);
            const HVX_Vector w1 = hmg_exp_w4_sf(
                hmg_load(sm + (size_t)kt * 64u + 32u), max1, scale_qf, log2e_sf, magic_sf,
                ln2_sf, neg80_sf, c4_sf, c3_sf, c2_sf, one_sf, zero);
            sum0_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum0_qf, w0);
            sum1_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum1_qf, w1);
            hmg_store(sm + (size_t)kt * 64u, w0);
            hmg_store(sm + (size_t)kt * 64u + 32u, w1);
        }
        sum0_sf = Q6_Vsf_equals_Vqf32(sum0_qf);
        sum1_sf = Q6_Vsf_equals_Vqf32(sum1_qf);
    } else {
        for (unsigned kt = 0; kt < vis_nblk; ++kt) {
            if (act0) {
                const HVX_Vector w0 = hmg_exp_w4_sf(
                    hmg_load(sm + (size_t)kt * 64u), max0, scale_qf, log2e_sf, magic_sf,
                    ln2_sf, neg80_sf, c4_sf, c3_sf, c2_sf, one_sf, zero);
                sum0_sf = Q6_Vsf_vadd_VsfVsf(sum0_sf, w0);
                hmg_store(sm + (size_t)kt * 64u, w0);
            }
            if (act1) {
                const HVX_Vector w1 = hmg_exp_w4_sf(
                    hmg_load(sm + (size_t)kt * 64u + 32u), max1, scale_qf, log2e_sf, magic_sf,
                    ln2_sf, neg80_sf, c4_sf, c3_sf, c2_sf, one_sf, zero);
                sum1_sf = Q6_Vsf_vadd_VsfVsf(sum1_sf, w1);
                hmg_store(sm + (size_t)kt * 64u + 32u, w1);
            }
        }
    }
    const HVX_Vector inv0v = hmg_splatf(act0 ? hmg_rcp_f(hmg_lane0_f(r20_reduce(sum0_sf, 0))) : 0.0f);
    const HVX_Vector inv1v = hmg_splatf(act1 ? hmg_rcp_f(hmg_lane0_f(r20_reduce(sum1_sf, 0))) : 0.0f);
    if (act0 && act1) {
        for (unsigned kt = 0; kt < vis_nblk; ++kt) {
            const HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(hmg_load(sm + (size_t)kt * 64u), inv0v);
            const HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(hmg_load(sm + (size_t)kt * 64u + 32u), inv1v);
            hmg_store(sp + (size_t)kt * 2048u, Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
        }
    } else {
        for (unsigned kt = 0; kt < vis_nblk; ++kt) {
            const HVX_Vector q0 = act0 ? Q6_Vqf32_vmpy_VsfVsf(hmg_load(sm + (size_t)kt * 64u), inv0v) : zero;
            const HVX_Vector q1 = act1 ? Q6_Vqf32_vmpy_VsfVsf(hmg_load(sm + (size_t)kt * 64u + 32u), inv1v) : zero;
            hmg_store(sp + (size_t)kt * 2048u, Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
        }
    }
}

void apx_hmx_gqa_soft_wide_range(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                                 unsigned lane, unsigned u0, unsigned u1) {
    if (u1 > p->soft_units) u1 = p->soft_units;
    if (u0 >= u1) return;
    const unsigned group = p->group, nh = p->nh, nblk = p->nblk;
    float *sm = (float *)(vt + p->sm_off) + (size_t)lane * nblk * 64u;
    unsigned half = u0 % nh;
    unsigned r = u0 / nh;
    unsigned rhi = r >> 4u;
    unsigned g = rhi % group;
    unsigned kh = rhi / group;
    for (unsigned u = u0; u < u1; ++u) {
        /* Stripe half innermost so every HVX lane gets equal causal vis_nblk work. */
        const unsigned pp = r & 15u;
        const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
        unsigned vis_end = p->pos0 + (half + 1u) * 32u;
        if (vis_end > p->maxvis) vis_end = p->maxvis;
        const unsigned vis_nblk = (vis_end + 31u) / 32u;
        uint8_t *sp = vt + p->sp_off +
                      (size_t)((kh * nh + half) * group + g) * nblk * 2048u +
                      (size_t)pp * 128u;
        hmg_soft_wide_unit(sp, sm, vis_nblk, p->pos0 + t0 + 1u, p->pos0 + t1 + 1u,
                           t0 < p->tokens, t1 < p->tokens);
        if (++half == nh) {
            half = 0u;
            ++r;
            if ((r & 15u) == 0u) {
                if (++g == group) { g = 0u; ++kh; }
            }
        }
    }
}

void apx_hmx_gqa_soft_wide_kh_range(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                                    unsigned kh, unsigned lane, unsigned u0, unsigned u1) {
    const unsigned group = p->group, nh = p->nh, nblk = p->nblk;
    const unsigned total = nh * group * 16u;
    if (u1 > total) u1 = total;
    if (u0 >= u1) return;
    float *sm = (float *)(vt + p->sm_off) + (size_t)lane * nblk * 64u;
    unsigned half = u0 % nh;
    unsigned r = u0 / nh;
    for (unsigned u = u0; u < u1; ++u) {
        const unsigned pp = r & 15u;
        const unsigned g = r >> 4u;
        const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
        unsigned vis_end = p->pos0 + (half + 1u) * 32u;
        if (vis_end > p->maxvis) vis_end = p->maxvis;
        const unsigned vis_nblk = (vis_end + 31u) / 32u;
        uint8_t *sp = vt + p->sp_off +
                      (size_t)((kh * nh + half) * group + g) * nblk * 2048u +
                      (size_t)pp * 128u;
        hmg_soft_wide_unit(sp, sm, vis_nblk, p->pos0 + t0 + 1u, p->pos0 + t1 + 1u,
                           t0 < p->tokens, t1 < p->tokens);
        if (++half == nh) { half = 0u; ++r; }
    }
}

void apx_hmx_gqa_out_wide_range(const uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                                float *out, unsigned u0, unsigned u1) {
    if (u1 > p->out_units) u1 = p->out_units;
    if (u0 >= u1) return;
    const unsigned group = p->group, nh = p->nh;
    unsigned half = u0 % nh;
    unsigned r = u0 / nh;
    unsigned rhi = r >> 4u;
    unsigned g = rhi % group;
    unsigned kh = rhi / group;
    for (unsigned u = u0; u < u1; ++u) {
        const unsigned pp = r & 15u;
        const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
        const int act0 = (t0 < p->tokens);
        const int act1 = (t1 < p->tokens);
        if (act0 || act1) {
            const uint8_t *ob = vt + p->o_off +
                                (size_t)((kh * nh + half) * group + g) * 4u * 2048u +
                                (size_t)pp * 128u;
            const unsigned h = kh * group + g;
            float *o0 = out + (size_t)t0 * p->out_stride + (size_t)h * 128u;
            float *o1 = out + (size_t)t1 * p->out_stride + (size_t)h * 128u;
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const HVX_VectorPair spv = Q6_Wsf_vcvt_Vhf(hmg_load(ob + (size_t)dt * 2048u));
                if (act0) hmg_store(o0 + dt * 32u, Q6_V_lo_W(spv));
                if (act1) hmg_store(o1 + dt * 32u, Q6_V_hi_W(spv));
            }
        }
        if (++half == nh) {
            half = 0u;
            ++r;
            if ((r & 15u) == 0u) {
                if (++g == group) { g = 0u; ++kh; }
            }
        }
    }
}

void apx_hmx_gqa_out_wide_kh_range(const uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                                   float *out, unsigned kh, unsigned u0, unsigned u1) {
    const unsigned group = p->group, nh = p->nh;
    const unsigned total = nh * group * 16u;
    if (u1 > total) u1 = total;
    if (u0 >= u1) return;
    unsigned half = u0 % nh;
    unsigned r = u0 / nh;
    for (unsigned u = u0; u < u1; ++u) {
        const unsigned pp = r & 15u;
        const unsigned g = r >> 4u;
        const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
        const int act0 = (t0 < p->tokens);
        const int act1 = (t1 < p->tokens);
        if (act0 || act1) {
            const uint8_t *ob = vt + p->o_off +
                                (size_t)((kh * nh + half) * group + g) * 4u * 2048u +
                                (size_t)pp * 128u;
            const unsigned h = kh * group + g;
            float *o0 = out + (size_t)t0 * p->out_stride + (size_t)h * 128u;
            float *o1 = out + (size_t)t1 * p->out_stride + (size_t)h * 128u;
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const HVX_VectorPair spv = Q6_Wsf_vcvt_Vhf(hmg_load(ob + (size_t)dt * 2048u));
                if (act0) hmg_store(o0 + dt * 32u, Q6_V_lo_W(spv));
                if (act1) hmg_store(o1 + dt * 32u, Q6_V_hi_W(spv));
            }
        }
        if (++half == nh) { half = 0u; ++r; }
    }
}

/* ---- Fused GQA FP16 output -> o_proj W8A8 u8:cm VTCM pack (hq=16, hk=2, d=128) ---- */
static inline float hmg_hmax_sf(HVX_Vector v) {
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    return hmg_lane0_f(v);
}

static __attribute__((noinline)) void hmg_out_w8pack_pass1_kh(
    const uint8_t *ob_kh_half, unsigned pp0, int v1, int v2, int v3,
    float amax[4]) {
    const HVX_Vector zero = Q6_V_vzero();
    const size_t p0_off = (size_t)pp0 * 128u;
    const size_t p1_off = p0_off + 128u;
    if (v3) {
        const HVX_Vector abs_hf = Q6_Vh_vsplat_R(0x7fff);
        HVX_Vector mx01 = zero, mx23 = zero;
#pragma clang loop unroll(disable)
        for (unsigned gd = 0; gd < 32u; ++gd) {
            const uint8_t *bp = ob_kh_half + (size_t)gd * 2048u;
            mx01 = Q6_Vhf_vmax_VhfVhf(mx01, Q6_V_vand_VV(hmg_load(bp + p0_off), abs_hf));
            mx23 = Q6_Vhf_vmax_VhfVhf(mx23, Q6_V_vand_VV(hmg_load(bp + p1_off), abs_hf));
        }
        const HVX_VectorPair s01 = Q6_Wsf_vcvt_Vhf(mx01);
        const HVX_VectorPair s23 = Q6_Wsf_vcvt_Vhf(mx23);
        amax[0] = hmg_hmax_sf(Q6_V_lo_W(s01));
        amax[1] = hmg_hmax_sf(Q6_V_hi_W(s01));
        amax[2] = hmg_hmax_sf(Q6_V_lo_W(s23));
        amax[3] = hmg_hmax_sf(Q6_V_hi_W(s23));
        return;
    }
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector mx0 = zero, mx1 = zero, mx2 = zero;
#pragma clang loop unroll(disable)
    for (unsigned gd = 0; gd < 32u; ++gd) {
        const uint8_t *bp = ob_kh_half + (size_t)gd * 2048u;
        const HVX_VectorPair s01 = Q6_Wsf_vcvt_Vhf(hmg_load(bp + p0_off));
        mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, Q6_V_vand_VV(Q6_V_lo_W(s01), abs_mask));
        if (v1) mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, Q6_V_vand_VV(Q6_V_hi_W(s01), abs_mask));
        if (v2) {
            const HVX_VectorPair s23 = Q6_Wsf_vcvt_Vhf(hmg_load(bp + p1_off));
            mx2 = Q6_Vsf_vfmax_VsfVsf(mx2, Q6_V_vand_VV(Q6_V_lo_W(s23), abs_mask));
        }
    }
    amax[0] = hmg_hmax_sf(mx0);
    amax[1] = v1 ? hmg_hmax_sf(mx1) : 0.0f;
    amax[2] = v2 ? hmg_hmax_sf(mx2) : 0.0f;
    amax[3] = 0.0f;
}

static __attribute__((noinline)) void hmg_out_w8pack_pass2_quad(
    const uint8_t *ob_k0_half, const uint8_t *ob_k1_half, unsigned pp0,
    uint8_t *tile_dst, const float amax[4], int v1, int v2, int v3) {
    const HVX_Vector v_one_u8 = Q6_Vb_vsplat_R(1);
    const HVX_Vector inv0 = hmg_splatf(amax[0] > 1e-30f ? 127.0f * hmg_rcp_f(amax[0]) : 0.0f);
    const HVX_Vector inv1 = hmg_splatf(v1 && amax[1] > 1e-30f ? 127.0f * hmg_rcp_f(amax[1]) : 0.0f);
    const HVX_Vector inv2 = hmg_splatf(v2 && amax[2] > 1e-30f ? 127.0f * hmg_rcp_f(amax[2]) : 0.0f);
    const HVX_Vector inv3 = hmg_splatf(v3 && amax[3] > 1e-30f ? 127.0f * hmg_rcp_f(amax[3]) : 0.0f);
    const size_t p0_off = (size_t)pp0 * 128u;
    const size_t p1_off = p0_off + 128u;
    if (v3 && amax[0] >= 0.01f && amax[1] >= 0.01f && amax[2] >= 0.01f && amax[3] >= 0.01f &&
        amax[0] <= 65000.0f && amax[1] <= 65000.0f && amax[2] <= 65000.0f && amax[3] <= 65000.0f) {
        const HVX_Vector zero = Q6_V_vzero();
        const HVX_Vector inv01_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vadd_VsfVsf(inv1, zero), Q6_Vqf32_vadd_VsfVsf(inv0, zero)));
        const HVX_Vector inv23_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vadd_VsfVsf(inv3, zero), Q6_Vqf32_vadd_VsfVsf(inv2, zero)));
        const HVX_Vector v_sign_hf = Q6_Vh_vsplat_R((int)0x8000);
        const HVX_Vector v_half_hf = Q6_Vh_vsplat_R(0x3800);
        const HVX_Vector v_128_h = Q6_Vh_vsplat_R(128);
        for (unsigned kh = 0; kh < 2u; ++kh) {
            const uint8_t *ob = kh ? ob_k1_half : ob_k0_half;
            uint8_t *td = tile_dst + (size_t)kh * 32u * 2048u;
            for (unsigned gd = 0; gd < 32u; ++gd) {
                const uint8_t *bp = ob + (size_t)gd * 2048u;
                const HVX_Vector x01 = hmg_load(bp + p0_off);
                const HVX_Vector x23 = hmg_load(bp + p1_off);
                const HVX_Vector b01 = Q6_V_vor_VV(Q6_V_vand_VV(x01, v_sign_hf), v_half_hf);
                const HVX_Vector b23 = Q6_V_vor_VV(Q6_V_vand_VV(x23, v_sign_hf), v_half_hf);
                const HVX_Vector p01 = Q6_Vhf_equals_Vqf16(
                    Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x01, inv01_hf), b01));
                const HVX_Vector p23 = Q6_Vhf_equals_Vqf16(
                    Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x23, inv23_hf), b23));
                const HVX_Vector h01 = Q6_Vh_vadd_VhVh(Q6_Vh_vdeal_Vh(Q6_Vh_equals_Vhf(p01)), v_128_h);
                const HVX_Vector h23 = Q6_Vh_vadd_VhVh(Q6_Vh_vdeal_Vh(Q6_Vh_equals_Vhf(p23)), v_128_h);
                hmg_store(td + (size_t)gd * 2048u,
                          Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(h23, h01), v_one_u8));
            }
        }
        return;
    }
    const HVX_Vector v_128p5 = Q6_V_vsplat_R(0x43008000);
    if (v3) {
        for (unsigned kh = 0; kh < 2u; ++kh) {
            const uint8_t *ob = kh ? ob_k1_half : ob_k0_half;
            uint8_t *td = tile_dst + (size_t)kh * 32u * 2048u;
            for (unsigned gd = 0; gd < 32u; ++gd) {
                const uint8_t *bp = ob + (size_t)gd * 2048u;
                const HVX_VectorPair s01 = Q6_Wsf_vcvt_Vhf(hmg_load(bp + p0_off));
                const HVX_VectorPair s23 = Q6_Wsf_vcvt_Vhf(hmg_load(bp + p1_off));
                const HVX_Vector y0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(s01), inv0), v_128p5)));
                const HVX_Vector y1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(s01), inv1), v_128p5)));
                const HVX_Vector y2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(s23), inv2), v_128p5)));
                const HVX_Vector y3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(s23), inv3), v_128p5)));
                const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
                const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y3, y2);
                hmg_store(td + (size_t)gd * 2048u,
                          Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(vh23, vh01), v_one_u8));
            }
        }
    } else {
        const HVX_Vector y_pad = Q6_V_vsplat_R(128);
        for (unsigned kh = 0; kh < 2u; ++kh) {
            const uint8_t *ob = kh ? ob_k1_half : ob_k0_half;
            uint8_t *td = tile_dst + (size_t)kh * 32u * 2048u;
            for (unsigned gd = 0; gd < 32u; ++gd) {
                const uint8_t *bp = ob + (size_t)gd * 2048u;
                const HVX_VectorPair s01 = Q6_Wsf_vcvt_Vhf(hmg_load(bp + p0_off));
                const HVX_Vector y0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(s01), inv0), v_128p5)));
                const HVX_Vector y1 = v1 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(s01), inv1), v_128p5))) : y_pad;
                HVX_Vector y2 = y_pad;
                if (v2) {
                    const HVX_VectorPair s23 = Q6_Wsf_vcvt_Vhf(hmg_load(bp + p1_off));
                    y2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(s23), inv2), v_128p5)));
                }
                const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
                const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y_pad, y2);
                hmg_store(td + (size_t)gd * 2048u,
                          Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(vh23, vh01), v_one_u8));
            }
        }
    }
}

static __attribute__((noinline)) void hmg_out_w8pack_pad_quad(uint8_t *tile_dst) {
    const HVX_Vector v_zp_128 = Q6_Vb_vsplat_R((int)0x80);
    for (unsigned kt = 0; kt < 64u; ++kt)
        hmg_store(tile_dst + (size_t)kt * 2048u, v_zp_128);
}

void apx_hmx_gqa_out_w8pack_kh0_range(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                                      unsigned lane, unsigned nlanes) {
    const unsigned n_rt = (p->tokens + 63u) >> 6u;
    const unsigned total = n_rt * 16u;
    const unsigned nh = p->nh;
    float *amax_buf = (float *)(vt + p->sm_off);
    for (unsigned u = lane; u < total; u += nlanes) {
        const unsigned r_base = u << 2u;
        float *dst = amax_buf + r_base;
        if (r_base >= p->tokens) {
            dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f;
            continue;
        }
        const unsigned half = r_base >> 5u;
        const unsigned pp0 = (r_base & 31u) >> 1u;
        const uint8_t *ob0 = vt + p->o_off + (size_t)half * 8u * 4u * 2048u;
        hmg_out_w8pack_pass1_kh(ob0, pp0, (r_base + 1u) < p->tokens,
                                (r_base + 2u) < p->tokens, (r_base + 3u) < p->tokens, dst);
        (void)nh;
    }
}

void apx_hmx_gqa_out_w8pack_kh1_range(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                                      unsigned lane, unsigned nlanes) {
    const unsigned n_rt = (p->tokens + 63u) >> 6u;
    const unsigned total = n_rt * 16u;
    const unsigned nh = p->nh;
    uint8_t *act_vtcm = vt;
    float *da_vtcm = (float *)(vt + (size_t)n_rt * 64u * 2048u);
    const float *amax_buf = (const float *)(vt + p->sm_off);
    const float inv127 = 1.0f / 127.0f;
    for (unsigned u = lane; u < total; u += nlanes) {
        const unsigned i = u >> 4u;
        const unsigned rg = u & 15u;
        const unsigned r_base = u << 2u;
        uint8_t *tile_dst = act_vtcm + (size_t)i * 64u * 2048u + rg * 128u;
        float *da_dst = da_vtcm + r_base;
        if (r_base >= p->tokens) {
            da_dst[0] = 0.0f; da_dst[1] = 0.0f; da_dst[2] = 0.0f; da_dst[3] = 0.0f;
            hmg_out_w8pack_pad_quad(tile_dst);
            continue;
        }
        const int v1 = (r_base + 1u) < p->tokens;
        const int v2 = (r_base + 2u) < p->tokens;
        const int v3 = (r_base + 3u) < p->tokens;
        const unsigned half = r_base >> 5u;
        const unsigned pp0 = (r_base & 31u) >> 1u;
        const uint8_t *ob0 = vt + p->o_off + (size_t)half * 32u * 2048u;
        const uint8_t *ob1 = vt + p->o_off + (size_t)(nh + half) * 32u * 2048u;
        float amax1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        hmg_out_w8pack_pass1_kh(ob1, pp0, v1, v2, v3, amax1);
        const float *a0 = amax_buf + r_base;
        float amax[4];
        amax[0] = a0[0] > amax1[0] ? a0[0] : amax1[0];
        amax[1] = a0[1] > amax1[1] ? a0[1] : amax1[1];
        amax[2] = a0[2] > amax1[2] ? a0[2] : amax1[2];
        amax[3] = a0[3] > amax1[3] ? a0[3] : amax1[3];
        da_dst[0] = amax[0] * inv127;
        da_dst[1] = amax[1] * inv127;
        da_dst[2] = amax[2] * inv127;
        da_dst[3] = amax[3] * inv127;
        hmg_out_w8pack_pass2_quad(ob0, ob1, pp0, tile_dst, amax, v1, v2, v3);
    }
}

void apx_hmx_gqa_out_w8pack_range(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                                  unsigned lane, unsigned nlanes) {
    apx_hmx_gqa_out_w8pack_kh0_range(vt, p, lane, nlanes);
    apx_hmx_gqa_out_w8pack_kh1_range(vt, p, lane, nlanes);
}

/* ==== HMX GQA END ==== */

/* ==== VTCM-Tiled UDMA-Overlapped HMX FlashAttention-2 & FlashDecoding ==== */
static inline float hmg_exp_neg_scalar(float d) {
    if (d <= -80.0f) return 0.0f;
    const float y = d * 1.4426950408889634f;
    const float magic = 12582912.0f;
    const float z = y + magic;
    const float nf = z - magic;
    const float r = d - nf * 0.6931471805599453f;
    float p = 0.041666668f * r + 0.16666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const int32_t ki = (int32_t)nf;
    int32_t pi;
    __builtin_memcpy(&pi, &p, 4);
    pi += (ki << 23);
    float out;
    __builtin_memcpy(&out, &pi, 4);
    return out;
}

int apx_hmx_flash_plan(unsigned hq, unsigned hk, unsigned d, unsigned pos0,
                       unsigned tokens, unsigned x_stride, unsigned out_stride,
                       size_t vtcm_cap, unsigned lanes,
                       struct apx_hmx_flash_plan *p) {
    if (!p || hq != 16u || hk != 2u || d != 128u || tokens < 2u ||
        tokens > 512u || !lanes || lanes > 6u ||
        (pos0 + tokens <= 512u && tokens <= 256u))
        return 1;
    if ((x_stride & 31u) || (out_stride & 31u) || x_stride < 2048u || out_stride < 2048u)
        return 1;
    const unsigned nh = (tokens + 31u) >> 5u;
    const unsigned sub_nh = (nh == 2u) ? 1u
        : ((nh <= APX_HMX_FLASH_SUB_NH) ? nh : APX_HMX_FLASH_SUB_NH);
    const unsigned b_kv = (tokens > 256u)
        ? APX_HMX_FLASH_PREFILL_BKV_512 : APX_HMX_FLASH_PREFILL_BKV;
    const unsigned b_nblk = (tokens > 256u)
        ? APX_HMX_FLASH_PREFILL_BNBLK_512 : APX_HMX_FLASH_PREFILL_BNBLK;
    const unsigned ml_bytes = (2u * nh * 8u * 32u * 4u + 127u) & ~127u;
    const size_t q_bytes = (size_t)2u * nh * 8u * 8192u;
    const unsigned q_top_off = (tokens > 256u) ? 6291456u : 7340032u;
    const size_t q_top_max = 8388608u - (size_t)q_top_off;
    size_t off = 0x800u;
    if (vtcm_cap >= 8388608u && q_bytes <= q_top_max) {
        p->q_off = q_top_off;
    } else {
        p->q_off = (unsigned)off; off += q_bytes;
    }
    p->k_off = (unsigned)off; off += (size_t)2u * b_nblk * 4u * 2048u;
    p->v_off = (unsigned)off; off += (size_t)2u * 4u * b_nblk * 2048u;
    p->sp_off[0] = (unsigned)off; off += (size_t)sub_nh * 8u * b_nblk * 2048u;
    p->sp_off[1] = (unsigned)off; off += (size_t)sub_nh * 8u * b_nblk * 2048u;
    p->o_off[0] = (unsigned)off; off += (size_t)sub_nh * 8u * 4u * 2048u;
    p->o_off[1] = (unsigned)off; off += (size_t)sub_nh * 8u * 4u * 2048u;
    p->oacc_off = (unsigned)off; off += (size_t)2u * nh * 8u * 4u * 2048u;
    p->raw_k_off[0] = (unsigned)off; off += (size_t)b_kv * 512u;
    p->raw_k_off[1] = p->raw_k_off[0];
    p->raw_v_off[0] = (unsigned)off; off += (size_t)b_kv * 512u;
    p->raw_v_off[1] = p->raw_v_off[0];
    off = (off + 127u) & ~(size_t)127u;
    p->m_off = (unsigned)off; off += ml_bytes;
    p->l_off = (unsigned)off; off += ml_bytes;
    p->a_off = (unsigned)off; off += ml_bytes;
    p->b_off = (unsigned)off; off += ml_bytes;
    p->sm_off = 0u;
    const size_t limit = (vtcm_cap >= 8388608u && p->q_off == q_top_off)
                             ? (size_t)p->q_off
                             : (vtcm_cap & ~(size_t)127u);
    if (off > limit) return 1;
    p->hq = hq; p->hk = hk; p->d = d; p->pos0 = pos0; p->tokens = tokens;
    p->x_stride = x_stride; p->out_stride = out_stride;
    p->maxvis = pos0 + tokens; p->nh = nh; p->sub_nh = sub_nh;
    p->group = 8u; p->lanes = lanes;
    p->b_kv = b_kv; p->b_nblk = b_nblk; p->ml_bytes = ml_bytes;
    return 0;
}

int apx_hmx_flash_decode_plan(unsigned hq, unsigned hk, unsigned d,
                              unsigned visible, size_t vtcm_cap, unsigned lanes,
                              struct apx_hmx_flash_plan *p) {
    if (!p || hq != 16u || hk != 2u || d != 128u || visible <= 512u ||
        !lanes || lanes > 6u)
        return 1;
    const unsigned b_kv = APX_HMX_FLASH_DEC_BKV;
    const unsigned b_nblk = APX_HMX_FLASH_DEC_BNBLK;
    const unsigned ml_bytes = 128u;
    size_t off = 0x800u;
    p->q_off = (unsigned)off; off += (size_t)2u * 4u * 2048u;
    p->k_off = (unsigned)off; off += (size_t)2u * b_nblk * 4u * 2048u;
    p->v_off = (unsigned)off; off += (size_t)2u * 4u * b_nblk * 2048u;
    p->sp_off[0] = (unsigned)off; off += (size_t)2u * b_nblk * 2048u;
    p->sp_off[1] = 0u;
    p->o_off[0] = (unsigned)off; off += (size_t)2u * 4u * 2048u;
    p->o_off[1] = 0u;
    p->oacc_off = (unsigned)off; off += (size_t)2u * 4u * 4u * 256u;
    p->raw_k_off[0] = (unsigned)off; off += (size_t)b_kv * 512u;
    p->raw_k_off[1] = (unsigned)off; off += (size_t)b_kv * 512u;
    p->raw_v_off[0] = (unsigned)off; off += (size_t)b_kv * 512u;
    p->raw_v_off[1] = (unsigned)off; off += (size_t)b_kv * 512u;
    off = (off + 127u) & ~(size_t)127u;
    p->m_off = (unsigned)off; off += ml_bytes;
    p->l_off = (unsigned)off; off += ml_bytes;
    p->a_off = (unsigned)off; off += ml_bytes;
    p->b_off = (unsigned)off; off += ml_bytes;
    p->sm_off = 0u;
    if (off > (vtcm_cap & ~(size_t)127u)) return 1;
    p->hq = hq; p->hk = hk; p->d = d; p->pos0 = visible - 1u; p->tokens = 1u;
    p->x_stride = 2048u; p->out_stride = 2048u;
    p->maxvis = visible; p->nh = 1u; p->sub_nh = 1u;
    p->group = 8u; p->lanes = lanes;
    p->b_kv = b_kv; p->b_nblk = b_nblk; p->ml_bytes = ml_bytes;
    return 0;
}

static __attribute__((noinline)) void hmg_flash_prep_q_unit(
    uint8_t *vt, const struct apx_hmx_flash_plan *p, const float *q,
    unsigned kh, unsigned g, unsigned half) {
    const unsigned h = kh * 8u + g;
    uint8_t *qd = vt + p->q_off + (size_t)((kh * p->nh + half) * 8u + g) * 8192u;
    const HVX_Vector zero = Q6_V_vzero();
    /* Pre-scale Q by (1/sqrt(128)) * log2(e) so QK^T scores are directly in log2 units. */
    const HVX_Vector sl2e = hmg_splatf(0.127517993f);
    for (unsigned pp = 0; pp < 16u; ++pp) {
        const unsigned t0 = half * 32u + 2u * pp, t1 = t0 + 1u;
        if (t0 + 2u < p->tokens)
            hmg_l2fetch(q + (size_t)(t0 + 2u) * p->x_stride + (size_t)h * 128u,
                        512u, p->x_stride * 4u, 2u);
        const float *q0 = q + (size_t)t0 * p->x_stride + (size_t)h * 128u;
        const float *q1 = q + (size_t)t1 * p->x_stride + (size_t)h * 128u;
        const int act0 = t0 < p->tokens, act1 = t1 < p->tokens;
        for (unsigned kt = 0; kt < 4u; ++kt) {
            const HVX_Vector v0 = act0 ? Q6_Vsf_vmpy_VsfVsf(hmg_load(q0 + kt * 32u), sl2e) : zero;
            const HVX_Vector v1 = act1 ? Q6_Vsf_vmpy_VsfVsf(hmg_load(q1 + kt * 32u), sl2e) : zero;
            hmg_store(qd + (size_t)kt * 2048u + (size_t)pp * 128u,
                      Q6_Vhf_vcvt_VsfVsf(v0, v1));
        }
    }
}

void apx_hmx_flash_prep_q_range(uint8_t *vt, const struct apx_hmx_flash_plan *p,
                                const float *q, unsigned u0, unsigned u1) {
    const unsigned nh = p->nh;
    const unsigned total = 16u * nh;
    if (u1 > total) u1 = total;
    if (u0 >= u1) return;
    unsigned kh = 0u, g = 0u, half = 0u;
    unsigned rem = u0;
    const unsigned per_kh = 8u * nh;
    while (rem >= per_kh) { rem -= per_kh; ++kh; }
    while (rem >= nh) { rem -= nh; ++g; }
    half = rem;
    for (unsigned u = u0; u < u1; ++u) {
        hmg_flash_prep_q_unit(vt, p, q, kh, g, half);
        if (++half == nh) {
            half = 0u;
            if (++g == 8u) { g = 0u; ++kh; }
        }
    }
}

static inline void hmg_tr16_inplace(HVX_Vector v[16]) {
#define HMG_TR16_STAGE(D) do { \
        for (unsigned g = 0; g < 16u; g += 2u * (D)) { \
            for (unsigned i = 0; i < (D); ++i) { \
                const HVX_VectorPair pr = \
                    Q6_W_vdeal_VVR(v[g + i + (D)], v[g + i], 4u * (D)); \
                v[g + i] = Q6_V_lo_W(pr); \
                v[g + i + (D)] = Q6_V_hi_W(pr); \
            } \
        } \
    } while (0)
    HMG_TR16_STAGE(8u);
    HMG_TR16_STAGE(4u);
    HMG_TR16_STAGE(2u);
    HMG_TR16_STAGE(1u);
#undef HMG_TR16_STAGE
}

static __attribute__((noinline)) void hmg_tr16_inplace_mem(uint8_t *kdh) {
    HVX_Vector v[16];
    for (unsigned i = 0; i < 16u; ++i)
        v[i] = hmg_load(kdh + (size_t)i * 128u);
    hmg_tr16_inplace(v);
    for (unsigned i = 0; i < 16u; ++i)
        hmg_store(kdh + (size_t)i * 128u, v[i]);
}

static __attribute__((noinline)) void hmg_flash_prep_k_tile(
    const uint8_t *raw_k, uint8_t *kd, unsigned kh, unsigned ct, unsigned klen) {
    const uint8_t *kb = raw_k + (size_t)kh * 256u;
    const unsigned base_p = ct * 32u;
    if (base_p + 32u <= klen) {
        const uint8_t *src = kb + (size_t)base_p * 512u;
#pragma clang loop unroll(disable)
        for (unsigned h = 0; h < 2u; ++h) {
            const uint8_t *sh = src + (size_t)h * 128u;
            uint8_t *kd0 = kd + (size_t)(h * 2u) * 2048u;
            uint8_t *kd1 = kd0 + 2048u;
            /* Stream D=16 stage directly to VTCM so each 16-row half transposes in-place (<=16 HVX regs). */
#pragma clang loop unroll(disable)
            for (unsigned i = 0; i < 16u; ++i) {
                const HVX_Vector lo = hmg_load(sh + (size_t)i * 512u);
                const HVX_Vector hi = hmg_load(sh + (size_t)(i + 16u) * 512u);
                const HVX_VectorPair pr = Q6_W_vdeal_VVR(hi, lo, 64);
                hmg_store(kd0 + (size_t)i * 128u, Q6_V_lo_W(pr));
                hmg_store(kd1 + (size_t)i * 128u, Q6_V_hi_W(pr));
            }
#pragma clang loop unroll(disable)
            for (unsigned hb = 0; hb < 2u; ++hb)
                hmg_tr16_inplace_mem(hb ? kd1 : kd0);
        }
    } else {
        const HVX_Vector zero = Q6_V_vzero();
#pragma clang loop unroll(disable)
        for (unsigned h = 0; h < 2u; ++h) {
            uint8_t *kd0 = kd + (size_t)(h * 2u) * 2048u;
            uint8_t *kd1 = kd0 + 2048u;
#pragma clang loop unroll(disable)
            for (unsigned i = 0; i < 16u; ++i) {
                const unsigned p0 = base_p + i;
                const unsigned p1 = p0 + 16u;
                const HVX_Vector lo = (p0 < klen)
                    ? hmg_load(kb + (size_t)p0 * 512u + (size_t)h * 128u) : zero;
                const HVX_Vector hi = (p1 < klen)
                    ? hmg_load(kb + (size_t)p1 * 512u + (size_t)h * 128u) : zero;
                const HVX_VectorPair pr = Q6_W_vdeal_VVR(hi, lo, 64);
                hmg_store(kd0 + (size_t)i * 128u, Q6_V_lo_W(pr));
                hmg_store(kd1 + (size_t)i * 128u, Q6_V_hi_W(pr));
            }
#pragma clang loop unroll(disable)
            for (unsigned hb = 0; hb < 2u; ++hb)
                hmg_tr16_inplace_mem(hb ? kd1 : kd0);
        }
    }
}

void apx_hmx_flash_prep_k_range(uint8_t *vt, const struct apx_hmx_flash_plan *p,
                                unsigned raw_idx, unsigned klen, unsigned kh_sel,
                                unsigned u0, unsigned u1) {
    const unsigned k_nblk = (klen + 31u) >> 5u;
    const unsigned bnblk = p->b_nblk;
    const unsigned total = (kh_sel < 2u) ? k_nblk : (2u * k_nblk);
    if (u1 > total) u1 = total;
    if (u0 >= u1) return;
    const uint8_t *raw_k = vt + p->raw_k_off[raw_idx & 1u];
    unsigned kh = (kh_sel < 2u) ? kh_sel : ((u0 >= k_nblk) ? 1u : 0u);
    unsigned ct = (kh_sel < 2u) ? u0 : ((u0 >= k_nblk) ? (u0 - k_nblk) : u0);
    for (unsigned u = u0; u < u1; ++u) {
        uint8_t *kd = vt + p->k_off + (size_t)(kh * bnblk + ct) * 4u * 2048u;
        hmg_flash_prep_k_tile(raw_k, kd, kh, ct, klen);
        if (++ct == k_nblk) { ct = 0u; ++kh; }
    }
}

static __attribute__((noinline)) void hmg_flash_prep_v_tile(
    const uint8_t *raw_v, uint8_t *vd, unsigned kh, unsigned kt, unsigned klen, unsigned bnblk) {
    const uint8_t *vb = raw_v + (size_t)kh * 256u;
    const unsigned base_p = kt * 32u;
    if (base_p + 32u <= klen) {
        const uint8_t *src = vb + (size_t)base_p * 512u;
        for (unsigned c = 0; c < 16u; ++c) {
            const uint8_t *r0 = src + (size_t)(2u * c) * 512u;
            const uint8_t *r1 = r0 + 512u;
            const HVX_Vector a01 = hmg_load(r0);
            const HVX_Vector a23 = hmg_load(r0 + 128u);
            const HVX_Vector b01 = hmg_load(r1);
            const HVX_Vector b23 = hmg_load(r1 + 128u);
            const HVX_VectorPair pr01 = Q6_W_vshuff_VVR(b01, a01, -2);
            const HVX_VectorPair pr23 = Q6_W_vshuff_VVR(b23, a23, -2);
            const size_t co = (size_t)c * 128u;
            hmg_store(vd + (size_t)(0u * bnblk + kt) * 2048u + co, Q6_V_lo_W(pr01));
            hmg_store(vd + (size_t)(1u * bnblk + kt) * 2048u + co, Q6_V_hi_W(pr01));
            hmg_store(vd + (size_t)(2u * bnblk + kt) * 2048u + co, Q6_V_lo_W(pr23));
            hmg_store(vd + (size_t)(3u * bnblk + kt) * 2048u + co, Q6_V_hi_W(pr23));
        }
    } else {
        const HVX_Vector zero = Q6_V_vzero();
        for (unsigned c = 0; c < 16u; ++c) {
            const unsigned p0 = base_p + 2u * c, p1 = p0 + 1u;
            const HVX_Vector a01 = (p0 < klen) ? hmg_load(vb + (size_t)p0 * 512u) : zero;
            const HVX_Vector a23 = (p0 < klen) ? hmg_load(vb + (size_t)p0 * 512u + 128u) : zero;
            const HVX_Vector b01 = (p1 < klen) ? hmg_load(vb + (size_t)p1 * 512u) : zero;
            const HVX_Vector b23 = (p1 < klen) ? hmg_load(vb + (size_t)p1 * 512u + 128u) : zero;
            const HVX_VectorPair pr01 = Q6_W_vshuff_VVR(b01, a01, -2);
            const HVX_VectorPair pr23 = Q6_W_vshuff_VVR(b23, a23, -2);
            const size_t co = (size_t)c * 128u;
            hmg_store(vd + (size_t)(0u * bnblk + kt) * 2048u + co, Q6_V_lo_W(pr01));
            hmg_store(vd + (size_t)(1u * bnblk + kt) * 2048u + co, Q6_V_hi_W(pr01));
            hmg_store(vd + (size_t)(2u * bnblk + kt) * 2048u + co, Q6_V_lo_W(pr23));
            hmg_store(vd + (size_t)(3u * bnblk + kt) * 2048u + co, Q6_V_hi_W(pr23));
        }
    }
}

void apx_hmx_flash_prep_v_range(uint8_t *vt, const struct apx_hmx_flash_plan *p,
                                unsigned raw_v_idx, unsigned klen, unsigned kh_sel,
                                unsigned u0, unsigned u1) {
    const unsigned k_nblk = (klen + 31u) >> 5u;
    const unsigned bnblk = p->b_nblk;
    const unsigned total = (kh_sel < 2u) ? k_nblk : (2u * k_nblk);
    if (u1 > total) u1 = total;
    if (u0 >= u1) return;
    const uint8_t *raw_v = vt + p->raw_v_off[raw_v_idx & 1u];
    unsigned kh = (kh_sel < 2u) ? kh_sel : ((u0 >= k_nblk) ? 1u : 0u);
    unsigned kt = (kh_sel < 2u) ? u0 : ((u0 >= k_nblk) ? (u0 - k_nblk) : u0);
    for (unsigned u = u0; u < u1; ++u) {
        uint8_t *vd = vt + p->v_off + (size_t)kh * 4u * bnblk * 2048u;
        hmg_flash_prep_v_tile(raw_v, vd, kh, kt, klen, bnblk);
        if (++kt == k_nblk) { kt = 0u; ++kh; }
    }
}

static const _Alignas(128) int16_t hmg_lane_id_h[64] = {
    0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7,
    8,8, 9,9, 10,10, 11,11, 12,12, 13,13, 14,14, 15,15,
    16,16, 17,17, 18,18, 19,19, 20,20, 21,21, 22,22, 23,23,
    24,24, 25,25, 26,26, 27,27, 28,28, 29,29, 30,30, 31,31,
};

static inline void hmg_online_update_pair(
    float m_blk0, float l_blk0, float m_blk1, float l_blk1,
    int is_first_block, int act0, int act1,
    float *m0, float *l0, float *a0, float *b0,
    float *m1, float *l1, float *a1, float *b1) {
    /* m_blk is in log2 units (Q pre-scaled by scale * log2(e)); multiply by ln(2). */
    const float scale = 0.6931471805599453f;
    if (is_first_block) {
        if (act0) {
            *m0 = m_blk0;
            *l0 = l_blk0;
            *a0 = 0.0f;
            *b0 = 1.0f;
        } else if (a0) {
            *a0 = 1.0f;
            *b0 = 0.0f;
        }
        if (act1) {
            *m1 = m_blk1;
            *l1 = l_blk1;
            *a1 = 0.0f;
            *b1 = 1.0f;
        } else if (a1) {
            *a1 = 1.0f;
            *b1 = 0.0f;
        }
        return;
    }
    if (act0) {
        const float l_old = *l0;
        if (l_old > 0.0f) {
            const float m_old = *m0;
            if (m_blk0 <= m_old) {
                const float eb = hmg_exp_neg_scalar((m_blk0 - m_old) * scale);
                *l0 = l_old + l_blk0 * eb;
                *a0 = 1.0f;
                *b0 = eb;
            } else {
                const float ea = hmg_exp_neg_scalar((m_old - m_blk0) * scale);
                *m0 = m_blk0;
                *l0 = l_old * ea + l_blk0;
                *a0 = ea;
                *b0 = 1.0f;
            }
        } else {
            *m0 = m_blk0;
            *l0 = l_blk0;
            *a0 = 0.0f;
            *b0 = 1.0f;
        }
    } else if (a0) {
        *a0 = 1.0f;
        *b0 = 0.0f;
    }
    if (act1) {
        const float l_old = *l1;
        if (l_old > 0.0f) {
            const float m_old = *m1;
            if (m_blk1 <= m_old) {
                const float eb = hmg_exp_neg_scalar((m_blk1 - m_old) * scale);
                *l1 = l_old + l_blk1 * eb;
                *a1 = 1.0f;
                *b1 = eb;
            } else {
                const float ea = hmg_exp_neg_scalar((m_old - m_blk1) * scale);
                *m1 = m_blk1;
                *l1 = l_old * ea + l_blk1;
                *a1 = ea;
                *b1 = 1.0f;
            }
        } else {
            *m1 = m_blk1;
            *l1 = l_blk1;
            *a1 = 0.0f;
            *b1 = 1.0f;
        }
    } else if (a1) {
        *a1 = 1.0f;
        *b1 = 0.0f;
    }
}

static inline int32_t hmg_reduce_sum_qf16_pack(HVX_Vector sum_qf16) {
    sum_qf16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf16, Q6_V_vror_VR(sum_qf16, 64));
    sum_qf16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf16, Q6_V_vror_VR(sum_qf16, 32));
    sum_qf16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf16, Q6_V_vror_VR(sum_qf16, 16));
    sum_qf16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf16, Q6_V_vror_VR(sum_qf16, 8));
    sum_qf16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf16, Q6_V_vror_VR(sum_qf16, 4));
    return Q6_R_vextract_VR(Q6_Vhf_equals_Vqf16(sum_qf16), 0);
}

static inline uint16_t hmg_f32_to_f16(float x) {
    uint32_t b;
    __builtin_memcpy(&b, &x, 4);
    const uint32_t sign = (b >> 16u) & 0x8000u;
    if ((b & 0x7fffffffu) > 0x7f800000u) return (uint16_t)(sign | 0x7e00u);
    int32_t exp = (int32_t)((b >> 23u) & 0xffu) - 127 + 15;
    const uint32_t mant = b & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        const uint32_t m = 0x800000u | mant;
        const unsigned sh = (unsigned)(14 - exp);
        return (uint16_t)(sign | ((m + (1u << (sh - 1u))) >> sh));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    uint32_t h = sign | (((uint32_t)exp << 10u) + ((mant + 0x1000u) >> 13u));
    if ((h & 0x7fffu) > 0x7bffu) h = sign | 0x7bffu;
    return (uint16_t)h;
}

static inline HVX_Vector hmg_vrcp_sf(HVX_Vector s) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_VectorPred pos = Q6_Q_vcmp_gt_VsfVsf(s, zero);
    const HVX_Vector two_sf = Q6_V_vsplat_R(0x40000000);
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R((int)0x7ef311c3u), s);
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y,
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(two_sf, Q6_Vsf_vmpy_VsfVsf(s, y)))));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y,
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(two_sf, Q6_Vsf_vmpy_VsfVsf(s, y)))));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y,
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(two_sf, Q6_Vsf_vmpy_VsfVsf(s, y)))));
    return Q6_V_vmux_QVV(pos, y, zero);
}

static inline HVX_Vector hmg_exp2_w4_sf(HVX_Vector d) {
    const HVX_Vector neg126_sf = Q6_V_vsplat_R((int)0xc2fc0000u);
    const HVX_Vector magic_sf  = Q6_V_vsplat_R((int)0x4b400000u);
    const HVX_Vector c4_sf     = Q6_V_vsplat_R((int)0x3c1d955bu);
    const HVX_Vector c3_sf     = Q6_V_vsplat_R((int)0x3d635847u);
    const HVX_Vector c2_sf     = Q6_V_vsplat_R((int)0x3e75fdf0u);
    const HVX_Vector c1_sf     = Q6_V_vsplat_R((int)0x3f317218u);
    const HVX_Vector one_sf    = Q6_V_vsplat_R((int)0x3f800000u);
    const HVX_Vector dc = Q6_Vsf_vfmax_VsfVsf(d, neg126_sf);
    const HVX_Vector z = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(dc, magic_sf));
    const HVX_Vector nf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(z, magic_sf));
    const HVX_Vector f = Q6_Vqf32_vsub_VsfVsf(dc, nf);
    const HVX_Vector f_sf = Q6_Vsf_equals_Vqf32(f);
    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(f_sf, c4_sf), c3_sf);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), c2_sf);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), c1_sf);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), one_sf);
    return Q6_Vw_vadd_VwVw(Q6_Vsf_equals_Vqf32(p), Q6_Vw_vasl_VwR(z, 23));
}

static inline void hmg_copy64_bytes(uint16_t *restrict dst, const uint16_t *restrict src) {
    const uint64_t *s = (const uint64_t *)src;
    uint64_t *d = (uint64_t *)dst;
    for (unsigned i = 0; i < 8u; ++i) d[i] = s[i];
}

static __attribute__((noinline)) void hmg_flash_online_vec32(
    const uint32_t *restrict ml_hf,
    float *restrict mb_p, float *restrict lb_p,
    uint16_t *restrict ab_hf, uint16_t *restrict bb_hf,
    unsigned cnt_pairs, int is_first_block) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one_sf = Q6_V_vsplat_R((int)0x3f800000u);
    const HVX_Vector eight_sf = hmg_splatf(8.0f);
    const HVX_VectorPair wp = Q6_Wsf_vcvt_Vhf(hmg_load(ml_hf));
    const HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_V_hi_W(wp), Q6_V_lo_W(wp), -4);
    const HVX_Vector m_blk = Q6_V_lo_W(sh);
    /* vlut16 bakes * 0.125 into P before sum; scale back by 8.0 so lb[] matches
     * hmg_flash_soft_pair and FlashDecoding. */
    const HVX_Vector l_blk = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sh), eight_sf);

    if (cnt_pairs == 16u) {
        const HVX_VectorPred act_q = Q6_Q_vcmp_gt_VsfVsf(l_blk, zero);
        if (is_first_block) {
            const HVX_Vector safe_l = Q6_V_vmux_QVV(act_q, l_blk, one_sf);
            const HVX_Vector inv_l = hmg_vrcp_sf(safe_l);
            const HVX_Vector bn = Q6_Vsf_vmpy_VsfVsf(eight_sf, inv_l);
            const HVX_Vector raw_ab = Q6_Vhf_vcvt_VsfVsf(zero, bn);
            const HVX_Vector ab_bh = Q6_Vh_vdeal_Vh(
                Q6_V_vmux_QVV(act_q, raw_ab, Q6_V_vsplat_R(0x00003c00)));
            _Alignas(128) uint16_t ab_tmp[64];
            hmg_store(mb_p, Q6_V_vmux_QVV(act_q, m_blk, hmg_splatf(-65504.0f)));
            hmg_store(lb_p, Q6_V_vmux_QVV(act_q, l_blk, zero));
            hmg_store(ab_tmp, ab_bh);
            hmg_copy64_bytes(ab_hf, ab_tmp);
            hmg_copy64_bytes(bb_hf, ab_tmp + 32u);
            return;
        }
        const HVX_Vector m_old = hmg_load(mb_p);
        const HVX_Vector l_old = hmg_load(lb_p);
        const HVX_Vector m_min = Q6_Vsf_vfmin_VsfVsf(m_old, m_blk);
        const HVX_Vector m_new = Q6_Vsf_vfmax_VsfVsf(m_old, m_blk);
        const HVX_Vector e = hmg_exp2_w4_sf(Q6_Vsf_vsub_VsfVsf(m_min, m_new));
        const HVX_VectorPred grew = Q6_Q_vcmp_gt_VsfVsf(m_blk, m_old);
        const HVX_Vector a = Q6_V_vmux_QVV(grew, e, one_sf);
        const HVX_Vector b = Q6_V_vmux_QVV(grew, one_sf, e);
        const HVX_Vector l_old_a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(l_old, a));
        const HVX_Vector l_blk_b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(l_blk, b));
        const HVX_Vector l_new = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(l_old_a, l_blk_b));
        const HVX_Vector safe_l = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(l_new, zero), l_new, one_sf);
        const HVX_Vector inv_l = hmg_vrcp_sf(safe_l);
        const HVX_Vector an = Q6_Vsf_vmpy_VsfVsf(l_old_a, inv_l);
        const HVX_Vector bn = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(eight_sf, b), inv_l);
        const HVX_Vector wfrac = Q6_Vsf_vmpy_VsfVsf(l_blk_b, inv_l);
        const HVX_Vector raw_ab = Q6_Vhf_vcvt_VsfVsf(an, bn);
        const HVX_VectorPred tiny = Q6_Q_and_QQ(
            Q6_Q_not_Q(grew), Q6_Q_vcmp_gt_VsfVsf(hmg_splatf(1e-4f), wfrac));
        const HVX_VectorPred bh_zero = Q6_Q_vcmp_eq_VwVw(Q6_Vuw_vlsr_VuwR(raw_ab, 16), zero);
        const HVX_VectorPred skip_q = Q6_Q_or_QQ(Q6_Q_not_Q(act_q), Q6_Q_or_QQ(tiny, bh_zero));
        const HVX_Vector ab_bh = Q6_Vh_vdeal_Vh(
            Q6_V_vmux_QVV(skip_q, Q6_V_vsplat_R(0x00003c00), raw_ab));
        _Alignas(128) uint16_t ab_tmp[64];
        hmg_store(mb_p, Q6_V_vmux_QVV(skip_q, m_old, m_new));
        hmg_store(lb_p, Q6_V_vmux_QVV(skip_q, l_old, l_new));
        hmg_store(ab_tmp, ab_bh);
        hmg_copy64_bytes(ab_hf, ab_tmp);
        hmg_copy64_bytes(bb_hf, ab_tmp + 32u);
        return;
    }

    const unsigned n = cnt_pairs * 2u;
    _Alignas(128) float mn[32], ln[32], lv[32], av[32], bv[32], wfv[32];
    hmg_store(lv, l_blk);
    if (is_first_block) {
        const HVX_VectorPred act_q = Q6_Q_vcmp_gt_VsfVsf(l_blk, zero);
        const HVX_Vector safe_l = Q6_V_vmux_QVV(act_q, l_blk, one_sf);
        const HVX_Vector inv_l = hmg_vrcp_sf(safe_l);
        const HVX_Vector bn = Q6_Vsf_vmpy_VsfVsf(eight_sf, inv_l);
        hmg_store(mn, m_blk);
        hmg_store(ln, l_blk);
        hmg_store(av, zero);
        hmg_store(bv, bn);
        hmg_store(wfv, one_sf);
    } else {
        _Alignas(128) float mo[32], lo[32];
        for (unsigned i = 0; i < n; ++i) {
            mo[i] = mb_p[i];
            lo[i] = lb_p[i];
        }
        for (unsigned i = n; i < 32u; ++i) {
            mo[i] = 0.0f;
            lo[i] = 1.0f;
        }
        const HVX_Vector m_old = hmg_load(mo);
        const HVX_Vector l_old = hmg_load(lo);
        const HVX_Vector m_min = Q6_Vsf_vfmin_VsfVsf(m_old, m_blk);
        const HVX_Vector m_new = Q6_Vsf_vfmax_VsfVsf(m_old, m_blk);
        const HVX_Vector e = hmg_exp2_w4_sf(Q6_Vsf_vsub_VsfVsf(m_min, m_new));
        const HVX_VectorPred grew = Q6_Q_vcmp_gt_VsfVsf(m_blk, m_old);
        const HVX_Vector a = Q6_V_vmux_QVV(grew, e, one_sf);
        const HVX_Vector b = Q6_V_vmux_QVV(grew, one_sf, e);
        const HVX_Vector l_old_a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(l_old, a));
        const HVX_Vector l_blk_b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(l_blk, b));
        const HVX_Vector l_new = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(l_old_a, l_blk_b));
        const HVX_Vector safe_l = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(l_new, zero), l_new, one_sf);
        const HVX_Vector inv_l = hmg_vrcp_sf(safe_l);
        hmg_store(mn, m_new);
        hmg_store(ln, l_new);
        hmg_store(av, Q6_Vsf_vmpy_VsfVsf(l_old_a, inv_l));
        hmg_store(bv, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(eight_sf, b), inv_l));
        hmg_store(wfv, Q6_Vsf_vmpy_VsfVsf(l_blk_b, inv_l));
    }
    for (unsigned i = 0; i < n; ++i) {
        if (!(lv[i] > 0.0f)) {
            if (is_first_block) {
                mb_p[i] = -65504.0f;
                lb_p[i] = 0.0f;
            }
            ab_hf[i] = 0x3c00u;
            bb_hf[i] = 0u;
            continue;
        }
        if (!is_first_block) {
            const int grew = (mn[i] > mb_p[i]);
            if (!grew && wfv[i] < 1e-4f) {
                ab_hf[i] = 0x3c00u;
                bb_hf[i] = 0u;
                continue;
            }
            const uint16_t bh = hmg_f32_to_f16(bv[i]);
            if (bh == 0u) {
                ab_hf[i] = 0x3c00u;
                bb_hf[i] = 0u;
                continue;
            }
            mb_p[i] = mn[i];
            lb_p[i] = ln[i];
            ab_hf[i] = hmg_f32_to_f16(av[i]);
            bb_hf[i] = bh;
        } else {
            mb_p[i] = mn[i];
            lb_p[i] = ln[i];
            ab_hf[i] = hmg_f32_to_f16(av[i]);
            bb_hf[i] = hmg_f32_to_f16(bv[i]);
        }
    }
}

/* Verified 32-entry FP16 LUT for 0.125 * 2^(k/32) placed at even halfwords
 * (0,2,...,30 for vlut16 group 0; 32,34,...,62 for vlut16 group 1). */
static const _Alignas(128) uint16_t hmg_exp2_lut32_hf[64] = {
    0x3000, 0, 0x3016, 0, 0x302d, 0, 0x3045, 0, 0x305d, 0, 0x3075, 0, 0x308e, 0, 0x30a8, 0,
    0x30c2, 0, 0x30dc, 0, 0x30f8, 0, 0x3114, 0, 0x3130, 0, 0x314d, 0, 0x316b, 0, 0x3189, 0,
    0x31a8, 0, 0x31c8, 0, 0x31e8, 0, 0x3209, 0, 0x322b, 0, 0x324e, 0, 0x3271, 0, 0x3295, 0,
    0x32ba, 0, 0x32e0, 0, 0x3306, 0, 0x332e, 0, 0x3356, 0, 0x337f, 0, 0x33a9, 0, 0x33d4, 0,
};

static inline void hmg_exp2_vlut32_pair(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector max_hf,
    HVX_Vector neg15_hf, HVX_Vector magic47_hf, HVX_Vector c3c00_h,
    HVX_Vector mask1f_b, HVX_Vector lut01,
    HVX_Vector *w0_out, HVX_Vector *w1_out) {
    const HVX_Vector y0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(s0, max_hf));
    const HVX_Vector y1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(s1, max_hf));
    const HVX_Vector t0 = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vadd_VhfVhf(Q6_Vhf_vmax_VhfVhf(y0, neg15_hf), magic47_hf));
    const HVX_Vector t1 = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vadd_VhfVhf(Q6_Vhf_vmax_VhfVhf(y1, neg15_hf), magic47_hf));
    const HVX_Vector idx01 = Q6_V_vand_VV(Q6_Vb_vshuffe_VbVb(t1, t0), mask1f_b);
    HVX_VectorPair lp = Q6_Wh_vlut16_VbVhI(idx01, lut01, 0);
    lp = Q6_Wh_vlut16or_WhVbVhI(lp, idx01, lut01, 1);
    const HVX_Vector edec0 = Q6_Vh_vsub_VhVh(c3c00_h, Q6_V_vand_VV(Q6_Vh_vasl_VhR(t0, 5), c3c00_h));
    const HVX_Vector edec1 = Q6_Vh_vsub_VhVh(c3c00_h, Q6_V_vand_VV(Q6_Vh_vasl_VhR(t1, 5), c3c00_h));
    *w0_out = Q6_Vuh_vsub_VuhVuh_sat(Q6_V_lo_W(lp), edec0);
    *w1_out = Q6_Vuh_vsub_VuhVuh_sat(Q6_V_hi_W(lp), edec1);
}

/* Pure LEAF kernel (0 calls): hardware vlut16 32-entry exp2 with fused * 0.125. */
static __attribute__((noinline)) void hmg_flash_soft_full_chunk(
    uint8_t *restrict sp_g, unsigned wave_nblk, unsigned cnt,
    uint32_t *restrict ml_hf) {
    const HVX_Vector zero       = Q6_V_vzero();
    const HVX_Vector neg15_hf   = Q6_Vh_vsplat_R((int16_t)0xCB80);
    const HVX_Vector magic47_hf = Q6_Vh_vsplat_R(0x51E0);
    const HVX_Vector c3c00_h    = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector mask1f_b   = Q6_Vb_vsplat_R(0x1F);
    const HVX_Vector lut01      = hmg_load(hmg_exp2_lut32_hf);
    for (unsigned k = 0; k < cnt; ++k) {
        uint8_t *restrict sp = sp_g + (size_t)k * 128u;

        /* Pass 1: 2x unrolled FP16 vmax */
        HVX_Vector mx0 = hmg_load(sp);
        HVX_Vector mx1 = hmg_load(sp + 2048u);
        for (unsigned kt = 2u; kt < wave_nblk; kt += 2u) {
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, hmg_load(sp + (size_t)kt * 2048u));
            mx1 = Q6_Vhf_vmax_VhfVhf(mx1, hmg_load(sp + (size_t)(kt + 1u) * 2048u));
        }
        HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(mx0, mx1);
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 64));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 32));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 16));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 8));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 4));
        const int32_t m01 = Q6_R_vextract_VR(mx, 0);
        ml_hf[k] = (uint32_t)m01;
        const HVX_Vector max_hf = Q6_V_vsplat_R(m01);

        /* Pass 2: 2x unrolled vlut16 exp2 (fused * 0.125) + QF16 sum */
        HVX_Vector w00, w01;
        hmg_exp2_vlut32_pair(hmg_load(sp), hmg_load(sp + 2048u), max_hf,
                             neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w00, &w01);
        HVX_Vector sum_a = Q6_Vqf16_vadd_VhfVhf(w00, zero);
        HVX_Vector sum_b = Q6_Vqf16_vadd_VhfVhf(w01, zero);
        hmg_store(sp, w00);
        hmg_store(sp + 2048u, w01);
        for (unsigned kt = 2u; kt < wave_nblk; kt += 2u) {
            const size_t off0 = (size_t)kt * 2048u;
            const size_t off1 = off0 + 2048u;
            HVX_Vector w0, w1;
            hmg_exp2_vlut32_pair(hmg_load(sp + off0), hmg_load(sp + off1), max_hf,
                                 neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w0, &w1);
            sum_a = Q6_Vqf16_vadd_Vqf16Vhf(sum_a, w0);
            sum_b = Q6_Vqf16_vadd_Vqf16Vhf(sum_b, w1);
            hmg_store(sp + off0, w0);
            hmg_store(sp + off1, w1);
        }
        ml_hf[16u + k] = (uint32_t)hmg_reduce_sum_qf16_pack(
            Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, sum_b));
    }
}

/* Pure LEAF 4x-unrolled kernel (0 calls): hardware vlut16 32-entry exp2
 * with fused * 0.125 (2 pairs = 4 tiles per iter, VSPILL=0). */
static __attribute__((noinline)) void hmg_flash_soft_full_chunk4(
    uint8_t *restrict sp_g, unsigned wave_nblk, unsigned cnt,
    uint32_t *restrict ml_hf) {
    const HVX_Vector zero       = Q6_V_vzero();
    const HVX_Vector neg15_hf   = Q6_Vh_vsplat_R((int16_t)0xCB80);
    const HVX_Vector magic47_hf = Q6_Vh_vsplat_R(0x51E0);
    const HVX_Vector c3c00_h    = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector mask1f_b   = Q6_Vb_vsplat_R(0x1F);
    const HVX_Vector lut01      = hmg_load(hmg_exp2_lut32_hf);
    for (unsigned k = 0; k < cnt; ++k) {
        uint8_t *restrict sp = sp_g + (size_t)k * 128u;

        /* Pass 1: 4x unrolled FP16 vmax */
        HVX_Vector mx0 = hmg_load(sp);
        HVX_Vector mx1 = hmg_load(sp + 2048u);
        HVX_Vector mx2 = hmg_load(sp + 4096u);
        HVX_Vector mx3 = hmg_load(sp + 6144u);
        for (unsigned kt = 4u; kt < wave_nblk; kt += 4u) {
            const size_t base = (size_t)kt * 2048u;
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, hmg_load(sp + base));
            mx1 = Q6_Vhf_vmax_VhfVhf(mx1, hmg_load(sp + base + 2048u));
            mx2 = Q6_Vhf_vmax_VhfVhf(mx2, hmg_load(sp + base + 4096u));
            mx3 = Q6_Vhf_vmax_VhfVhf(mx3, hmg_load(sp + base + 6144u));
        }
        HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(
            Q6_Vhf_vmax_VhfVhf(mx0, mx1),
            Q6_Vhf_vmax_VhfVhf(mx2, mx3));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 64));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 32));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 16));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 8));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 4));
        const int32_t m01 = Q6_R_vextract_VR(mx, 0);
        ml_hf[k] = (uint32_t)m01;
        const HVX_Vector max_hf = Q6_V_vsplat_R(m01);

        /* Pass 2: 4x unrolled vlut16 exp2 (fused * 0.125), 2 distinct sum accumulators */
        HVX_Vector sum_a = Q6_Vqf16_vadd_VhfVhf(zero, zero);
        HVX_Vector sum_b = Q6_Vqf16_vsub_VhfVhf(zero, zero);
        __asm__("" : "+v"(sum_a), "+v"(sum_b));
        for (unsigned kt = 0u; kt < wave_nblk; kt += 4u) {
            const size_t off0 = (size_t)kt * 2048u;
            const size_t off1 = off0 + 2048u;
            const size_t off2 = off0 + 4096u;
            const size_t off3 = off0 + 6144u;
            HVX_Vector w0, w1, w2, w3;
            hmg_exp2_vlut32_pair(hmg_load(sp + off0), hmg_load(sp + off1), max_hf,
                                 neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w0, &w1);
            hmg_exp2_vlut32_pair(hmg_load(sp + off2), hmg_load(sp + off3), max_hf,
                                 neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w2, &w3);
            sum_a = Q6_Vqf16_vadd_Vqf16Vhf(sum_a, w0);
            sum_b = Q6_Vqf16_vadd_Vqf16Vhf(sum_b, w1);
            sum_a = Q6_Vqf16_vadd_Vqf16Vhf(sum_a, w2);
            sum_b = Q6_Vqf16_vadd_Vqf16Vhf(sum_b, w3);
            hmg_store(sp + off0, w0);
            hmg_store(sp + off1, w1);
            hmg_store(sp + off2, w2);
            hmg_store(sp + off3, w3);
        }
        ml_hf[16u + k] = (uint32_t)hmg_reduce_sum_qf16_pack(
            Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, sum_b));
    }
}

/* Native v79 FP16/QF16 64-wide full-tile online FlashAttention-2 softmax.
 * Dispatches leaf chunk kernel + 32-wide vectorized HVX online update. */
static __attribute__((noinline)) void hmg_flash_soft_full_range(
    uint8_t *restrict sp_base,
    float *restrict mb, float *restrict lb, uint16_t *restrict ab_hf, uint16_t *restrict bb_hf,
    unsigned nh, unsigned bnblk, unsigned kh, unsigned h0,
    unsigned wave_nblk, int is_first_block, unsigned u0, unsigned u1) {
    const size_t g_stride = (size_t)bnblk * 2048u;
    unsigned hl = u0 >> 7u;
    unsigned r = u0 & 127u;
    unsigned u = u0;
    while (u < u1) {
        const unsigned g = r >> 4u;
        const unsigned pp0 = r & 15u;
        const unsigned rem_g = 16u - pp0;
        const unsigned cnt = (u1 - u < rem_g) ? (u1 - u) : rem_g;
        const unsigned half = h0 + hl;
        uint8_t *restrict sp_g = sp_base + (size_t)(hl * 8u + g) * g_stride + (size_t)pp0 * 128u;
        const unsigned idx_base = ((kh * nh + half) * 8u + g) * 32u + pp0 * 2u;
        _Alignas(128) uint32_t ml_hf[32];
        if (cnt < 16u) hmg_store(ml_hf, Q6_V_vzero());
        if ((wave_nblk & 3u) == 0u && wave_nblk >= 4u)
            hmg_flash_soft_full_chunk4(sp_g, wave_nblk, cnt, ml_hf);
        else
            hmg_flash_soft_full_chunk(sp_g, wave_nblk, cnt, ml_hf);
        hmg_flash_online_vec32(ml_hf, mb + idx_base, lb + idx_base,
                               ab_hf + idx_base, bb_hf + idx_base, cnt, is_first_block);
        u += cnt;
        r += cnt;
        if (r == 128u) { r = 0u; ++hl; }
    }
}

/* 2-Pass Online FlashAttention-2 Softmax (vlut16 FP16/QF16 64-wide, diagonal/tail & decode):
 * eliminates Pass 3, inv_lblk, and `sm` scratch buffer.
 * vlut16 bakes * 0.125 into P_blk directly in FP16 sp; l_blk is scaled back by 8.0. */
static __attribute__((noinline)) void hmg_flash_soft_pair(
    uint8_t *restrict sp, unsigned wave_nblk, unsigned klen,
    unsigned vis_in0, unsigned vis_in1, int act0, int act1, int is_first_block,
    float *m0, float *l0, float *a0, float *b0,
    float *m1, float *l1, float *a1, float *b1) {
    const HVX_Vector zero = Q6_V_vzero();
    if (!act0 && !act1) {
        for (unsigned kt = 0; kt < wave_nblk; ++kt)
            hmg_store(sp + (size_t)kt * 2048u, zero);
        if (a0) { *a0 = 1.0f; *b0 = 0.0f; }
        if (a1) { *a1 = 1.0f; *b1 = 0.0f; }
        return;
    }
    const HVX_Vector neg65504_hf = Q6_Vh_vsplat_R((int16_t)0xFBFF);
    const HVX_Vector neg15_hf    = Q6_Vh_vsplat_R((int16_t)0xCB80);
    const HVX_Vector magic47_hf  = Q6_Vh_vsplat_R(0x51E0);
    const HVX_Vector c3c00_h     = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector mask1f_b    = Q6_Vb_vsplat_R(0x1F);
    const HVX_Vector lut01       = hmg_load(hmg_exp2_lut32_hf);
    const HVX_Vector lane_h      = hmg_load(hmg_lane_id_h);
    const unsigned full_mask = (act0 && act1 && vis_in0 == klen && vis_in1 == klen && (klen & 31u) == 0u);
    HVX_Vector mx = neg65504_hf;
    unsigned fnb = 0u;
    if (full_mask) {
        fnb = wave_nblk;
        const unsigned fnb2 = fnb & ~1u;
        if (fnb2 >= 2u) {
            HVX_Vector mx0 = hmg_load(sp);
            HVX_Vector mx1 = hmg_load(sp + 2048u);
            for (unsigned kt = 2u; kt < fnb2; kt += 2u) {
                mx0 = Q6_Vhf_vmax_VhfVhf(mx0, hmg_load(sp + (size_t)kt * 2048u));
                mx1 = Q6_Vhf_vmax_VhfVhf(mx1, hmg_load(sp + (size_t)(kt + 1u) * 2048u));
            }
            mx = Q6_Vhf_vmax_VhfVhf(mx0, mx1);
            if (fnb & 1u)
                mx = Q6_Vhf_vmax_VhfVhf(mx, hmg_load(sp + (size_t)fnb2 * 2048u));
        } else if (fnb == 1u) {
            mx = hmg_load(sp);
        }
    } else {
        if (act0 && act1) {
            const unsigned minv = vis_in0 < vis_in1 ? vis_in0 : vis_in1;
            fnb = minv >> 5u;
            if (fnb > wave_nblk) fnb = wave_nblk;
            const unsigned fnb2 = fnb & ~1u;
            if (fnb2 >= 2u) {
                HVX_Vector mx0 = hmg_load(sp);
                HVX_Vector mx1 = hmg_load(sp + 2048u);
                for (unsigned kt = 2u; kt < fnb2; kt += 2u) {
                    mx0 = Q6_Vhf_vmax_VhfVhf(mx0, hmg_load(sp + (size_t)kt * 2048u));
                    mx1 = Q6_Vhf_vmax_VhfVhf(mx1, hmg_load(sp + (size_t)(kt + 1u) * 2048u));
                }
                mx = Q6_Vhf_vmax_VhfVhf(mx0, mx1);
                if (fnb & 1u)
                    mx = Q6_Vhf_vmax_VhfVhf(mx, hmg_load(sp + (size_t)fnb2 * 2048u));
            } else if (fnb == 1u) {
                mx = hmg_load(sp);
            }
        }
        for (unsigned kt = fnb; kt < wave_nblk; ++kt) {
            int l0_i = act0 ? ((int)vis_in0 - (int)(kt * 32u)) : 0;
            int l1_i = act1 ? ((int)vis_in1 - (int)(kt * 32u)) : 0;
            if (l0_i < 0) l0_i = 0;
            else if (l0_i > 32) l0_i = 32;
            if (l1_i < 0) l1_i = 0;
            else if (l1_i > 32) l1_i = 32;
            const int32_t lim01 = (int32_t)(((uint32_t)l1_i << 16) | ((uint32_t)l0_i & 0xFFFFu));
            const HVX_VectorPred keep = Q6_Q_vcmp_gt_VhVh(Q6_V_vsplat_R(lim01), lane_h);
            const HVX_Vector s = Q6_V_vmux_QVV(keep, hmg_load(sp + (size_t)kt * 2048u), neg65504_hf);
            mx = Q6_Vhf_vmax_VhfVhf(mx, s);
            hmg_store(sp + (size_t)kt * 2048u, s);
        }
    }
    mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 64));
    mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 32));
    mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 16));
    mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 8));
    mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 4));
    const int32_t m01 = Q6_R_vextract_VR(mx, 0);
    const HVX_Vector max_hf = Q6_V_vsplat_R(m01);
    const HVX_VectorPair m_sf = Q6_Wsf_vcvt_Vhf(max_hf);
    const float m_blk0 = act0 ? hmg_lane0_f(Q6_V_lo_W(m_sf)) : 0.0f;
    const float m_blk1 = act1 ? hmg_lane0_f(Q6_V_hi_W(m_sf)) : 0.0f;

    HVX_Vector sum_qf16 = Q6_Vqf16_vadd_VhfVhf(zero, zero);
    const unsigned fnb2 = fnb & ~1u;
    if (fnb2 >= 2u) {
        HVX_Vector w00, w01;
        hmg_exp2_vlut32_pair(hmg_load(sp), hmg_load(sp + 2048u), max_hf,
                             neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w00, &w01);
        HVX_Vector sum_a = Q6_Vqf16_vadd_VhfVhf(w00, zero);
        HVX_Vector sum_b = Q6_Vqf16_vadd_VhfVhf(w01, zero);
        hmg_store(sp, w00);
        hmg_store(sp + 2048u, w01);
        for (unsigned kt = 2u; kt < fnb2; kt += 2u) {
            const size_t off0 = (size_t)kt * 2048u;
            const size_t off1 = off0 + 2048u;
            HVX_Vector w0, w1;
            hmg_exp2_vlut32_pair(hmg_load(sp + off0), hmg_load(sp + off1), max_hf,
                                 neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w0, &w1);
            sum_a = Q6_Vqf16_vadd_Vqf16Vhf(sum_a, w0);
            sum_b = Q6_Vqf16_vadd_Vqf16Vhf(sum_b, w1);
            hmg_store(sp + off0, w0);
            hmg_store(sp + off1, w1);
        }
        sum_qf16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, sum_b);
        if (fnb & 1u) {
            const size_t off0 = (size_t)fnb2 * 2048u;
            const HVX_Vector s0 = hmg_load(sp + off0);
            HVX_Vector w0, wd;
            hmg_exp2_vlut32_pair(s0, s0, max_hf,
                                 neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w0, &wd);
            sum_qf16 = Q6_Vqf16_vadd_Vqf16Vhf(sum_qf16, w0);
            hmg_store(sp + off0, w0);
        }
    } else if (fnb == 1u) {
        const HVX_Vector s0 = hmg_load(sp);
        HVX_Vector w0, wd;
        hmg_exp2_vlut32_pair(s0, s0, max_hf,
                             neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w0, &wd);
        sum_qf16 = Q6_Vqf16_vadd_VhfVhf(w0, zero);
        hmg_store(sp, w0);
    }
    for (unsigned kt = fnb; kt < wave_nblk; ++kt) {
        int l0_i = act0 ? ((int)vis_in0 - (int)(kt * 32u)) : 0;
        int l1_i = act1 ? ((int)vis_in1 - (int)(kt * 32u)) : 0;
        if (l0_i < 0) l0_i = 0;
        else if (l0_i > 32) l0_i = 32;
        if (l1_i < 0) l1_i = 0;
        else if (l1_i > 32) l1_i = 32;
        const int32_t lim01 = (int32_t)(((uint32_t)l1_i << 16) | ((uint32_t)l0_i & 0xFFFFu));
        const HVX_VectorPred keep = Q6_Q_vcmp_gt_VhVh(Q6_V_vsplat_R(lim01), lane_h);
        const HVX_Vector s_raw = hmg_load(sp + (size_t)kt * 2048u);
        HVX_Vector w_raw, wd;
        hmg_exp2_vlut32_pair(s_raw, s_raw, max_hf,
                             neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w_raw, &wd);
        const HVX_Vector w = Q6_V_vmux_QVV(keep, w_raw, zero);
        sum_qf16 = Q6_Vqf16_vadd_Vqf16Vhf(sum_qf16, w);
        hmg_store(sp + (size_t)kt * 2048u, w);
    }
    const int32_t l01 = hmg_reduce_sum_qf16_pack(sum_qf16);
    const HVX_VectorPair l_sf = Q6_Wsf_vcvt_Vhf(Q6_V_vsplat_R(l01));
    const float l_blk0 = hmg_lane0_f(Q6_V_lo_W(l_sf)) * 8.0f;
    const float l_blk1 = hmg_lane0_f(Q6_V_hi_W(l_sf)) * 8.0f;
    hmg_online_update_pair(m_blk0, l_blk0, m_blk1, l_blk1, is_first_block, act0, act1,
                           m0, l0, a0, b0, m1, l1, a1, b1);
}

/* Pure LEAF causal/tail-block softmax chunk kernel (0 calls): processes cnt pairs
 * with hoisted constants and writes packed FP16 (m0,m1) / (l0,l1) into ml_hf. */
static __attribute__((noinline)) void hmg_flash_soft_causal_chunk(
    uint8_t *restrict sp_g, unsigned hl_nblk, unsigned k0, unsigned klen,
    unsigned pos0, unsigned half, unsigned pp0, unsigned cnt, unsigned tokens,
    uint32_t *restrict ml_hf) {
    const HVX_Vector zero        = Q6_V_vzero();
    const HVX_Vector neg65504_hf = Q6_Vh_vsplat_R((int16_t)0xFBFF);
    const HVX_Vector neg15_hf    = Q6_Vh_vsplat_R((int16_t)0xCB80);
    const HVX_Vector magic47_hf  = Q6_Vh_vsplat_R(0x51E0);
    const HVX_Vector c3c00_h     = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector mask1f_b    = Q6_Vb_vsplat_R(0x1F);
    const HVX_Vector lut01       = hmg_load(hmg_exp2_lut32_hf);
    const HVX_Vector lane_h      = hmg_load(hmg_lane_id_h);
    for (unsigned k = 0; k < cnt; ++k) {
        uint8_t *restrict sp = sp_g + (size_t)k * 128u;
        const unsigned pp = pp0 + k;
        const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
        const unsigned abs0 = pos0 + t0 + 1u, abs1 = pos0 + t1 + 1u;
        const unsigned vis_in0 = (abs0 <= k0) ? 0u : ((abs0 - k0 < klen) ? (abs0 - k0) : klen);
        const unsigned vis_in1 = (abs1 <= k0) ? 0u : ((abs1 - k0 < klen) ? (abs1 - k0) : klen);
        const int act0 = (t0 < tokens) && (vis_in0 > 0u);
        const int act1 = (t1 < tokens) && (vis_in1 > 0u);
        if (!act0 && !act1) {
            for (unsigned kt = 0; kt < hl_nblk; ++kt)
                hmg_store(sp + (size_t)kt * 2048u, zero);
            ml_hf[k] = 0xFBFFFBFFu;
            ml_hf[16u + k] = 0u;
            continue;
        }
        HVX_Vector mx = neg65504_hf;
        unsigned fnb = 0u;
        if (act0 && act1) {
            const unsigned minv = vis_in0 < vis_in1 ? vis_in0 : vis_in1;
            fnb = minv >> 5u;
            if (fnb > hl_nblk) fnb = hl_nblk;
            const unsigned fnb2 = fnb & ~1u;
            if (fnb2 >= 2u) {
                HVX_Vector mx0 = hmg_load(sp);
                HVX_Vector mx1 = hmg_load(sp + 2048u);
                for (unsigned kt = 2u; kt < fnb2; kt += 2u) {
                    mx0 = Q6_Vhf_vmax_VhfVhf(mx0, hmg_load(sp + (size_t)kt * 2048u));
                    mx1 = Q6_Vhf_vmax_VhfVhf(mx1, hmg_load(sp + (size_t)(kt + 1u) * 2048u));
                }
                mx = Q6_Vhf_vmax_VhfVhf(mx0, mx1);
                if (fnb & 1u)
                    mx = Q6_Vhf_vmax_VhfVhf(mx, hmg_load(sp + (size_t)fnb2 * 2048u));
            } else if (fnb == 1u) {
                mx = hmg_load(sp);
            }
        }
        for (unsigned kt = fnb; kt < hl_nblk; ++kt) {
            int l0_i = act0 ? ((int)vis_in0 - (int)(kt * 32u)) : 0;
            int l1_i = act1 ? ((int)vis_in1 - (int)(kt * 32u)) : 0;
            if (l0_i < 0) l0_i = 0; else if (l0_i > 32) l0_i = 32;
            if (l1_i < 0) l1_i = 0; else if (l1_i > 32) l1_i = 32;
            const int32_t lim01 = (int32_t)(((uint32_t)l1_i << 16) | ((uint32_t)l0_i & 0xFFFFu));
            const HVX_VectorPred keep = Q6_Q_vcmp_gt_VhVh(Q6_V_vsplat_R(lim01), lane_h);
            const HVX_Vector s = Q6_V_vmux_QVV(keep, hmg_load(sp + (size_t)kt * 2048u), neg65504_hf);
            mx = Q6_Vhf_vmax_VhfVhf(mx, s);
            hmg_store(sp + (size_t)kt * 2048u, s);
        }
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 64));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 32));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 16));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 8));
        mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, 4));
        const int32_t m01 = Q6_R_vextract_VR(mx, 0);
        ml_hf[k] = (uint32_t)m01;
        const HVX_Vector max_hf = Q6_V_vsplat_R(m01);

        HVX_Vector sum_qf16 = Q6_Vqf16_vadd_VhfVhf(zero, zero);
        const unsigned fnb2 = fnb & ~1u;
        if (fnb2 >= 2u) {
            HVX_Vector w00, w01;
            hmg_exp2_vlut32_pair(hmg_load(sp), hmg_load(sp + 2048u), max_hf,
                                 neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w00, &w01);
            HVX_Vector sum_a = Q6_Vqf16_vadd_VhfVhf(w00, zero);
            HVX_Vector sum_b = Q6_Vqf16_vsub_VhfVhf(w01, zero);
            hmg_store(sp, w00);
            hmg_store(sp + 2048u, w01);
            for (unsigned kt = 2u; kt < fnb2; kt += 2u) {
                const size_t off0 = (size_t)kt * 2048u;
                const size_t off1 = off0 + 2048u;
                HVX_Vector w0, w1;
                hmg_exp2_vlut32_pair(hmg_load(sp + off0), hmg_load(sp + off1), max_hf,
                                     neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w0, &w1);
                sum_a = Q6_Vqf16_vadd_Vqf16Vhf(sum_a, w0);
                sum_b = Q6_Vqf16_vadd_Vqf16Vhf(sum_b, w1);
                hmg_store(sp + off0, w0);
                hmg_store(sp + off1, w1);
            }
            sum_qf16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, sum_b);
            if (fnb & 1u) {
                const size_t off0 = (size_t)fnb2 * 2048u;
                const HVX_Vector s0 = hmg_load(sp + off0);
                HVX_Vector w0, wd;
                hmg_exp2_vlut32_pair(s0, s0, max_hf,
                                     neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w0, &wd);
                sum_qf16 = Q6_Vqf16_vadd_Vqf16Vhf(sum_qf16, w0);
                hmg_store(sp + off0, w0);
            }
        } else if (fnb == 1u) {
            const HVX_Vector s0 = hmg_load(sp);
            HVX_Vector w0, wd;
            hmg_exp2_vlut32_pair(s0, s0, max_hf,
                                 neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w0, &wd);
            sum_qf16 = Q6_Vqf16_vadd_VhfVhf(w0, zero);
            hmg_store(sp, w0);
        }
        for (unsigned kt = fnb; kt < hl_nblk; ++kt) {
            int l0_i = act0 ? ((int)vis_in0 - (int)(kt * 32u)) : 0;
            int l1_i = act1 ? ((int)vis_in1 - (int)(kt * 32u)) : 0;
            if (l0_i < 0) l0_i = 0; else if (l0_i > 32) l0_i = 32;
            if (l1_i < 0) l1_i = 0; else if (l1_i > 32) l1_i = 32;
            const int32_t lim01 = (int32_t)(((uint32_t)l1_i << 16) | ((uint32_t)l0_i & 0xFFFFu));
            const HVX_VectorPred keep = Q6_Q_vcmp_gt_VhVh(Q6_V_vsplat_R(lim01), lane_h);
            const HVX_Vector s_raw = hmg_load(sp + (size_t)kt * 2048u);
            HVX_Vector w_raw, wd;
            hmg_exp2_vlut32_pair(s_raw, s_raw, max_hf,
                                 neg15_hf, magic47_hf, c3c00_h, mask1f_b, lut01, &w_raw, &wd);
            const HVX_Vector w = Q6_V_vmux_QVV(keep, w_raw, zero);
            sum_qf16 = Q6_Vqf16_vadd_Vqf16Vhf(sum_qf16, w);
            hmg_store(sp + (size_t)kt * 2048u, w);
        }
        ml_hf[16u + k] = (uint32_t)hmg_reduce_sum_qf16_pack(sum_qf16);
    }
}

void apx_hmx_flash_soft_range(uint8_t *vt, const struct apx_hmx_flash_plan *p,
                              const struct apx_hmx_flash_wave *w, unsigned lane,
                              unsigned u0, unsigned u1) {
    (void)lane;
    const unsigned nh = p->nh, bnblk = p->b_nblk, kh = w->kh;
    const unsigned total = w->nh_w * 128u;
    if (u1 > total) u1 = total;
    if (u0 >= u1) return;
    float *mb = (float *)(vt + p->m_off);
    float *lb = (float *)(vt + p->l_off);
    uint16_t *ab_hf = (uint16_t *)(vt + p->a_off);
    uint16_t *bb_hf = (uint16_t *)(vt + p->b_off);
    const unsigned k0 = w->k0, klen = w->klen, wave_nblk = w->wave_nblk;
    if (k0 + klen <= p->pos0 + w->h0 * 32u && (klen & 31u) == 0u &&
        wave_nblk >= 2u && (wave_nblk & 1u) == 0u) {
        hmg_flash_soft_full_range(vt + p->sp_off[w->buf], mb, lb, ab_hf, bb_hf,
                                  nh, bnblk, kh, w->h0, wave_nblk, k0 == 0u,
                                  u0, u1);
        return;
    }
    const size_t g_stride = (size_t)bnblk * 2048u;
    unsigned hl = u0 >> 7u;
    unsigned r = u0 & 127u;
    unsigned u = u0;
    while (u < u1) {
        const unsigned g = r >> 4u;
        const unsigned pp0 = r & 15u;
        const unsigned half = w->h0 + hl;
        const unsigned rem_g = 16u - pp0;
        const unsigned cnt = (u1 - u < rem_g) ? (u1 - u) : rem_g;
        uint8_t *restrict sp_g = vt + p->sp_off[w->buf] +
            (size_t)(hl * 8u + g) * g_stride + (size_t)pp0 * 128u;
        const unsigned idx_base = ((kh * nh + half) * 8u + g) * 32u + pp0 * 2u;
        unsigned vis_end = p->pos0 + (half + 1u) * 32u;
        if (vis_end > p->maxvis) vis_end = p->maxvis;
        if (vis_end <= k0) {
            for (unsigned k = 0; k < cnt; ++k) {
                const unsigned t0 = half * 32u + (pp0 + k) * 2u;
                if (t0 < p->tokens) { ab_hf[idx_base + k * 2u] = 0x3c00u; bb_hf[idx_base + k * 2u] = 0u; }
                if (t0 + 1u < p->tokens) { ab_hf[idx_base + k * 2u + 1u] = 0x3c00u; bb_hf[idx_base + k * 2u + 1u] = 0u; }
            }
        } else {
            unsigned hl_nblk = (vis_end - k0 + 31u) >> 5u;
            if (hl_nblk > wave_nblk) hl_nblk = wave_nblk;
            _Alignas(128) uint32_t ml_hf[32];
            if (cnt < 16u) hmg_store(ml_hf, Q6_V_vzero());
            if (k0 + klen <= p->pos0 + half * 32u && (klen & 31u) == 0u &&
                hl_nblk >= 2u && (hl_nblk & 1u) == 0u) {
                if ((hl_nblk & 3u) == 0u && hl_nblk >= 4u)
                    hmg_flash_soft_full_chunk4(sp_g, hl_nblk, cnt, ml_hf);
                else
                    hmg_flash_soft_full_chunk(sp_g, hl_nblk, cnt, ml_hf);
            } else {
                hmg_flash_soft_causal_chunk(sp_g, hl_nblk, k0, klen, p->pos0,
                                            half, pp0, cnt, p->tokens, ml_hf);
            }
            hmg_flash_online_vec32(ml_hf, mb + idx_base, lb + idx_base,
                                   ab_hf + idx_base, bb_hf + idx_base, cnt, k0 == 0u);
        }
        u += cnt;
        r += cnt;
        if (r == 128u) { r = 0u; ++hl; }
    }
}

void apx_hmx_flash_oacc_range(uint8_t *vt, const struct apx_hmx_flash_plan *p,
                              const struct apx_hmx_flash_wave *w,
                              unsigned u0, unsigned u1) {
    const unsigned nh = p->nh, kh = w->kh;
    const unsigned total = w->nh_w * 128u;
    if (u1 > total) u1 = total;
    if (u0 >= u1) return;
    if ((w->h0 + w->nh_w) * 32u <= p->tokens) {
        const uint8_t *restrict ob_base = vt + w->o_off;
        uint8_t *restrict oa_base = vt + p->oacc_off;
        unsigned hl = u0 >> 7u;
        unsigned r = u0 & 127u;
        if (w->k0 == 0u) {
            const uint16_t *restrict bb_hf = (const uint16_t *)(vt + p->b_off);
            for (unsigned u = u0; u < u1; ++u) {
                const unsigned g = r >> 4u;
                const unsigned pp = r & 15u;
                const unsigned half = w->h0 + hl;
                const unsigned idx0 = ((kh * nh + half) * 8u + g) * 32u + pp * 2u;
                const HVX_Vector b01_hf = Q6_V_vsplat_R(*(const uint32_t *)(bb_hf + idx0));
                const uint8_t *restrict ob = ob_base +
                    (size_t)(hl * 8u + g) * 4u * 2048u + (size_t)pp * 128u;
                uint8_t *restrict oa = oa_base +
                    (size_t)((kh * nh + half) * 8u + g) * 4u * 2048u + (size_t)pp * 128u;
#pragma clang loop unroll(full)
                for (unsigned dt = 0; dt < 4u; ++dt) {
                    const HVX_Vector ob_v = hmg_load(ob + (size_t)dt * 2048u);
                    hmg_store(oa + (size_t)dt * 2048u,
                              Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ob_v, b01_hf)));
                }
                if (++r == 128u) { r = 0u; ++hl; }
            }
            return;
        }
        if (w->k0 + w->klen <= p->pos0 + w->h0 * 32u) {
            const uint16_t *restrict ab_hf = (const uint16_t *)(vt + p->a_off);
            const uint16_t *restrict bb_hf = (const uint16_t *)(vt + p->b_off);
            for (unsigned u = u0; u < u1; ++u) {
                const unsigned g = r >> 4u;
                const unsigned pp = r & 15u;
                const unsigned half = w->h0 + hl;
                const unsigned idx0 = ((kh * nh + half) * 8u + g) * 32u + pp * 2u;
                const uint32_t b01_u = *(const uint32_t *)(bb_hf + idx0);
                if (!b01_u) {
                    if (++r == 128u) { r = 0u; ++hl; }
                    continue;
                }
                const HVX_Vector a01_hf = Q6_V_vsplat_R(*(const uint32_t *)(ab_hf + idx0));
                const HVX_Vector b01_hf = Q6_V_vsplat_R((int32_t)b01_u);
                const uint8_t *restrict ob = ob_base +
                    (size_t)(hl * 8u + g) * 4u * 2048u + (size_t)pp * 128u;
                uint8_t *restrict oa = oa_base +
                    (size_t)((kh * nh + half) * 8u + g) * 4u * 2048u + (size_t)pp * 128u;
#pragma clang loop unroll(full)
                for (unsigned dt = 0; dt < 4u; ++dt) {
                    const size_t off = (size_t)dt * 2048u;
                    const HVX_Vector oa_v = hmg_load(oa + off);
                    const HVX_Vector ob_v = hmg_load(ob + off);
                    const HVX_Vector res = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                        Q6_Vqf16_vmpy_VhfVhf(oa_v, a01_hf),
                        Q6_Vqf16_vmpy_VhfVhf(ob_v, b01_hf)));
                    hmg_store(oa + off, res);
                }
                if (++r == 128u) { r = 0u; ++hl; }
            }
            return;
        }
    }
    const uint16_t *ab_hf = (const uint16_t *)(vt + p->a_off);
    const uint16_t *bb_hf = (const uint16_t *)(vt + p->b_off);
    unsigned hl = u0 >> 7u;
    unsigned r = u0 & 127u;
    for (unsigned u = u0; u < u1; ++u) {
        const unsigned g = r >> 4u;
        const unsigned pp = r & 15u;
        const unsigned half = w->h0 + hl;
        const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
        const int tok0 = t0 < p->tokens, tok1 = t1 < p->tokens;
        const unsigned idx0 = ((kh * nh + half) * 8u + g) * 32u + pp * 2u;
        const unsigned idx1 = idx0 + 1u;
        const uint16_t a0_h = tok0 ? ab_hf[idx0] : 0x3c00u;
        const uint16_t b0_h = tok0 ? bb_hf[idx0] : 0u;
        const uint16_t a1_h = tok1 ? ab_hf[idx1] : 0x3c00u;
        const uint16_t b1_h = tok1 ? bb_hf[idx1] : 0u;
        const int up0 = tok0 && (b0_h != 0u);
        const int up1 = tok1 && (b1_h != 0u);
        if (up0 || up1) {
            const uint8_t *ob = vt + w->o_off +
                                (size_t)(hl * 8u + g) * 4u * 2048u + (size_t)pp * 128u;
            uint8_t *oa = vt + p->oacc_off +
                          (size_t)((kh * nh + half) * 8u + g) * 4u * 2048u + (size_t)pp * 128u;
            const uint16_t ea0 = up0 ? a0_h : 0x3c00u;
            const uint16_t eb0 = up0 ? b0_h : 0u;
            const uint16_t ea1 = up1 ? a1_h : 0x3c00u;
            const uint16_t eb1 = up1 ? b1_h : 0u;
            const HVX_Vector a01_hf = Q6_V_vsplat_R((int32_t)((uint32_t)ea0 | ((uint32_t)ea1 << 16u)));
            const HVX_Vector b01_hf = Q6_V_vsplat_R((int32_t)((uint32_t)eb0 | ((uint32_t)eb1 << 16u)));
            if ((w->k0 == 0u) || (up0 && up1 && ea0 == 0u && ea1 == 0u)) {
                for (unsigned dt = 0; dt < 4u; ++dt) {
                    const size_t off = (size_t)dt * 2048u;
                    hmg_store(oa + off, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hmg_load(ob + off), b01_hf)));
                }
            } else if (ea0 == 0u || ea1 == 0u) {
                const HVX_Vector zero = Q6_V_vzero();
                const HVX_VectorPred a_nz = Q6_Q_vcmp_gt_VuhVuh(Q6_V_vand_VV(a01_hf, Q6_Vh_vsplat_R(0x7fff)), zero);
                for (unsigned dt = 0; dt < 4u; ++dt) {
                    const size_t off = (size_t)dt * 2048u;
                    const HVX_Vector oa_v = Q6_V_vmux_QVV(a_nz, hmg_load(oa + off), zero);
                    const HVX_Vector ob_v = hmg_load(ob + off);
                    const HVX_Vector res = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                        Q6_Vqf16_vmpy_VhfVhf(oa_v, a01_hf),
                        Q6_Vqf16_vmpy_VhfVhf(ob_v, b01_hf)));
                    hmg_store(oa + off, res);
                }
            } else {
                for (unsigned dt = 0; dt < 4u; ++dt) {
                    const size_t off = (size_t)dt * 2048u;
                    const HVX_Vector oa_v = hmg_load(oa + off);
                    const HVX_Vector ob_v = hmg_load(ob + off);
                    const HVX_Vector res = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                        Q6_Vqf16_vmpy_VhfVhf(oa_v, a01_hf),
                        Q6_Vqf16_vmpy_VhfVhf(ob_v, b01_hf)));
                    hmg_store(oa + off, res);
                }
            }
        }
        if (++r == 128u) { r = 0u; ++hl; }
    }
}

void apx_hmx_flash_out_range(const uint8_t *vt, const struct apx_hmx_flash_plan *p,
                             float *out, unsigned u0, unsigned u1) {
    const unsigned nh = p->nh;
    const unsigned total = 2u * nh * 128u;
    if (u1 > total) u1 = total;
    if (u0 >= u1) return;
    unsigned rem = u0;
    const unsigned per_kh = nh * 128u;
    unsigned kh = 0u;
    while (rem >= per_kh) { rem -= per_kh; ++kh; }
    unsigned half = rem >> 7u;
    unsigned r = rem & 127u;
    for (unsigned u = u0; u < u1; ++u) {
        const unsigned g = r >> 4u;
        const unsigned pp = r & 15u;
        const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
        const int tok0 = t0 < p->tokens, tok1 = t1 < p->tokens;
        if (tok0 || tok1) {
            const uint8_t *oa = vt + p->oacc_off +
                                (size_t)((kh * nh + half) * 8u + g) * 4u * 2048u + (size_t)pp * 128u;
            const unsigned h = kh * 8u + g;
            float *o0 = out + (size_t)t0 * p->out_stride + (size_t)h * 128u;
            float *o1 = out + (size_t)t1 * p->out_stride + (size_t)h * 128u;
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const HVX_VectorPair ov = Q6_Wsf_vcvt_Vhf(hmg_load(oa + (size_t)dt * 2048u));
                if (tok0) hmg_store(o0 + dt * 32u, Q6_V_lo_W(ov));
                if (tok1) hmg_store(o1 + dt * 32u, Q6_V_hi_W(ov));
            }
        }
        if (++r == 128u) {
            r = 0u;
            if (++half == nh) { half = 0u; ++kh; }
        }
    }
}

static __attribute__((noinline)) void hmg_flash_w8pack_quad_tail(
    const uint8_t *restrict vt, const struct apx_hmx_flash_plan *p,
    uint8_t *restrict tile_dst, float *restrict da_dst, unsigned r_base,
    int v1, int v2) {
    const unsigned nh = p->nh;
    const unsigned half = r_base >> 5u;
    const unsigned pp0 = (r_base & 31u) >> 1u;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector v_128p5 = Q6_V_vsplat_R(0x43008000);
    const HVX_Vector v_one_u8 = Q6_Vb_vsplat_R(1);
    const float inv127 = 1.0f / 127.0f;
    HVX_Vector mx01_hf = zero, mx23_hf = zero;
    for (unsigned kh = 0; kh < 2u; ++kh) {
        for (unsigned g = 0; g < 8u; ++g) {
            const uint8_t *oa = vt + p->oacc_off +
                                (size_t)((kh * nh + half) * 8u + g) * 4u * 2048u +
                                (size_t)pp0 * 128u;
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const uint8_t *od = oa + (size_t)dt * 2048u;
                mx01_hf = Q6_Vhf_vmax_VhfVhf(mx01_hf, Q6_Vhf_vabs_Vhf(hmg_load(od)));
                if (v2) mx23_hf = Q6_Vhf_vmax_VhfVhf(mx23_hf, Q6_Vhf_vabs_Vhf(hmg_load(od + 128u)));
            }
        }
    }
    const HVX_VectorPair m01 = Q6_Wsf_vcvt_Vhf(mx01_hf);
    const HVX_VectorPair m23 = Q6_Wsf_vcvt_Vhf(mx23_hf);
    const float amax0 = hmg_hmax_sf(Q6_V_lo_W(m01));
    const float amax1 = v1 ? hmg_hmax_sf(Q6_V_hi_W(m01)) : 0.0f;
    const float amax2 = v2 ? hmg_hmax_sf(Q6_V_lo_W(m23)) : 0.0f;
    da_dst[0] = amax0 * inv127;
    da_dst[1] = amax1 * inv127;
    da_dst[2] = amax2 * inv127;
    da_dst[3] = 0.0f;
    const HVX_Vector c0 = hmg_splatf(amax0 > 1e-30f ? 127.0f * hmg_rcp_f(amax0) : 0.0f);
    const HVX_Vector c1 = hmg_splatf((v1 && amax1 > 1e-30f) ? 127.0f * hmg_rcp_f(amax1) : 0.0f);
    const HVX_Vector c2 = hmg_splatf((v2 && amax2 > 1e-30f) ? 127.0f * hmg_rcp_f(amax2) : 0.0f);
    const HVX_Vector y_pad = Q6_V_vsplat_R(128);
    for (unsigned kh = 0; kh < 2u; ++kh) {
        for (unsigned g = 0; g < 8u; ++g) {
            const unsigned h = kh * 8u + g;
            const uint8_t *oa = vt + p->oacc_off +
                                (size_t)((kh * nh + half) * 8u + g) * 4u * 2048u +
                                (size_t)pp0 * 128u;
            uint8_t *td = tile_dst + (size_t)h * 4u * 2048u;
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const uint8_t *od = oa + (size_t)dt * 2048u;
                const HVX_VectorPair ov01 = Q6_Wsf_vcvt_Vhf(hmg_load(od));
                const HVX_Vector y0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(ov01), c0), v_128p5)));
                const HVX_Vector y1 = v1 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(ov01), c1), v_128p5))) : y_pad;
                const HVX_Vector y2 = v2 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(hmg_load(od + 128u))), c2), v_128p5))) : y_pad;
                const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
                const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y_pad, y2);
                hmg_store(td + (size_t)dt * 2048u,
                          Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(vh23, vh01), v_one_u8));
            }
        }
    }
}

static __attribute__((noinline)) void hmg_flash_w8pack_quad(
    const uint8_t *restrict vt, const struct apx_hmx_flash_plan *p,
    uint8_t *restrict tile_dst, float *restrict da_dst, unsigned r_base,
    int v1, int v2, int v3) {
    if (!v3) {
        hmg_flash_w8pack_quad_tail(vt, p, tile_dst, da_dst, r_base, v1, v2);
        return;
    }
    const unsigned nh = p->nh;
    const unsigned half = r_base >> 5u;
    const unsigned pp0 = (r_base & 31u) >> 1u;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector v_128p5 = Q6_V_vsplat_R(0x43008000);
    const HVX_Vector v_one_u8 = Q6_Vb_vsplat_R(1);
    const float inv127 = 1.0f / 127.0f;

    HVX_Vector mx01_hf = zero, mx23_hf = zero;
    const uint8_t *restrict oa_base = vt + p->oacc_off + (size_t)pp0 * 128u;
    for (unsigned kh = 0; kh < 2u; ++kh) {
        for (unsigned g = 0; g < 8u; ++g) {
            const uint8_t *restrict oa = oa_base +
                (size_t)((kh * nh + half) * 8u + g) * 4u * 2048u;
#pragma clang loop unroll(full)
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const uint8_t *restrict od = oa + (size_t)dt * 2048u;
                mx01_hf = Q6_Vhf_vmax_VhfVhf(mx01_hf, Q6_Vhf_vabs_Vhf(hmg_load(od)));
                mx23_hf = Q6_Vhf_vmax_VhfVhf(mx23_hf, Q6_Vhf_vabs_Vhf(hmg_load(od + 128u)));
            }
        }
    }
    const HVX_VectorPair m01 = Q6_Wsf_vcvt_Vhf(mx01_hf);
    const HVX_VectorPair m23 = Q6_Wsf_vcvt_Vhf(mx23_hf);
    const float amax0 = hmg_hmax_sf(Q6_V_lo_W(m01));
    const float amax1 = hmg_hmax_sf(Q6_V_hi_W(m01));
    const float amax2 = hmg_hmax_sf(Q6_V_lo_W(m23));
    const float amax3 = hmg_hmax_sf(Q6_V_hi_W(m23));
    da_dst[0] = amax0 * inv127;
    da_dst[1] = amax1 * inv127;
    da_dst[2] = amax2 * inv127;
    da_dst[3] = amax3 * inv127;
    const HVX_Vector c0 = hmg_splatf(amax0 > 1e-30f ? 127.0f * hmg_rcp_f(amax0) : 0.0f);
    const HVX_Vector c1 = hmg_splatf(amax1 > 1e-30f ? 127.0f * hmg_rcp_f(amax1) : 0.0f);
    const HVX_Vector c2 = hmg_splatf(amax2 > 1e-30f ? 127.0f * hmg_rcp_f(amax2) : 0.0f);
    const HVX_Vector c3 = hmg_splatf(amax3 > 1e-30f ? 127.0f * hmg_rcp_f(amax3) : 0.0f);
    for (unsigned kh = 0; kh < 2u; ++kh) {
        for (unsigned g = 0; g < 8u; ++g) {
            const unsigned h = kh * 8u + g;
            const uint8_t *restrict oa = oa_base +
                (size_t)((kh * nh + half) * 8u + g) * 4u * 2048u;
            uint8_t *restrict td = tile_dst + (size_t)h * 4u * 2048u;
#pragma clang loop unroll(full)
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const uint8_t *restrict od = oa + (size_t)dt * 2048u;
                const HVX_VectorPair ov01 = Q6_Wsf_vcvt_Vhf(hmg_load(od));
                const HVX_VectorPair ov23 = Q6_Wsf_vcvt_Vhf(hmg_load(od + 128u));
                const HVX_Vector y0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(ov01), c0), v_128p5)));
                const HVX_Vector y1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(ov01), c1), v_128p5)));
                const HVX_Vector y2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(ov23), c2), v_128p5)));
                const HVX_Vector y3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(ov23), c3), v_128p5)));
                const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
                const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y3, y2);
                hmg_store(td + (size_t)dt * 2048u,
                          Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(vh23, vh01), v_one_u8));
            }
        }
    }
}

void apx_hmx_flash_out_w8pack_range(uint8_t *vt, const struct apx_hmx_flash_plan *p,
                                    uint8_t *act_dst, float *da_dst,
                                    unsigned q_tokens, unsigned lane,
                                    unsigned nlanes) {
    const unsigned n_rt = (q_tokens + 63u) >> 6u;
    const unsigned total = n_rt * 16u;
    for (unsigned u = lane; u < total; u += nlanes) {
        const unsigned i = u >> 4u;
        const unsigned rg = u & 15u;
        const unsigned r_base = u << 2u;
        uint8_t *tile_dst = act_dst + (size_t)i * 64u * 2048u + (size_t)rg * 128u;
        float *da_p = da_dst + r_base;
        if (r_base >= q_tokens) {
            da_p[0] = 0.0f; da_p[1] = 0.0f; da_p[2] = 0.0f; da_p[3] = 0.0f;
            hmg_out_w8pack_pad_quad(tile_dst);
            continue;
        }
        hmg_flash_w8pack_quad(vt, p, tile_dst, da_p, r_base,
                              (r_base + 1u) < q_tokens,
                              (r_base + 2u) < q_tokens,
                              (r_base + 3u) < q_tokens);
    }
}

void apx_hmx_flash_dec_prep_q(uint8_t *vt, const struct apx_hmx_flash_plan *p,
                              const float *q) {
    const HVX_Vector zero = Q6_V_vzero();
    /* Pre-scale Q by (1/sqrt(128)) * log2(e) to match hmg_exp2_hf. */
    const HVX_Vector sl2e = hmg_splatf(0.127517993f);
    for (unsigned kh = 0; kh < 2u; ++kh) {
        uint8_t *qd = vt + p->q_off + (size_t)kh * 8192u;
        for (unsigned pp = 0; pp < 4u; ++pp) {
            const unsigned h0 = kh * 8u + 2u * pp, h1 = h0 + 1u;
            const float *q0 = q + (size_t)h0 * 128u;
            const float *q1 = q + (size_t)h1 * 128u;
            for (unsigned kt = 0; kt < 4u; ++kt)
                hmg_store(qd + (size_t)kt * 2048u + (size_t)pp * 128u,
                          Q6_Vhf_vcvt_VsfVsf(
                              Q6_Vsf_vmpy_VsfVsf(hmg_load(q0 + kt * 32u), sl2e),
                              Q6_Vsf_vmpy_VsfVsf(hmg_load(q1 + kt * 32u), sl2e)));
        }
        for (unsigned kt = 0; kt < 4u; ++kt) {
            for (unsigned pp = 4u; pp < 16u; ++pp)
                hmg_store(qd + (size_t)kt * 2048u + (size_t)pp * 128u, zero);
        }
    }
}

void apx_hmx_flash_dec_soft_range(uint8_t *vt, const struct apx_hmx_flash_plan *p,
                                  unsigned klen, unsigned lane,
                                  unsigned u0, unsigned u1) {
    (void)lane;
    if (u1 > 8u) u1 = 8u;
    if (u0 >= u1) return;
    const unsigned bnblk = p->b_nblk;
    float *mb = (float *)(vt + p->m_off);
    float *lb = (float *)(vt + p->l_off);
    float *ab = (float *)(vt + p->a_off);
    float *bb = (float *)(vt + p->b_off);
    const unsigned k_nblk = (klen + 31u) >> 5u;
    for (unsigned u = u0; u < u1; ++u) {
        const unsigned kh = u >> 2u;
        const unsigned pp = u & 3u;
        const unsigned h0 = kh * 8u + 2u * pp;
        uint8_t *sp = vt + p->sp_off[0] +
                      (size_t)kh * bnblk * 2048u + (size_t)pp * 128u;
        hmg_flash_soft_pair(sp, k_nblk, klen, klen, klen, 1, 1, 0,
                            mb + h0, lb + h0, ab + h0, bb + h0,
                            mb + h0 + 1u, lb + h0 + 1u, ab + h0 + 1u, bb + h0 + 1u);
    }
}

void apx_hmx_flash_dec_oacc_range(uint8_t *vt, const struct apx_hmx_flash_plan *p,
                                  unsigned u0, unsigned u1) {
    if (u1 > 8u) u1 = 8u;
    const float *ab = (const float *)(vt + p->a_off);
    const float *bb = (const float *)(vt + p->b_off);
    for (unsigned u = u0; u < u1; ++u) {
        const unsigned kh = u >> 2u;
        const unsigned pp = u & 3u;
        const unsigned h0 = kh * 8u + 2u * pp;
        const float a0 = ab[h0], b0 = bb[h0];
        const float a1 = ab[h0 + 1u], b1 = bb[h0 + 1u];
        const uint8_t *ob = vt + p->o_off[0] + (size_t)kh * 4u * 2048u + (size_t)pp * 128u;
        uint8_t *oa = vt + p->oacc_off + (size_t)kh * 16u * 256u + (size_t)pp * 256u;
        if (a0 == 0.0f && a1 == 0.0f) {
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const HVX_VectorPair ov = Q6_Wsf_vcvt_Vhf(hmg_load(ob + (size_t)dt * 2048u));
                uint8_t *od = oa + (size_t)dt * 4u * 256u;
                hmg_store(od, Q6_V_lo_W(ov));
                hmg_store(od + 128u, Q6_V_hi_W(ov));
            }
        } else if (a0 == 1.0f && a1 == 1.0f) {
            const HVX_Vector b0v = hmg_splatf(b0), b1v = hmg_splatf(b1);
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const HVX_VectorPair ov = Q6_Wsf_vcvt_Vhf(hmg_load(ob + (size_t)dt * 2048u));
                uint8_t *od = oa + (size_t)dt * 4u * 256u;
                hmg_store(od, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(ov), b0v), hmg_load(od))));
                hmg_store(od + 128u, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(ov), b1v), hmg_load(od + 128u))));
            }
        } else {
            const HVX_Vector a0v = hmg_splatf(a0), b0v = hmg_splatf(b0);
            const HVX_Vector a1v = hmg_splatf(a1), b1v = hmg_splatf(b1);
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const HVX_VectorPair ov = Q6_Wsf_vcvt_Vhf(hmg_load(ob + (size_t)dt * 2048u));
                uint8_t *od = oa + (size_t)dt * 4u * 256u;
                const HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(hmg_load(od), a0v),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(ov), b0v)));
                const HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(hmg_load(od + 128u), a1v),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(ov), b1v)));
                hmg_store(od, r0);
                hmg_store(od + 128u, r1);
            }
        }
    }
}

void apx_hmx_flash_dec_out(const uint8_t *vt, const struct apx_hmx_flash_plan *p,
                           float *out) {
    const float *lb = (const float *)(vt + p->l_off);
    for (unsigned kh = 0; kh < 2u; ++kh) {
        const uint8_t *oa_kh = vt + p->oacc_off + (size_t)kh * 16u * 256u;
        for (unsigned pp = 0; pp < 4u; ++pp) {
            const unsigned h0 = kh * 8u + 2u * pp;
            const HVX_Vector s0v = hmg_splatf(8.0f * hmg_rcp_f(lb[h0]));
            const HVX_Vector s1v = hmg_splatf(8.0f * hmg_rcp_f(lb[h0 + 1u]));
            float *o0 = out + (size_t)h0 * 128u;
            float *o1 = out + (size_t)(h0 + 1u) * 128u;
            for (unsigned dt = 0; dt < 4u; ++dt) {
                const uint8_t *od = oa_kh + (size_t)(dt * 4u + pp) * 256u;
                hmg_store(o0 + dt * 32u, Q6_Vsf_vmpy_VsfVsf(hmg_load(od), s0v));
                hmg_store(o1 + dt * 32u, Q6_Vsf_vmpy_VsfVsf(hmg_load(od + 128u), s1v));
            }
        }
    }
}
/* ==== HMX FLASH END ==== */
#endif
