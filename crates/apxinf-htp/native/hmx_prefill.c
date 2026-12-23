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

int apx_hmx_dma_start(void *dst, const void *src, unsigned bytes) {
    if (!bytes || bytes > 0xffffffu || !dst || !src) return -1;
    g_hmx_dma.next = NULL;
    g_hmx_dma.flags = (bytes & 0xffffffu) | (1u << 28) | (1u << 29);
    g_hmx_dma.src = (void *)(uintptr_t)src;
    g_hmx_dma.dst = dst;
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)&g_hmx_dma,
                         (qurt_size_t)128, QURT_MEM_CACHE_FLUSH,
                         QURT_MEM_DCACHE);
    __asm__ volatile("" ::: "memory");
    Q6_dmstart_A((void *)(uintptr_t)&g_hmx_dma);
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
    uint32_t pair0;
    uint32_t npairs_chunk;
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
};
static struct apx_hmx_worker g_hmx;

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
        apx_hmx_f16_load_bias(bias);
        for (unsigned kh = 0; kh < hk; ++kh) {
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
                    for (unsigned c = 0; c < vis_nblk; ++c)
                        apx_hmx_f16_tile_nobias(qa_g, 2048u * 4u - 1u,
                                                kw + (size_t)c * 4u * 2048u,
                                                sp_g + (size_t)c * 2048u);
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
        apx_hmx_f16_load_bias(bias);
        for (unsigned kh = 0; kh < hk; ++kh) {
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
    for (;;) {
        qurt_sem_down(&w->go);
        if (w->stop) break;
        hmx_do_job(w);
        qurt_sem_up(&w->done);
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
    qurt_sem_up(&g_hmx.go);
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
    qurt_sem_up(&g_hmx.go);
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
    qurt_sem_up(&g_hmx.go);
    return 0;
}

int apx_hmx_gqa_submit_qk_all(uint8_t *vt, const struct apx_hmx_gqa_plan *gp) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 2;
    g_hmx.job.out = vt;
    g_hmx.job.gplan = gp;
    qurt_sem_up(&g_hmx.go);
    return 0;
}

int apx_hmx_gqa_submit_pv_all(uint8_t *vt, const struct apx_hmx_gqa_plan *gp) {
    if (!g_hmx.started) return -1;
    g_hmx.job.is_w8a8 = 3;
    g_hmx.job.out = vt;
    g_hmx.job.gplan = gp;
    qurt_sem_up(&g_hmx.go);
    return 0;
}

int apx_hmx_wait(void) {
    if (!g_hmx.started) return -1;
    qurt_sem_down(&g_hmx.done);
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
static inline void hmg_reint_pair(HVX_Vector e, HVX_Vector o, HVX_Vector *a,
                                  HVX_Vector *b) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(o, e, 4);
    HVX_Vector lo = Q6_V_lo_W(p), hi = Q6_V_hi_W(p);
    p = Q6_W_vdeal_VVR(hi, lo, 8); lo = Q6_V_lo_W(p); hi = Q6_V_hi_W(p);
    p = Q6_W_vdeal_VVR(hi, lo, 16); lo = Q6_V_lo_W(p); hi = Q6_V_hi_W(p);
    p = Q6_W_vdeal_VVR(hi, lo, 32); lo = Q6_V_lo_W(p); hi = Q6_V_hi_W(p);
    p = Q6_W_vdeal_VVR(hi, lo, 64); lo = Q6_V_lo_W(p); hi = Q6_V_hi_W(p);
    *a = lo; *b = hi;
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
                       const uint16_t *k, unsigned unit) {
    const unsigned nblk = p->nblk, hk = p->hk;
    const unsigned kh = unit / nblk, ct = unit % nblk;
    const uint8_t *kb = (const uint8_t *)(k + (size_t)kh * 128u);
    const unsigned kv_stride = hk * 128u;
    uint8_t *kd = vt + p->k_off + (size_t)(kh * nblk + ct) * 4u * 2048u;
    for (unsigned h = 0; h < 2u; h++) {
        HVX_Vector v[32];
        for (unsigned j = 0; j < 32u; j++) {
            const unsigned pos = ct * 32u + j;
            if (pos < p->maxvis) {
                const HVX_Vector c = hmg_load(kb + (size_t)pos * kv_stride * 2u +
                                              h * 128u);
                const HVX_VectorPair sp = Q6_Wsf_vcvt_Vhf(c);
                v[j] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(sp), Q6_V_hi_W(sp));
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
                       const uint16_t *v, unsigned unit) {
    const unsigned nblk = p->nblk, hk = p->hk;
    const unsigned kh = unit / nblk, kt = unit % nblk;
    const uint8_t *vb = (const uint8_t *)(v + (size_t)kh * 128u);
    const unsigned kv_stride = hk * 128u;
    uint8_t *vd = vt + p->v_off + (size_t)kh * 4u * nblk * 2048u;
    const HVX_Vector zero = Q6_V_vzero();
    for (unsigned c = 0; c < 16u; c++) {
        const unsigned p0 = kt * 32u + 2u * c, p1 = p0 + 1u;
        HVX_Vector a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        HVX_Vector b0 = zero, b1 = zero, b2 = zero, b3 = zero;
        if (p0 < p->maxvis) {
            const uint8_t *r = vb + (size_t)p0 * kv_stride * 2u;
            HVX_VectorPair q = Q6_Wsf_vcvt_Vhf(hmg_load(r));
            HVX_Vector d0, d1;
            hmg_reint_pair(Q6_V_lo_W(q), Q6_V_hi_W(q), &d0, &d1);
            a0 = d0; a1 = d1;
            q = Q6_Wsf_vcvt_Vhf(hmg_load(r + 128u));
            hmg_reint_pair(Q6_V_lo_W(q), Q6_V_hi_W(q), &d0, &d1);
            a2 = d0; a3 = d1;
        }
        if (p1 < p->maxvis) {
            const uint8_t *r = vb + (size_t)p1 * kv_stride * 2u;
            HVX_VectorPair q = Q6_Wsf_vcvt_Vhf(hmg_load(r));
            HVX_Vector d0, d1;
            hmg_reint_pair(Q6_V_lo_W(q), Q6_V_hi_W(q), &d0, &d1);
            b0 = d0; b1 = d1;
            q = Q6_Wsf_vcvt_Vhf(hmg_load(r + 128u));
            hmg_reint_pair(Q6_V_lo_W(q), Q6_V_hi_W(q), &d0, &d1);
            b2 = d0; b3 = d1;
        }
        hmg_store(vd + (size_t)(0u * nblk + kt) * 2048u + (size_t)c * 128u,
                  Q6_Vhf_vcvt_VsfVsf(a0, b0));
        hmg_store(vd + (size_t)(1u * nblk + kt) * 2048u + (size_t)c * 128u,
                  Q6_Vhf_vcvt_VsfVsf(a1, b1));
        hmg_store(vd + (size_t)(2u * nblk + kt) * 2048u + (size_t)c * 128u,
                  Q6_Vhf_vcvt_VsfVsf(a2, b2));
        hmg_store(vd + (size_t)(3u * nblk + kt) * 2048u + (size_t)c * 128u,
                  Q6_Vhf_vcvt_VsfVsf(a3, b3));
    }
}
static __attribute__((noinline)) void hmg_prep_q(uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                       const float *q, unsigned unit) {
    const unsigned nh = p->nh, h = unit / nh, half = unit % nh;
    const unsigned kh = h / p->group, g = h % p->group;
    uint8_t *qd = vt + p->q_off +
                  (size_t)(kh * nh + half) * p->group * 8192u +
                  (size_t)g * 8192u;
    const HVX_Vector zero = Q6_V_vzero();
    for (unsigned kt = 0; kt < 4u; kt++) {
        for (unsigned pp = 0; pp < 16u; pp++) {
            const unsigned t0 = half * 32u + 2u * pp, t1 = t0 + 1u;
            if (kt == 0u && t0 + 2u < p->tokens)
                hmg_l2fetch(q + (size_t)(t0 + 2u) * p->x_stride + (size_t)h * 128u,
                            512u, p->x_stride * 4u, 2u);
            HVX_Vector v0 = zero, v1 = zero;
            if (t0 < p->tokens)
                v0 = hmg_load(q + (size_t)t0 * p->x_stride +
                              (size_t)h * 128u + kt * 32u);
            if (t1 < p->tokens)
                v1 = hmg_load(q + (size_t)t1 * p->x_stride +
                              (size_t)h * 128u + kt * 32u);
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
    const unsigned ku = p->hk * p->nblk;
    for (unsigned u = u0; u < u1; u++) {
        if (u < ku) hmg_prep_k(vt, p, k, u);
        else if (u < 2u * ku) hmg_prep_v(vt, p, v, u - ku);
        else hmg_prep_q(vt, p, q, u - 2u * ku);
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

static inline HVX_Vector hmg_exp_w4_qf(
    HVX_Vector s, HVX_Vector max_sf, HVX_Vector scale_qf, HVX_Vector neg80_sf,
    HVX_Vector va_sf, HVX_Vector magic_sf, HVX_Vector ln2_sf,
    HVX_Vector c4_sf, HVX_Vector c3_sf, HVX_Vector c2_sf, HVX_Vector one_sf,
    HVX_Vector bias127, HVX_Vector zero) {
    const HVX_Vector d = Q6_Vsf_vfmax_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
            Q6_Vqf32_vsub_VsfVsf(s, max_sf), scale_qf)),
        neg80_sf);
    const HVX_Vector z = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(d, va_sf), magic_sf));
    const HVX_Vector nf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(z, magic_sf));
    const HVX_Vector r_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(d, zero), Q6_Vqf32_vmpy_VsfVsf(nf, ln2_sf)));
    const HVX_Vector r = Q6_Vqf32_vadd_VsfVsf(r_sf, zero);
    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r_sf, c4_sf), c3_sf);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, r), c2_sf);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, r), one_sf);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, r), one_sf);
    const HVX_Vector sbs = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(z, bias127), 23);
    return Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p), sbs);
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
        for (unsigned kt = 0; kt < vis_nblk; ++kt) {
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
    const HVX_Vector neg80_sf = Q6_V_vsplat_R((int)0xC2A00000u);
    const HVX_Vector va_sf = Q6_V_vsplat_R((int)0x3fb8aa3bu);
    const HVX_Vector magic_sf = Q6_V_vsplat_R((int)0x4b400000u);
    const HVX_Vector ln2_sf = Q6_V_vsplat_R((int)0x3f317218u);
    const HVX_Vector c4_sf = Q6_V_vsplat_R((int)0x3d2aaaabu);
    const HVX_Vector c3_sf = Q6_V_vsplat_R((int)0x3e2aaaabu);
    const HVX_Vector c2_sf = Q6_V_vsplat_R((int)0x3f000000u);
    const HVX_Vector one_sf = Q6_V_vsplat_R((int)0x3f800000u);
    const HVX_Vector bias127 = Q6_V_vsplat_R(127);
    HVX_Vector sum0_sf = zero, sum1_sf = zero;
    if (act0 && act1 && vis_nblk > 0u) {
        /* Peel kt=0 so sum0_qf/sum1_qf never start from Q6_V_vzero() across loop PHI. */
        HVX_Vector sum0_qf = hmg_exp_w4_qf(
            hmg_load(sm), max0, scale_qf, neg80_sf,
            va_sf, magic_sf, ln2_sf, c4_sf, c3_sf, c2_sf, one_sf, bias127, zero);
        HVX_Vector sum1_qf = hmg_exp_w4_qf(
            hmg_load(sm + 32u), max1, scale_qf, neg80_sf,
            va_sf, magic_sf, ln2_sf, c4_sf, c3_sf, c2_sf, one_sf, bias127, zero);
        hmg_store(sm, Q6_Vsf_equals_Vqf32(sum0_qf));
        hmg_store(sm + 32u, Q6_Vsf_equals_Vqf32(sum1_qf));
        for (unsigned kt = 1u; kt < vis_nblk; ++kt) {
            const HVX_Vector w0_qf = hmg_exp_w4_qf(
                hmg_load(sm + (size_t)kt * 64u), max0, scale_qf, neg80_sf,
                va_sf, magic_sf, ln2_sf, c4_sf, c3_sf, c2_sf, one_sf, bias127, zero);
            const HVX_Vector w1_qf = hmg_exp_w4_qf(
                hmg_load(sm + (size_t)kt * 64u + 32u), max1, scale_qf, neg80_sf,
                va_sf, magic_sf, ln2_sf, c4_sf, c3_sf, c2_sf, one_sf, bias127, zero);
            sum0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum0_qf, w0_qf);
            sum1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum1_qf, w1_qf);
            hmg_store(sm + (size_t)kt * 64u, Q6_Vsf_equals_Vqf32(w0_qf));
            hmg_store(sm + (size_t)kt * 64u + 32u, Q6_Vsf_equals_Vqf32(w1_qf));
        }
        sum0_sf = Q6_Vsf_equals_Vqf32(sum0_qf);
        sum1_sf = Q6_Vsf_equals_Vqf32(sum1_qf);
    } else {
        for (unsigned kt = 0; kt < vis_nblk; ++kt) {
            if (act0) {
                const HVX_Vector w0 = Q6_Vsf_equals_Vqf32(hmg_exp_w4_qf(
                    hmg_load(sm + (size_t)kt * 64u), max0, scale_qf, neg80_sf,
                    va_sf, magic_sf, ln2_sf, c4_sf, c3_sf, c2_sf, one_sf, bias127, zero));
                sum0_sf = Q6_Vsf_vadd_VsfVsf(sum0_sf, w0);
                hmg_store(sm + (size_t)kt * 64u, w0);
            }
            if (act1) {
                const HVX_Vector w1 = Q6_Vsf_equals_Vqf32(hmg_exp_w4_qf(
                    hmg_load(sm + (size_t)kt * 64u + 32u), max1, scale_qf, neg80_sf,
                    va_sf, magic_sf, ln2_sf, c4_sf, c3_sf, c2_sf, one_sf, bias127, zero));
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
    for (unsigned u = u0; u < u1; ++u) {
        /* Stripe half innermost so every HVX lane gets equal causal vis_nblk work. */
        const unsigned half = u % nh;
        unsigned r = u / nh;
        const unsigned pp = r & 15u;
        r >>= 4u;
        const unsigned g = r % group;
        const unsigned kh = r / group;
        const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
        unsigned vis_end = p->pos0 + (half + 1u) * 32u;
        if (vis_end > p->maxvis) vis_end = p->maxvis;
        const unsigned vis_nblk = (vis_end + 31u) / 32u;
        uint8_t *sp = vt + p->sp_off +
                      (size_t)((kh * nh + half) * group + g) * nblk * 2048u +
                      (size_t)pp * 128u;
        hmg_soft_wide_unit(sp, sm, vis_nblk, p->pos0 + t0 + 1u, p->pos0 + t1 + 1u,
                           t0 < p->tokens, t1 < p->tokens);
    }
}

void apx_hmx_gqa_out_wide_range(const uint8_t *vt, const struct apx_hmx_gqa_plan *p,
                                float *out, unsigned u0, unsigned u1) {
    if (u1 > p->out_units) u1 = p->out_units;
    if (u0 >= u1) return;
    const unsigned group = p->group, nh = p->nh;
    for (unsigned u = u0; u < u1; ++u) {
        const unsigned pp = u & 15u;
        unsigned r = u >> 4u;
        const unsigned g = r % group; r /= group;
        const unsigned half = r % nh;
        const unsigned kh = r / nh;
        const unsigned t0 = half * 32u + pp * 2u, t1 = t0 + 1u;
        const int act0 = (t0 < p->tokens);
        const int act1 = (t1 < p->tokens);
        if (!act0 && !act1) continue;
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
}

/* ==== HMX GQA END ==== */
#endif
