/* Independent v79 INT-HMX W8A8 prefill projection module.
 *
 * Implements:
 *   1. Portable VTCM layout planner (shared with host ops_test.c)
 *   2. Portable scalar reference (Q4_K/Q6_K layout4 -> s8 W8A8 -> 16-bit split)
 *   3. HVX dynamic activation quantization (f32 -> u8 zp=128, :cm 64x32 tiles)
 *   4. HVX layout4 Q4_K / Q6_K rescale directly into interleaved weight.b:deep
 *   5. HVX 16-bit split output dequantization (u8/s8 -> f32 row-major)
 *   6. HMX worker dispatch helper calling apx_hmx_w8a8_{load_bias4,64x64_2k}
 */
#include "hmx_w8a8.h"
#include "ops.h"
#include <math.h>
#include <string.h>

static inline unsigned w8_align(unsigned v, unsigned a) {
    return (v + a - 1u) & ~(a - 1u);
}

int apx_hmx_w8a8_plan_compute(unsigned cols, unsigned rows, unsigned type,
                              size_t vtcm_cap, unsigned tokens, unsigned layout,
                              struct apx_hmx_w8a8_plan *p) {
    if (!p || (type != APX_Q4_K && type != APX_Q6_K)) return -1;
    if (layout != 4u && layout != 5u) return -1;
    if (cols != 2048u && cols != 6144u) return -1;
    if (!rows || (rows % 64u) || rows > 6144u) return -1;
    if (tokens < 2u || tokens > 256u) return -1;

    const unsigned n_k_tiles = cols / 32u;
    const unsigned n_groups = cols / 2048u;
    const unsigned ncol = rows / 32u;
    const unsigned npairs = ncol / 2u;
    const unsigned n_rt = (tokens + 63u) / 64u;
    const unsigned gb = (type == APX_Q6_K) ? APX_TILE_Q6_GROUP_BYTES
                                           : APX_TILE_Q4_GROUP_BYTES;
    const unsigned tile_src_stride = (layout == 5u)
        ? (unsigned)apx_compact_tile_bytes(type, cols)
        : n_k_tiles * gb;
    if (!tile_src_stride) return -1;

    memset(p, 0, sizeof *p);
    p->cols = cols;
    p->rows = rows;
    p->type = type;
    p->layout = layout;
    p->n_k_tiles = n_k_tiles;
    p->n_groups = n_groups;
    p->ncol = ncol;
    p->npairs = npairs;
    p->tokens = tokens;
    p->n_row_tiles_64 = n_rt;
    p->group_bytes = gb;

    unsigned off = 0u;
    p->act_off = off;
    p->act_bytes = n_rt * n_k_tiles * APX_W8A8_ACT_TILE_BYTES;
    off = w8_align(off + p->act_bytes, APX_W8A8_ALIGN);

    p->da_off = off;
    p->da_bytes = n_groups * n_rt * 64u * (unsigned)sizeof(float);
    off = w8_align(off + p->da_bytes, APX_W8A8_OUT_TILE_BYTES);

    p->out_off = off;
    /* Each (g, i, pair) stores 4 consecutive 2048B tiles: p_hi, p_lo, s_hi, s_lo. */
    p->out_bytes = n_groups * n_rt * npairs * 4u * APX_W8A8_OUT_TILE_BYTES;
    off = w8_align(off + p->out_bytes, APX_W8A8_ALIGN);

    p->dw_off = off;
    p->dw_bytes = ncol * n_groups * 32u * (unsigned)sizeof(float);
    off = w8_align(off + p->dw_bytes, APX_W8A8_ALIGN);

    p->bias_off = off;
    /* Each (pair, g) stores 4 consecutive 256B banks: p_hi, p_lo, s_hi, s_lo. */
    p->bias_bytes = npairs * n_groups * APX_W8A8_BIAS_PAIR_BYTES;
    const unsigned wbase = w8_align(off + p->bias_bytes, 2048u);

    if (vtcm_cap > 0xffffffffu) vtcm_cap = 0xffffffffu;
    if ((uint64_t)wbase >= (uint64_t)vtcm_cap) return -2;

    const uint64_t pair_W = (uint64_t)n_k_tiles * APX_W8A8_WT_PAIR_BYTES;
    const uint64_t pair_C = (uint64_t)2u * tile_src_stride;
    unsigned maxfit = 0u;
    for (unsigned c = 1u; c <= npairs; ++c) {
        const uint64_t need = (uint64_t)wbase + 2u * (uint64_t)c * (pair_W + pair_C);
        if (need <= (uint64_t)vtcm_cap) maxfit = c;
        else break;
    }
    if (!maxfit) return -3;

    /* Target ~8 pipeline chunks for smooth DMA / HVX / HMX overlap. */
    unsigned desired = (npairs <= 4u) ? npairs : (npairs + 7u) / 8u;
    unsigned eff = desired < maxfit ? desired : maxfit;
    unsigned nch = (npairs + eff - 1u) / eff;
    unsigned chunk = (npairs + nch - 1u) / nch;
    if (chunk > maxfit) chunk = maxfit;
    if (nch == 1u && npairs > 1u) {
        chunk = (npairs + 1u) / 2u;
        if (chunk > maxfit) chunk = maxfit;
        nch = (npairs + chunk - 1u) / chunk;
    }
    if (!chunk || chunk > maxfit) return -4;

    /* Keep 2 * chunk * n_groups a multiple of 6 HVX lanes whenever possible. */
    if ((n_groups % 3u) != 0u && npairs > 4u && maxfit >= 3u && (chunk % 3u) != 0u) {
        const unsigned up = ((chunk + 2u) / 3u) * 3u;
        const unsigned dn = (chunk / 3u) * 3u;
        if (up <= maxfit && up < npairs) chunk = up;
        else if (dn >= 3u) chunk = dn;
    }

    const unsigned W = (unsigned)((uint64_t)chunk * pair_W);
    const unsigned C = (unsigned)((uint64_t)chunk * pair_C);
    p->chunk_pairs = chunk;
    p->n_chunks = (npairs + chunk - 1u) / chunk;
    p->wbuf_off[0] = wbase;
    p->wbuf_off[1] = wbase + W;
    p->cbuf_off[0] = wbase + 2u * W;
    p->cbuf_off[1] = wbase + 2u * W + C;
    p->chunk_weight_stride = tile_src_stride;
    return 0;
}

int apx_hmx_w8a8_gu_plan_compute(size_t vtcm_cap, unsigned tokens,
                                 unsigned lanes, unsigned layout,
                                 struct apx_hmx_w8a8_gu_plan *gu) {
    if (!gu || tokens < 2u || tokens > 256u || !lanes || lanes > 6u) return -1;
    if (layout != 4u && layout != 5u) return -1;
    if (vtcm_cap > 0xffffffffu) vtcm_cap = 0xffffffffu;
    const unsigned cap = (unsigned)(vtcm_cap & ~(size_t)2047u);
    const unsigned n_kt = 64u, ncol = 192u, npairs = 96u, gb = APX_TILE_Q4_GROUP_BYTES;
    const unsigned tile_src_stride = (layout == 5u)
        ? (unsigned)apx_compact_tile_bytes(APX_Q4_K, 2048u)
        : n_kt * gb;
    const unsigned n_rt = (tokens + 63u) / 64u;

    memset(gu, 0, sizeof *gu);
    gu->lanes = lanes;
    gu->act_in_off = 0u;
    gu->act_in_bytes = n_rt * n_kt * APX_W8A8_ACT_TILE_BYTES;
    gu->act_down_off = 0u;
    gu->act_down_bytes = n_rt * 192u * APX_W8A8_ACT_TILE_BYTES;
    gu->da_down_off = gu->act_down_bytes;
    gu->da_down_bytes = 3u * n_rt * 64u * (unsigned)sizeof(float);
    gu->glu_tmp_off = w8_align(gu->da_down_off + gu->da_down_bytes, APX_W8A8_ALIGN);
    gu->glu_tmp_bytes = lanes * 4u * 2048u * (unsigned)sizeof(float);

    gu->out_bytes = n_rt * npairs * 4u * APX_W8A8_OUT_TILE_BYTES;
    if ((uint64_t)2u * gu->out_bytes >= (uint64_t)cap) return -2;
    gu->up_out_off = cap - gu->out_bytes;
    gu->gate_out_off = gu->up_out_off - gu->out_bytes;

    gu->dw_bytes = ncol * 32u * (unsigned)sizeof(float);
    if (gu->gate_out_off < 2u * gu->dw_bytes) return -2;
    gu->dw_up_off = gu->gate_out_off - gu->dw_bytes;
    gu->dw_gate_off = gu->dw_up_off - gu->dw_bytes;
    gu->da_in_bytes = w8_align(n_rt * 64u * (unsigned)sizeof(float), APX_W8A8_ALIGN);
    if (gu->dw_gate_off < gu->da_in_bytes) return -2;
    gu->da_in_off = (gu->dw_gate_off - gu->da_in_bytes) & ~(APX_W8A8_ALIGN - 1u);

    if ((uint64_t)gu->glu_tmp_off + gu->glu_tmp_bytes > gu->da_in_off) return -3;

    const unsigned bias_off = w8_align(gu->act_in_bytes, APX_W8A8_ALIGN);
    const unsigned bias_bytes = npairs * APX_W8A8_BIAS_PAIR_BYTES;
    const unsigned wbase = w8_align(bias_off + bias_bytes, 2048u);
    if (wbase >= gu->da_in_off) return -4;

    const uint64_t pair_W = (uint64_t)n_kt * APX_W8A8_WT_PAIR_BYTES;
    const uint64_t pair_C = (uint64_t)2u * tile_src_stride;
    const uint64_t avail = (uint64_t)(gu->da_in_off - wbase);
    unsigned maxfit = 0u;
    for (unsigned c = 1u; c <= npairs; ++c) {
        if ((uint64_t)2u * c * (pair_W + pair_C) <= avail) maxfit = c;
        else break;
    }
    if (!maxfit) return -5;

    unsigned desired = (npairs + 7u) / 8u;
    unsigned eff = desired < maxfit ? desired : maxfit;
    unsigned nch = (npairs + eff - 1u) / eff;
    unsigned chunk = (npairs + nch - 1u) / nch;
    if (chunk > maxfit) chunk = maxfit;
    if (nch == 1u && npairs > 1u) {
        chunk = (npairs + 1u) / 2u;
        if (chunk > maxfit) chunk = maxfit;
        nch = (npairs + chunk - 1u) / chunk;
    }
    if (!chunk || chunk > maxfit) return -6;

    /* Keep 2 * chunk a multiple of 6 HVX lanes whenever possible. */
    if (npairs > 4u && maxfit >= 3u && (chunk % 3u) != 0u) {
        const unsigned up = ((chunk + 2u) / 3u) * 3u;
        const unsigned dn = (chunk / 3u) * 3u;
        if (up <= maxfit && up < npairs) chunk = up;
        else if (dn >= 3u) chunk = dn;
    }

    const unsigned W = (unsigned)((uint64_t)chunk * pair_W);
    const unsigned C = (unsigned)((uint64_t)chunk * pair_C);
    struct apx_hmx_w8a8_plan *p = &gu->base;
    p->cols = 2048u;
    p->rows = 6144u;
    p->type = APX_Q4_K;
    p->layout = layout;
    p->n_k_tiles = n_kt;
    p->n_groups = 1u;
    p->ncol = ncol;
    p->npairs = npairs;
    p->tokens = tokens;
    p->n_row_tiles_64 = n_rt;
    p->group_bytes = gb;
    p->act_off = gu->act_in_off;
    p->act_bytes = gu->act_in_bytes;
    p->da_off = gu->da_in_off;
    p->da_bytes = gu->da_in_bytes;
    p->out_off = gu->gate_out_off;
    p->out_bytes = gu->out_bytes;
    p->dw_off = gu->dw_gate_off;
    p->dw_bytes = gu->dw_bytes;
    p->bias_off = bias_off;
    p->bias_bytes = bias_bytes;
    p->wbuf_off[0] = wbase;
    p->wbuf_off[1] = wbase + W;
    p->cbuf_off[0] = wbase + 2u * W;
    p->cbuf_off[1] = wbase + 2u * W + C;
    p->chunk_pairs = chunk;
    p->n_chunks = (npairs + chunk - 1u) / chunk;
    p->chunk_weight_stride = tile_src_stride;
    return 0;
}

unsigned apx_hmx_w8a8_out_units(const struct apx_hmx_w8a8_plan *p) {
    const unsigned n_quads = (p->tokens + 3u) >> 2u;
    const unsigned c_blocks = (p->ncol >= 8u && (p->ncol & 3u) == 0u) ? 4u : 1u;
    return n_quads * c_blocks;
}

#if !defined(__hexagon__)
static inline uint16_t w8_rd16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}
static inline uint32_t w8_rd32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static inline int8_t w8_clamp_s8(int v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}
static inline int w8_rshift_rnd_s8(int v, int sh) {
    const int bias = 1 << (sh - 1);
    return (int)w8_clamp_s8((v + bias) >> sh);
}

int apx_hmx_w8a8_ref_linear(float *out, const float *x, const uint8_t *w_layout4,
                            unsigned cols, unsigned rows, unsigned type,
                            unsigned tokens, unsigned x_stride, unsigned out_stride) {
    if ((type != APX_Q4_K && type != APX_Q6_K) || (cols % 2048u) || (rows % 32u))
        return -1;
    const unsigned ng = cols / 2048u;
    const unsigned n_kt = cols / 32u;
    const unsigned gb = (type == APX_Q6_K) ? APX_TILE_Q6_GROUP_BYTES
                                           : APX_TILE_Q4_GROUP_BYTES;
    const size_t tile_stride = (size_t)n_kt * gb;

    for (unsigned t = 0; t < tokens; ++t) {
        const float *xr = x + (size_t)t * x_stride;
        float *yr = out + (size_t)t * out_stride;
        for (unsigned c = 0; c < rows; ++c) yr[c] = 0.0f;

        for (unsigned g = 0; g < ng; ++g) {
            const unsigned k0 = g * 2048u;
            float amax = 0.0f;
            for (unsigned k = 0; k < 2048u; ++k) {
                float a = fabsf(xr[k0 + k]);
                if (a > amax) amax = a;
            }
            const float da = amax / 127.0f;
            const float inv = amax > 1e-30f ? (127.0f / amax) : 0.0f;
            uint8_t aq[2048];
            for (unsigned k = 0; k < 2048u; ++k) {
                int y = (int)floorf(xr[k0 + k] * inv + 128.5f);
                if (y < 1) y = 1;
                if (y > 255) y = 255;
                aq[k] = (uint8_t)y;
            }
            for (unsigned ct = 0; ct < rows / 32u; ++ct) {
                const uint8_t *tbase = w_layout4 + (size_t)ct * tile_stride +
                                       (size_t)(g * 64u) * gb;
                for (unsigned r = 0; r < 32u; ++r) {
                    float wmax = 0.0f;
                    for (unsigned kt = 0; kt < 64u; ++kt) {
                        const uint8_t *grp = tbase + (size_t)kt * gb;
                        if (type == APX_Q4_K) {
                            const float sf = apx_f16_value(w8_rd16(grp + 4u * r));
                            const float mn = apx_f16_value(w8_rd16(grp + 4u * r + 2u));
                            float e0 = fabsf(mn);
                            float e1 = fabsf(15.0f * sf - mn);
                            if (e0 > wmax) wmax = e0;
                            if (e1 > wmax) wmax = e1;
                        } else {
                            const float sf0 = fabsf(apx_f16_value(w8_rd16(grp + 4u * r)));
                            const float sf1 = fabsf(apx_f16_value(w8_rd16(grp + 4u * r + 2u)));
                            if (sf0 > wmax) wmax = sf0;
                            if (sf1 > wmax) wmax = sf1;
                        }
                    }
                    const float sc_q6 = wmax > 1e-30f ? (8128.0f / wmax) : 0.0f;
                    const float sc_q6_k6 = wmax > 1e-30f ? (1016.0f / wmax) : 0.0f;
                    int32_t acc = 0, sum_w = 0, l1_w = 0;
                    for (unsigned kt = 0; kt < 64u; ++kt) {
                        const uint8_t *grp = tbase + (size_t)kt * gb;
                        if (type == APX_Q4_K) {
                            const float sf = apx_f16_value(w8_rd16(grp + 4u * r));
                            const float mn = apx_f16_value(w8_rd16(grp + 4u * r + 2u));
                            const int alpha = (int)lrintf(sf * sc_q6);
                            const int beta = (int)lrintf(-mn * sc_q6);
                            for (unsigned j = 0; j < 4u; ++j) {
                                const uint32_t w32 = w8_rd32(grp + 128u + j * 128u + 4u * r);
                                for (unsigned tt = 0; tt < 4u; ++tt) {
                                    const unsigned b = (w32 >> (8u * tt)) & 0xffu;
                                    const int q0 = (int)(b & 0xfu);
                                    const int q1 = (int)(b >> 4u);
                                    const int w0 = w8_rshift_rnd_s8(beta + alpha * q0, 6);
                                    const int w1 = w8_rshift_rnd_s8(beta + alpha * q1, 6);
                                    const unsigned kk = kt * 32u + 8u * j + 2u * tt;
                                    acc += (int)aq[kk] * w0 + (int)aq[kk + 1u] * w1;
                                    sum_w += w0 + w1;
                                    l1_w += (w0 < 0 ? -w0 : w0) + (w1 < 0 ? -w1 : w1);
                                }
                            }
                        } else {
                            for (unsigned h = 0; h < 2u; ++h) {
                                const float sf = apx_f16_value(w8_rd16(grp + 4u * r + 2u * h));
                                const int mh = (int)lrintf(sf * sc_q6_k6);
                                const uint8_t *sbase = grp + 128u + h * 384u;
                                const uint32_t hv = w8_rd32(sbase + 256u + 4u * r);
                                for (unsigned cj = 0; cj < 2u; ++cj) {
                                    const unsigned j = 2u * h + cj;
                                    const uint32_t lw = w8_rd32(sbase + cj * 128u + 4u * r);
                                    const unsigned be = (hv >> (16u * cj)) & 0xffu;
                                    const unsigned bo = (hv >> (16u * cj + 8u)) & 0xffu;
                                    for (unsigned tt = 0; tt < 4u; ++tt) {
                                        const unsigned b = (lw >> (8u * tt)) & 0xffu;
                                        const int u0 = (int)((b & 0xfu) | (((be >> (2u * tt)) & 3u) << 4u)) - 32;
                                        const int u1 = (int)((b >> 4u) | (((bo >> (2u * tt)) & 3u) << 4u)) - 32;
                                        const int w0 = w8_rshift_rnd_s8(mh * u0, 8);
                                        const int w1 = w8_rshift_rnd_s8(mh * u1, 8);
                                        const unsigned kk = kt * 32u + 8u * j + 2u * tt;
                                        acc += (int)aq[kk] * w0 + (int)aq[kk + 1u] * w1;
                                        sum_w += w0 + w1;
                                        l1_w += (w0 < 0 ? -w0 : w0) + (w1 < 0 ? -w1 : w1);
                                    }
                                }
                            }
                        }
                    }
                    const uint32_t max_mag = (uint32_t)(l1_w << 7);
                    int p = 0;
                    if (max_mag != 0u) {
                        const int clz = __builtin_clz(max_mag);
                        p = 17 - clz;
                        if (p < 0) p = 0;
                    }
                    const int32_t rnd = (1 << p) >> 1;
                    const int32_t ib = (32768 << p) + rnd - (sum_w << 7);
                    const int32_t shifted = acc + ib;
                    const uint8_t o_hi = (uint8_t)((shifted >> (p + 8)) & 0xff);
                    const uint8_t o_lo = (uint8_t)((shifted >> p) & 0xff);
                    const int16_t recon = (int16_t)(((int)(int8_t)(o_hi ^ 0x80u) << 8) | (int)o_lo);
                    const float scale_const = (type == APX_Q6_K) ? (32.0f / 127.0f) : (1.0f / 127.0f);
                    const float dw = wmax * scale_const * (float)(1 << p);
                    yr[ct * 32u + r] += (float)recon * da * dw;
                }
            }
        }
    }
    return 0;
}
#endif

#if defined(__hexagon__) && __HEXAGON_ARCH__ == 79

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

extern void apx_hmx_w8a8_load_bias4(const void *bias4);
extern void apx_hmx_w8a8_64x64_2k(const void *act, const void *wt_pair, void *out4);

static inline HVX_Vector w8_ld128(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 128), 128);
    return v;
}
static inline HVX_Vector w8_ld128u(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v, p, 128);
    return v;
}
static inline void w8_st128(void *p, HVX_Vector v) {
    __builtin_memcpy(__builtin_assume_aligned(p, 128), &v, 128);
}
static inline void w8_l2fetch(const void *p, uint32_t width, uint32_t stride, uint32_t height) {
    const uint64_t ctrl = Q6_P_combine_RR((int)stride, Q6_R_combine_RlRl((int)width, (int)height));
    Q6_l2fetch_AP((void *)(uintptr_t)p, ctrl);
}
static inline float w8_rcp_f(float s) {
    if (!(s > 1e-30f)) return 0.0f;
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
static inline HVX_Vector w8_splat(uint32_t u) {
    return Q6_V_vsplat_R((int)u);
}
static inline HVX_Vector w8_splatf(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, 4);
    return Q6_V_vsplat_R((int)bits);
}
static inline float w8_lane0_sf(HVX_Vector v) {
    const int32_t bits = Q6_R_vextract_VR(v, 0);
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}
static inline float w8_hmax_sf(HVX_Vector v) {
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    return w8_lane0_sf(v);
}
static inline float w8_hsum_sf(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    return w8_lane0_sf(v);
}

/* ---- 1. Activation quantization: FP32 rows -> u8 zp=128 (:cm 64x32 tiles) ----
 * Split into noinline pass1/pass2 helpers so Clang keeps 0 HVX stack spills. */
static __attribute__((noinline)) void w8_pack_pass1(
    const float *p0, unsigned x_stride, int v0, int v1, int v2, int v3,
    float amax[4]) {
    const HVX_Vector abs_mask = w8_splat(0x7fffffffu);
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector mx0 = zero, mx1 = zero, mx2 = zero, mx3 = zero;
    const float *p1 = p0 + x_stride;
    const float *p2 = p1 + x_stride;
    const float *p3 = p2 + x_stride;
    if (v3) {
        for (unsigned kt = 0; kt < 64u; ++kt) {
            const unsigned off = kt * 32u;
            mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, Q6_V_vand_VV(w8_ld128(p0 + off), abs_mask));
            mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, Q6_V_vand_VV(w8_ld128(p1 + off), abs_mask));
            mx2 = Q6_Vsf_vfmax_VsfVsf(mx2, Q6_V_vand_VV(w8_ld128(p2 + off), abs_mask));
            mx3 = Q6_Vsf_vfmax_VsfVsf(mx3, Q6_V_vand_VV(w8_ld128(p3 + off), abs_mask));
        }
    } else {
        for (unsigned kt = 0; kt < 64u; ++kt) {
            const unsigned off = kt * 32u;
            if (v0) mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, Q6_V_vand_VV(w8_ld128(p0 + off), abs_mask));
            if (v1) mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, Q6_V_vand_VV(w8_ld128(p1 + off), abs_mask));
            if (v2) mx2 = Q6_Vsf_vfmax_VsfVsf(mx2, Q6_V_vand_VV(w8_ld128(p2 + off), abs_mask));
        }
    }
    amax[0] = v0 ? w8_hmax_sf(mx0) : 0.0f;
    amax[1] = v1 ? w8_hmax_sf(mx1) : 0.0f;
    amax[2] = v2 ? w8_hmax_sf(mx2) : 0.0f;
    amax[3] = v3 ? w8_hmax_sf(mx3) : 0.0f;
}

static __attribute__((noinline)) void w8_pack_pass2(
    const float *p0, unsigned x_stride, uint8_t *tile_dst,
    const float amax[4], int v0, int v1, int v2, int v3) {
    const HVX_Vector v_128p5 = w8_splat(0x43008000u);
    const HVX_Vector v_min_u8 = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8 = Q6_Vh_vsplat_R(255);
    const float *p1 = p0 + x_stride;
    const float *p2 = p1 + x_stride;
    const float *p3 = p2 + x_stride;
    const HVX_Vector inv0 = w8_splatf(v0 ? 127.0f * w8_rcp_f(amax[0]) : 0.0f);
    const HVX_Vector inv1 = w8_splatf(v1 ? 127.0f * w8_rcp_f(amax[1]) : 0.0f);
    const HVX_Vector inv2 = w8_splatf(v2 ? 127.0f * w8_rcp_f(amax[2]) : 0.0f);
    const HVX_Vector inv3 = w8_splatf(v3 ? 127.0f * w8_rcp_f(amax[3]) : 0.0f);
    if (v0 && v1 && v2 && v3) {
        for (unsigned kt = 0; kt < 64u; ++kt) {
            const unsigned off = kt * 32u;
            HVX_Vector y0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p0 + off), inv0), v_128p5)));
            HVX_Vector y1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p1 + off), inv1), v_128p5)));
            HVX_Vector y2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p2 + off), inv2), v_128p5)));
            HVX_Vector y3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p3 + off), inv3), v_128p5)));
            HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
            HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES, Q6_Vb_vpacke_VhVh(vh23, vh01));
        }
    } else if (!v0 && !v1 && !v2 && !v3) {
        const HVX_Vector v_zp_128 = Q6_Vb_vsplat_R((int)0x80);
        for (unsigned kt = 0; kt < 64u; ++kt)
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES, v_zp_128);
    } else {
        const HVX_Vector y_pad = Q6_V_vsplat_R(128);
        for (unsigned kt = 0; kt < 64u; ++kt) {
            const unsigned off = kt * 32u;
            HVX_Vector y0 = v0 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p0 + off), inv0), v_128p5))) : y_pad;
            HVX_Vector y1 = v1 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p1 + off), inv1), v_128p5))) : y_pad;
            HVX_Vector y2 = v2 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p2 + off), inv2), v_128p5))) : y_pad;
            HVX_Vector y3 = v3 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p3 + off), inv3), v_128p5))) : y_pad;
            HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
            HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES, Q6_Vb_vpacke_VhVh(vh23, vh01));
        }
    }
}

void apx_hmx_w8a8_pack_act_range(
    const float *x, unsigned cols, unsigned tokens, unsigned x_stride,
    uint8_t *act_vtcm, float *da_vtcm, unsigned n_row_tiles_64,
    unsigned unit0, unsigned unit1) {
    const unsigned n_groups = cols / 2048u;
    const unsigned n_k_tiles = cols / 32u;
    const unsigned total = n_row_tiles_64 * n_groups * 16u;
    if (unit1 > total) unit1 = total;
    if (unit0 >= unit1) return;

    const float inv127 = 1.0f / 127.0f;
    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned rg = u & 15u;
        const unsigned ig = u >> 4u;
        const unsigned g = ig % n_groups;
        const unsigned i = ig / n_groups;
        const unsigned r_base = i * 64u + rg * 4u;
        const unsigned k_base = g * 2048u;
        if (r_base + 4u < tokens)
            w8_l2fetch(x + (size_t)(r_base + 4u) * x_stride + k_base,
                       8192u, x_stride * 4u, 4u);

        const int v0 = (r_base + 0u) < tokens;
        const int v1 = (r_base + 1u) < tokens;
        const int v2 = (r_base + 2u) < tokens;
        const int v3 = (r_base + 3u) < tokens;
        const float *p0 = x + (size_t)r_base * x_stride + k_base;
        float amax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (v0) w8_pack_pass1(p0, x_stride, v0, v1, v2, v3, amax);

        float *da_dst = da_vtcm + (size_t)g * (n_row_tiles_64 * 64u) + r_base;
        da_dst[0] = amax[0] * inv127;
        da_dst[1] = amax[1] * inv127;
        da_dst[2] = amax[2] * inv127;
        da_dst[3] = amax[3] * inv127;

        uint8_t *tile_dst = act_vtcm + ((size_t)i * n_k_tiles + (size_t)g * 64u) * APX_W8A8_ACT_TILE_BYTES + rg * 128u;
        w8_pack_pass2(p0, x_stride, tile_dst, amax, v0, v1, v2, v3);
    }
}

/* ---- 1b. Fused RMSNorm + W8A8 activation pack (cols == 2048) ---- */
static __attribute__((noinline)) void w8_rms_pack_pass1(
    const float *p0, unsigned x_stride, const float *w_rms,
    int v0, int v1, int v2, int v3, float ssq[4], float amax[4]) {
    const HVX_Vector abs_mask = w8_splat(0x7fffffffu);
    const float *p1 = p0 + x_stride;
    const float *p2 = p1 + x_stride;
    const float *p3 = p2 + x_stride;
    if (v3) {
        /* Peel kt=0 so s0..s3 never start from Q6_V_vzero() (avoids Hexagon LLVM
         * 21.0.04 double sf->qf32 PHI conversion across branches/loops). */
        const HVX_Vector wv0 = w8_ld128u(w_rms);
        const HVX_Vector a0 = w8_ld128(p0);
        HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(a0, a0);
        HVX_Vector m0 = Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a0, wv0)), abs_mask);
        const HVX_Vector a1 = w8_ld128(p1);
        HVX_Vector s1 = Q6_Vqf32_vmpy_VsfVsf(a1, a1);
        HVX_Vector m1 = Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a1, wv0)), abs_mask);
        const HVX_Vector a2 = w8_ld128(p2);
        HVX_Vector s2 = Q6_Vqf32_vmpy_VsfVsf(a2, a2);
        HVX_Vector m2 = Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a2, wv0)), abs_mask);
        const HVX_Vector a3 = w8_ld128(p3);
        HVX_Vector s3 = Q6_Vqf32_vmpy_VsfVsf(a3, a3);
        HVX_Vector m3 = Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a3, wv0)), abs_mask);
        for (unsigned kt = 1u; kt < 64u; ++kt) {
            const unsigned off = kt * 32u;
            const HVX_Vector wv = w8_ld128u(w_rms + off);
            const HVX_Vector x0 = w8_ld128(p0 + off);
            s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(x0, x0));
            m0 = Q6_Vsf_vfmax_VsfVsf(m0, Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, wv)), abs_mask));
            const HVX_Vector x1 = w8_ld128(p1 + off);
            s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(x1, x1));
            m1 = Q6_Vsf_vfmax_VsfVsf(m1, Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, wv)), abs_mask));
            const HVX_Vector x2 = w8_ld128(p2 + off);
            s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2, Q6_Vqf32_vmpy_VsfVsf(x2, x2));
            m2 = Q6_Vsf_vfmax_VsfVsf(m2, Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, wv)), abs_mask));
            const HVX_Vector x3 = w8_ld128(p3 + off);
            s3 = Q6_Vqf32_vadd_Vqf32Vqf32(s3, Q6_Vqf32_vmpy_VsfVsf(x3, x3));
            m3 = Q6_Vsf_vfmax_VsfVsf(m3, Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, wv)), abs_mask));
        }
        ssq[0] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s0));
        ssq[1] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s1));
        ssq[2] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s2));
        ssq[3] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s3));
        amax[0] = w8_hmax_sf(m0);
        amax[1] = w8_hmax_sf(m1);
        amax[2] = w8_hmax_sf(m2);
        amax[3] = w8_hmax_sf(m3);
        return;
    }

    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector s0 = zero, s1 = zero, s2 = zero;
    HVX_Vector m0 = zero, m1 = zero, m2 = zero;
    for (unsigned kt = 0; kt < 64u; ++kt) {
        const unsigned off = kt * 32u;
        const HVX_Vector wv = w8_ld128u(w_rms + off);
        if (v0) {
            const HVX_Vector x0 = w8_ld128(p0 + off);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
            m0 = Q6_Vsf_vfmax_VsfVsf(m0, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(x0, wv), abs_mask));
        }
        if (v1) {
            const HVX_Vector x1 = w8_ld128(p1 + off);
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(x1, x1));
            m1 = Q6_Vsf_vfmax_VsfVsf(m1, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(x1, wv), abs_mask));
        }
        if (v2) {
            const HVX_Vector x2 = w8_ld128(p2 + off);
            s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(x2, x2));
            m2 = Q6_Vsf_vfmax_VsfVsf(m2, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(x2, wv), abs_mask));
        }
    }
    ssq[0] = v0 ? w8_hsum_sf(s0) : 0.0f;
    ssq[1] = v1 ? w8_hsum_sf(s1) : 0.0f;
    ssq[2] = v2 ? w8_hsum_sf(s2) : 0.0f;
    ssq[3] = 0.0f;
    amax[0] = v0 ? w8_hmax_sf(m0) : 0.0f;
    amax[1] = v1 ? w8_hmax_sf(m1) : 0.0f;
    amax[2] = v2 ? w8_hmax_sf(m2) : 0.0f;
    amax[3] = 0.0f;
}

static __attribute__((noinline)) void w8_rms_pack_pass2(
    const float *p0, unsigned x_stride, const float *w_rms, uint8_t *tile_dst,
    const float amax[4], int v0, int v1, int v2, int v3) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector v_128p5 = w8_splat(0x43008000u);
    const HVX_Vector v_min_u8 = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8 = Q6_Vh_vsplat_R(255);
    const float *p1 = p0 + x_stride;
    const float *p2 = p1 + x_stride;
    const float *p3 = p2 + x_stride;
    const HVX_Vector inv0_qf = Q6_Vqf32_vadd_VsfVsf(w8_splatf(v0 ? 127.0f * w8_rcp_f(amax[0]) : 0.0f), zero);
    const HVX_Vector inv1_qf = Q6_Vqf32_vadd_VsfVsf(w8_splatf(v1 ? 127.0f * w8_rcp_f(amax[1]) : 0.0f), zero);
    const HVX_Vector inv2_qf = Q6_Vqf32_vadd_VsfVsf(w8_splatf(v2 ? 127.0f * w8_rcp_f(amax[2]) : 0.0f), zero);
    const HVX_Vector inv3_qf = Q6_Vqf32_vadd_VsfVsf(w8_splatf(v3 ? 127.0f * w8_rcp_f(amax[3]) : 0.0f), zero);
    if (v0 && v1 && v2 && v3) {
        for (unsigned kt = 0; kt < 64u; ++kt) {
            const unsigned off = kt * 32u;
            const HVX_Vector wv = w8_ld128u(w_rms + off);
            HVX_Vector y0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p0 + off), wv), inv0_qf), v_128p5)));
            HVX_Vector y1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p1 + off), wv), inv1_qf), v_128p5)));
            HVX_Vector y2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p2 + off), wv), inv2_qf), v_128p5)));
            HVX_Vector y3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p3 + off), wv), inv3_qf), v_128p5)));
            HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
            HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES, Q6_Vb_vpacke_VhVh(vh23, vh01));
        }
    } else if (!v0 && !v1 && !v2 && !v3) {
        const HVX_Vector v_zp_128 = Q6_Vb_vsplat_R((int)0x80);
        for (unsigned kt = 0; kt < 64u; ++kt)
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES, v_zp_128);
    } else {
        const HVX_Vector y_pad = Q6_V_vsplat_R(128);
        for (unsigned kt = 0; kt < 64u; ++kt) {
            const unsigned off = kt * 32u;
            const HVX_Vector wv = w8_ld128u(w_rms + off);
            HVX_Vector y0 = v0 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p0 + off), wv), inv0_qf), v_128p5))) : y_pad;
            HVX_Vector y1 = v1 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p1 + off), wv), inv1_qf), v_128p5))) : y_pad;
            HVX_Vector y2 = v2 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p2 + off), wv), inv2_qf), v_128p5))) : y_pad;
            HVX_Vector y3 = v3 ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p3 + off), wv), inv3_qf), v_128p5))) : y_pad;
            HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
            HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES, Q6_Vb_vpacke_VhVh(vh23, vh01));
        }
    }
}

void apx_hmx_w8a8_rms_pack_range(
    const float *x, const float *w_rms, unsigned cols, float eps,
    unsigned tokens, unsigned x_stride, uint8_t *act_vtcm, float *da_vtcm,
    unsigned n_row_tiles_64, unsigned unit0, unsigned unit1) {
    (void)cols;
    const unsigned total = n_row_tiles_64 * 16u;
    if (unit1 > total) unit1 = total;
    if (unit0 >= unit1) return;

    const float inv_n = 1.0f / 2048.0f;
    const float inv127 = 1.0f / 127.0f;
    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned rg = u & 15u;
        const unsigned i = u >> 4u;
        const unsigned r_base = i * 64u + rg * 4u;
        if (r_base + 4u < tokens)
            w8_l2fetch(x + (size_t)(r_base + 4u) * x_stride, 8192u, x_stride * 4u, 4u);

        const int v0 = (r_base + 0u) < tokens;
        const int v1 = (r_base + 1u) < tokens;
        const int v2 = (r_base + 2u) < tokens;
        const int v3 = (r_base + 3u) < tokens;
        const float *p0 = x + (size_t)r_base * x_stride;
        float ssq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float amax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (v0) w8_rms_pack_pass1(p0, x_stride, w_rms, v0, v1, v2, v3, ssq, amax);

        float *da_dst = da_vtcm + r_base;
        da_dst[0] = v0 ? (amax[0] * w8_rcp_f(sqrtf(ssq[0] * inv_n + eps))) * inv127 : 0.0f;
        da_dst[1] = v1 ? (amax[1] * w8_rcp_f(sqrtf(ssq[1] * inv_n + eps))) * inv127 : 0.0f;
        da_dst[2] = v2 ? (amax[2] * w8_rcp_f(sqrtf(ssq[2] * inv_n + eps))) * inv127 : 0.0f;
        da_dst[3] = v3 ? (amax[3] * w8_rcp_f(sqrtf(ssq[3] * inv_n + eps))) * inv127 : 0.0f;

        uint8_t *tile_dst = act_vtcm + (size_t)i * 64u * APX_W8A8_ACT_TILE_BYTES + rg * 128u;
        w8_rms_pack_pass2(p0, x_stride, w_rms, tile_dst, amax, v0, v1, v2, v3);
    }
}

/* ---- 2. Weight rescale: layout4 Q4_K/Q6_K -> interleaved weight.b:deep + bias ---- */
static inline void w8_emit_scales_bias(HVX_Vector v_wmax_sf, float scale_const,
                                       HVX_Vector v_sum_w, HVX_Vector v_l1_w,
                                       float *dst_dw, uint8_t *bias_hi, uint8_t *bias_lo) {
    HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_w, 7);
    HVX_Vector v_p = Q6_Vw_vmax_VwVw(
        Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(17), Q6_Vuw_vcl0_Vuw(v_max_mag)));
    HVX_Vector v_rnd = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p), 1);
    HVX_Vector v_ib = Q6_Vw_vsub_VwVw(
        Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(32768), v_p), v_rnd),
        Q6_Vw_vasl_VwR(v_sum_w, 7));

    HVX_Vector v_dw_base = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_wmax_sf, w8_splatf(scale_const)));
    HVX_Vector v_pow2_sf = Q6_Vsf_equals_Vw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p));
    w8_st128(dst_dw, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_dw_base, v_pow2_sf)));

    HVX_Vector v_exp_hi = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p), 10);
    HVX_Vector v_exp_lo = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p), 10);
    w8_st128(bias_hi, v_exp_hi);
    w8_st128(bias_hi + 128u, v_ib);
    w8_st128(bias_lo, v_exp_lo);
    w8_st128(bias_lo + 128u, v_ib);
}

static inline HVX_Vector w8_qf_to_i32_rnd(HVX_Vector v_qf) {
    const HVX_Vector magic = w8_splat(0x4b400000u); /* 1.5 * 2^23 */
    const HVX_Vector z = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_qf, magic));
    return Q6_Vw_vsub_VwVw(z, magic);
}

static inline HVX_Vector w8_rcp_sf(HVX_Vector x) {
    const HVX_Vector magic = w8_splat(0x7ef311c3u);
    const HVX_Vector two = w8_splatf(2.0f);
    const HVX_Vector eps = w8_splatf(1e-30f);
    HVX_Vector y = Q6_Vw_vsub_VwVw(magic, x);
    y = Q6_Vsf_vmpy_VsfVsf(y, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(x, y)));
    y = Q6_Vsf_vmpy_VsfVsf(y, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(x, y)));
    y = Q6_Vsf_vmpy_VsfVsf(y, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(x, y)));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, eps), y, Q6_V_vzero());
}

static __attribute__((noinline)) void w8_rescale_q4_group(
    const uint8_t *src_base, uint8_t *dst_wt, float *dst_dw,
    uint8_t *bias_hi, uint8_t *bias_lo) {
    const HVX_Vector abs_mask = w8_splat(0x7fffffffu);
    const HVX_Vector v_15 = w8_splatf(15.0f);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_mask0f = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);

    HVX_Vector v_wmax = v_zero;
    for (unsigned kt = 0; kt < 64u; ++kt) {
        const uint8_t *grp = src_base + (size_t)kt * APX_TILE_Q4_GROUP_BYTES;
        HVX_VectorPair sp = Q6_Wsf_vcvt_Vhf(w8_ld128(grp));
        HVX_Vector sf = Q6_V_lo_W(sp);
        HVX_Vector mn = Q6_V_hi_W(sp);
        HVX_Vector e0 = Q6_V_vand_VV(mn, abs_mask);
        HVX_Vector w15 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(sf, v_15), mn);
        HVX_Vector e1 = Q6_V_vand_VV(w15, abs_mask);
        v_wmax = Q6_Vsf_vfmax_VsfVsf(v_wmax, Q6_Vsf_vfmax_VsfVsf(e0, e1));
    }

    const HVX_Vector v_sc = Q6_Vsf_vmpy_VsfVsf(w8_rcp_sf(v_wmax), w8_splatf(8128.0f));

    HVX_Vector v_sum_w = v_zero;
    HVX_Vector v_l1_w = v_zero;
    for (unsigned kt = 0; kt < 64u; ++kt) {
        const uint8_t *grp = src_base + (size_t)kt * APX_TILE_Q4_GROUP_BYTES;
        HVX_Vector *tile_dst = (HVX_Vector *)(dst_wt + (size_t)kt * APX_W8A8_WT_PAIR_BYTES);
        HVX_VectorPair sp = Q6_Wsf_vcvt_Vhf(w8_ld128(grp));
        HVX_Vector sf = Q6_V_lo_W(sp);
        HVX_Vector mn = Q6_V_hi_W(sp);
        /* Round sf*sc and -mn*sc to int16, then duplicate into both halfwords. */
        HVX_Vector a_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(sf, v_sc));
        HVX_Vector neg_mn = Q6_V_vxor_VV(mn, w8_splat(0x80000000u));
        HVX_Vector b_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(neg_mn, v_sc));
        HVX_Vector alpha_h = Q6_Vh_vshuffe_VhVh(a_i32, a_i32);
        HVX_Vector beta_h = Q6_Vh_vshuffe_VhVh(b_i32, b_i32);

        for (unsigned j = 0; j < 4u; ++j) {
            HVX_Vector vq = w8_ld128(grp + 128u + j * 128u);
            HVX_Vector v_lo = Q6_V_vand_VV(vq, v_mask0f);
            HVX_Vector v_hi = Q6_Vub_vlsr_VubR(vq, 4);
            HVX_VectorPair pe = Q6_Wh_vmpy_VbVb(v_lo, v_ones_s8);
            HVX_VectorPair po = Q6_Wh_vmpy_VbVb(v_hi, v_ones_s8);
            HVX_Vector p04 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(pe), alpha_h);
            HVX_Vector p26 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(pe), alpha_h);
            HVX_Vector p15 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(po), alpha_h);
            HVX_Vector p37 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(po), alpha_h);
            HVX_Vector even_02 = Q6_Vh_vshuffe_VhVh(p26, p04);
            HVX_Vector even_46 = Q6_Vh_vshuffo_VhVh(p26, p04);
            HVX_Vector odd_13 = Q6_Vh_vshuffe_VhVh(p37, p15);
            HVX_Vector odd_57 = Q6_Vh_vshuffo_VhVh(p37, p15);
            HVX_Vector W0 = Q6_Vb_vasr_VhVhR_rnd_sat(odd_13, even_02, 6);
            HVX_Vector W1 = Q6_Vb_vasr_VhVhR_rnd_sat(odd_57, even_46, 6);
            tile_dst[2u * j + 0u] = W0;
            tile_dst[2u * j + 1u] = W1;
            v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, W0, v_ones_s8), W1, v_ones_s8);
            v_l1_w = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(W0), v_ones_s8), Q6_Vb_vabs_Vb(W1), v_ones_s8);
        }
    }
    w8_emit_scales_bias(v_wmax, 1.0f / 127.0f, v_sum_w, v_l1_w, dst_dw, bias_hi, bias_lo);
}

static __attribute__((noinline)) void w8_rescale_q6_group(
    const uint8_t *src_base, uint8_t *dst_wt, float *dst_dw,
    uint8_t *bias_hi, uint8_t *bias_lo) {
    const HVX_Vector abs_mask = w8_splat(0x7fffffffu);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_mask4 = w8_splat(0x0fu);
    const HVX_Vector v_maskff0 = w8_splat(0xff0u);
    const HVX_Vector v_mask30 = w8_splat(0x30u);
    const HVX_Vector v_k32 = w8_splat(32u);
    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);

    HVX_Vector v_wmax = v_zero;
    for (unsigned kt = 0; kt < 64u; ++kt) {
        const uint8_t *grp = src_base + (size_t)kt * APX_TILE_Q6_GROUP_BYTES;
        HVX_VectorPair sp = Q6_Wsf_vcvt_Vhf(w8_ld128(grp));
        HVX_Vector e0 = Q6_V_vand_VV(Q6_V_lo_W(sp), abs_mask);
        HVX_Vector e1 = Q6_V_vand_VV(Q6_V_hi_W(sp), abs_mask);
        v_wmax = Q6_Vsf_vfmax_VsfVsf(v_wmax, Q6_Vsf_vfmax_VsfVsf(e0, e1));
    }

    const HVX_Vector v_sc = Q6_Vsf_vmpy_VsfVsf(w8_rcp_sf(v_wmax), w8_splatf(1016.0f));

    HVX_Vector v_sum_w = v_zero;
    HVX_Vector v_l1_w = v_zero;
    for (unsigned kt = 0; kt < 64u; ++kt) {
        const uint8_t *grp = src_base + (size_t)kt * APX_TILE_Q6_GROUP_BYTES;
        HVX_Vector *tile_dst = (HVX_Vector *)(dst_wt + (size_t)kt * APX_W8A8_WT_PAIR_BYTES);
        HVX_VectorPair sp = Q6_Wsf_vcvt_Vhf(w8_ld128(grp));
        HVX_Vector sfh[2] = { Q6_V_lo_W(sp), Q6_V_hi_W(sp) };

        for (unsigned h = 0; h < 2u; ++h) {
            HVX_Vector m_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(sfh[h], v_sc));
            HVX_Vector m_h = Q6_Vh_vshuffe_VhVh(m_i32, m_i32);
            const uint8_t *base = grp + 128u + h * 384u;
            HVX_Vector l0 = w8_ld128(base);
            HVX_Vector l1 = w8_ld128(base + 128u);
            HVX_Vector hv = w8_ld128(base + 256u);
            for (unsigned cj = 0; cj < 2u; ++cj) {
                HVX_Vector lw = cj ? l1 : l0;
                HVX_Vector hb = cj ? Q6_Vuw_vlsr_VuwR(hv, 16) : hv;
                HVX_Vector be4 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(hb, 4), v_maskff0);
                HVX_Vector bo4 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(hb, 8), 4), v_maskff0);
                /* Split tt=0..1 and tt=2..3 to halve live HVX registers.
                 * Q6_Vb_vround_VhVh_sat natively shifts right by 8 with round+sat. */
                HVX_Vector pe0, pe1, po0, po1;
                {
                    HVX_Vector x0 = lw;
                    HVX_Vector u0 = Q6_V_vor_VV(Q6_V_vand_VV(x0, v_mask4),
                                                Q6_V_vand_VV(be4, v_mask30));
                    HVX_Vector u1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x0, 4), v_mask4),
                                                Q6_V_vand_VV(bo4, v_mask30));
                    pe0 = Q6_Vh_vmpyi_VhVh(Q6_Vw_vsub_VwVw(u0, v_k32), m_h);
                    po0 = Q6_Vh_vmpyi_VhVh(Q6_Vw_vsub_VwVw(u1, v_k32), m_h);
                }
                {
                    HVX_Vector x1 = Q6_Vuw_vlsr_VuwR(lw, 8);
                    HVX_Vector u0 = Q6_V_vor_VV(Q6_V_vand_VV(x1, v_mask4),
                                                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(be4, 2), v_mask30));
                    HVX_Vector u1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x1, 4), v_mask4),
                                                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(bo4, 2), v_mask30));
                    pe1 = Q6_Vh_vmpyi_VhVh(Q6_Vw_vsub_VwVw(u0, v_k32), m_h);
                    po1 = Q6_Vh_vmpyi_VhVh(Q6_Vw_vsub_VwVw(u1, v_k32), m_h);
                }
                HVX_Vector even_02 = Q6_Vh_vshuffe_VhVh(pe1, pe0);
                HVX_Vector odd_13 = Q6_Vh_vshuffe_VhVh(po1, po0);
                HVX_Vector W0 = Q6_Vb_vround_VhVh_sat(odd_13, even_02);
                const unsigned j = 2u * h + cj;
                tile_dst[2u * j + 0u] = W0;
                v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, W0, v_ones_s8);
                v_l1_w = Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(W0), v_ones_s8);

                {
                    HVX_Vector x2 = Q6_Vuw_vlsr_VuwR(lw, 16);
                    HVX_Vector u0 = Q6_V_vor_VV(Q6_V_vand_VV(x2, v_mask4),
                                                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(be4, 4), v_mask30));
                    HVX_Vector u1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x2, 4), v_mask4),
                                                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(bo4, 4), v_mask30));
                    pe0 = Q6_Vh_vmpyi_VhVh(Q6_Vw_vsub_VwVw(u0, v_k32), m_h);
                    po0 = Q6_Vh_vmpyi_VhVh(Q6_Vw_vsub_VwVw(u1, v_k32), m_h);
                }
                {
                    HVX_Vector x3 = Q6_Vuw_vlsr_VuwR(lw, 24);
                    HVX_Vector u0 = Q6_V_vor_VV(Q6_V_vand_VV(x3, v_mask4),
                                                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(be4, 6), v_mask30));
                    HVX_Vector u1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x3, 4), v_mask4),
                                                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(bo4, 6), v_mask30));
                    pe1 = Q6_Vh_vmpyi_VhVh(Q6_Vw_vsub_VwVw(u0, v_k32), m_h);
                    po1 = Q6_Vh_vmpyi_VhVh(Q6_Vw_vsub_VwVw(u1, v_k32), m_h);
                }
                HVX_Vector even_46 = Q6_Vh_vshuffe_VhVh(pe1, pe0);
                HVX_Vector odd_57 = Q6_Vh_vshuffe_VhVh(po1, po0);
                HVX_Vector W1 = Q6_Vb_vround_VhVh_sat(odd_57, even_46);
                tile_dst[2u * j + 1u] = W1;
                v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, W1, v_ones_s8);
                v_l1_w = Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(W1), v_ones_s8);
            }
        }
    }
    w8_emit_scales_bias(v_wmax, 32.0f / 127.0f, v_sum_w, v_l1_w, dst_dw, bias_hi, bias_lo);
}

/* ---- 2b. Layout 5 pass-2-only rescale (offline w8_meta supplies sc/dw/bias4) ---- */
static inline HVX_Vector w8_l5_u8_byte(HVX_Vector v, unsigned idx, HVX_Vector mff) {
    return idx ? Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v, 8u * idx), mff) : Q6_V_vand_VV(v, mff);
}
static inline HVX_Vector w8_l5_i8_byte(HVX_Vector v, unsigned idx) {
    return Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(v, 24u - 8u * idx), 24u);
}

static __attribute__((noinline)) void w8_rescale_q4_layout5(
    const uint8_t *src_g, uint8_t *dst_wt, HVX_Vector v_sc) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_mask0f = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector m0f = w8_splat(0x0f0f0f0fu);
    const HVX_Vector m3f = w8_splat(0x3f3f3f3fu);
    const HVX_Vector m30 = w8_splat(0x30303030u);
    const HVX_Vector mff = w8_splat(0x000000ffu);
    const HVX_Vector sign_bit = w8_splat(0x80000000u);

    for (unsigned b = 0; b < 8u; ++b) {
        const uint8_t *sb = src_g + (size_t)b * APX_COMPACT_Q4_SB_BYTES;
        const HVX_VectorPair dp = Q6_Wsf_vcvt_Vhf(w8_ld128(sb));
        const HVX_Vector d_sc = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dp), v_sc);
        const HVX_Vector neg_m_sc = Q6_Vsf_vmpy_VsfVsf(Q6_V_vxor_VV(Q6_V_hi_W(dp), sign_bit), v_sc);
        {
            const HVX_Vector s03 = Q6_V_vand_VV(w8_ld128(sb + 128u), m3f);
            const HVX_Vector m03 = Q6_V_vand_VV(w8_ld128(sb + 256u), m3f);
            for (unsigned gb = 0; gb < 4u; ++gb) {
                const HVX_Vector sv = w8_l5_u8_byte(s03, gb, mff);
                const HVX_Vector nv = w8_l5_u8_byte(m03, gb, mff);
                const HVX_Vector a_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(d_sc, Q6_Vsf_equals_Vw(sv)));
                const HVX_Vector b_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(neg_m_sc, Q6_Vsf_equals_Vw(nv)));
                const HVX_Vector alpha_h = Q6_Vh_vshuffe_VhVh(a_i32, a_i32);
                const HVX_Vector beta_h = Q6_Vh_vshuffe_VhVh(b_i32, b_i32);
                const uint8_t *gd = sb + 512u + (size_t)gb * 512u;
                HVX_Vector *tile_dst = (HVX_Vector *)(dst_wt + (size_t)(b * 8u + gb) * APX_W8A8_WT_PAIR_BYTES);
                for (unsigned j = 0; j < 4u; ++j) {
                    const HVX_Vector vq = w8_ld128(gd + j * 128u);
                    const HVX_Vector lo = Q6_V_vand_VV(vq, v_mask0f);
                    const HVX_Vector hi = Q6_Vub_vlsr_VubR(vq, 4);
                    const HVX_Vector q02 = Q6_Vb_vshuffe_VbVb(v_zero, lo);
                    const HVX_Vector q46 = Q6_Vb_vshuffo_VbVb(v_zero, lo);
                    const HVX_Vector q13 = Q6_Vb_vshuffe_VbVb(v_zero, hi);
                    const HVX_Vector q57 = Q6_Vb_vshuffo_VbVb(v_zero, hi);
                    const HVX_Vector p02 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(q02, alpha_h), beta_h);
                    const HVX_Vector p13 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(q13, alpha_h), beta_h);
                    const HVX_Vector p46 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(q46, alpha_h), beta_h);
                    const HVX_Vector p57 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(q57, alpha_h), beta_h);
                    tile_dst[2u * j + 0u] = Q6_Vb_vasr_VhVhR_rnd_sat(p13, p02, 6);
                    tile_dst[2u * j + 1u] = Q6_Vb_vasr_VhVhR_rnd_sat(p57, p46, 6);
                }
            }
        }
        {
            const HVX_Vector h2 = w8_ld128(sb + 384u);
            const HVX_Vector s47 = Q6_V_vor_VV(Q6_V_vand_VV(h2, m0f),
                                               Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w8_ld128(sb + 128u), 2), m30));
            const HVX_Vector m47 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(h2, 4), m0f),
                                               Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w8_ld128(sb + 256u), 2), m30));
            for (unsigned gb = 0; gb < 4u; ++gb) {
                const HVX_Vector sv = w8_l5_u8_byte(s47, gb, mff);
                const HVX_Vector nv = w8_l5_u8_byte(m47, gb, mff);
                const HVX_Vector a_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(d_sc, Q6_Vsf_equals_Vw(sv)));
                const HVX_Vector b_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(neg_m_sc, Q6_Vsf_equals_Vw(nv)));
                const HVX_Vector alpha_h = Q6_Vh_vshuffe_VhVh(a_i32, a_i32);
                const HVX_Vector beta_h = Q6_Vh_vshuffe_VhVh(b_i32, b_i32);
                const uint8_t *gd = sb + 512u + (size_t)(gb + 4u) * 512u;
                HVX_Vector *tile_dst = (HVX_Vector *)(dst_wt + (size_t)(b * 8u + gb + 4u) * APX_W8A8_WT_PAIR_BYTES);
                for (unsigned j = 0; j < 4u; ++j) {
                    const HVX_Vector vq = w8_ld128(gd + j * 128u);
                    const HVX_Vector lo = Q6_V_vand_VV(vq, v_mask0f);
                    const HVX_Vector hi = Q6_Vub_vlsr_VubR(vq, 4);
                    const HVX_Vector q02 = Q6_Vb_vshuffe_VbVb(v_zero, lo);
                    const HVX_Vector q46 = Q6_Vb_vshuffo_VbVb(v_zero, lo);
                    const HVX_Vector q13 = Q6_Vb_vshuffe_VbVb(v_zero, hi);
                    const HVX_Vector q57 = Q6_Vb_vshuffo_VbVb(v_zero, hi);
                    const HVX_Vector p02 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(q02, alpha_h), beta_h);
                    const HVX_Vector p13 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(q13, alpha_h), beta_h);
                    const HVX_Vector p46 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(q46, alpha_h), beta_h);
                    const HVX_Vector p57 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(q57, alpha_h), beta_h);
                    tile_dst[2u * j + 0u] = Q6_Vb_vasr_VhVhR_rnd_sat(p13, p02, 6);
                    tile_dst[2u * j + 1u] = Q6_Vb_vasr_VhVhR_rnd_sat(p57, p46, 6);
                }
            }
        }
    }
}

static __attribute__((noinline)) void w8_rescale_q6_layout5(
    const uint8_t *src_g, uint8_t *dst_wt, HVX_Vector v_sc) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_32_h = Q6_Vh_vsplat_R(32);
    const HVX_Vector m0f = w8_splat(0x0f0f0f0fu);
    const HVX_Vector m30 = w8_splat(0x30303030u);

    for (unsigned pr = 0; pr < 4u; ++pr) {
        const uint8_t *pd = src_g + (size_t)pr * APX_COMPACT_Q6_PAIR_BYTES;
        const HVX_VectorPair dp = Q6_Wsf_vcvt_Vhf(w8_ld128(pd));
        const HVX_Vector dsc[2] = {
            Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dp), v_sc),
            Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dp), v_sc),
        };
        for (unsigned s = 0; s < 2u; ++s) {
            const uint8_t *sd = pd + 128u + (size_t)s * APX_COMPACT_Q6_SB_BYTES;
            for (unsigned gb = 0; gb < 8u; ++gb) {
                const HVX_Vector scw = w8_ld128(sd + (size_t)(gb >> 1) * 128u);
                const unsigned bi = (gb & 1u) * 2u;
                HVX_Vector *tile_dst = (HVX_Vector *)(dst_wt + (size_t)((pr * 2u + s) * 8u + gb) * APX_W8A8_WT_PAIR_BYTES);
                for (unsigned h = 0; h < 2u; ++h) {
                    const HVX_Vector m_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(
                        dsc[s], Q6_Vsf_equals_Vw(w8_l5_i8_byte(scw, bi + h))));
                    const HVX_Vector m_h = Q6_Vh_vshuffe_VhVh(m_i32, m_i32);
                    const uint8_t *base = sd + 512u + (size_t)(2u * gb + h) * 384u;
                    const HVX_Vector hv = w8_ld128(base + 256u); /* pre-transposed */
                    for (unsigned cj = 0; cj < 2u; ++cj) {
                        const HVX_Vector lw = w8_ld128(base + cj * 128u);
                        const HVX_Vector he = cj ? Q6_V_vand_VV(hv, m30)
                                                 : Q6_V_vand_VV(Q6_Vw_vasl_VwR(hv, 4), m30);
                        const HVX_Vector ho = cj ? Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hv, 2), m30)
                                                 : Q6_V_vand_VV(Q6_Vw_vasl_VwR(hv, 2), m30);
                        const HVX_Vector ue = Q6_V_vor_VV(Q6_V_vand_VV(lw, m0f), he);
                        const HVX_Vector uo = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(lw, 4), ho);
                        const HVX_Vector q02 = Q6_Vh_vsub_VhVh(Q6_Vb_vshuffe_VbVb(v_zero, ue), v_32_h);
                        const HVX_Vector q46 = Q6_Vh_vsub_VhVh(Q6_Vb_vshuffo_VbVb(v_zero, ue), v_32_h);
                        const HVX_Vector q13 = Q6_Vh_vsub_VhVh(Q6_Vb_vshuffe_VbVb(v_zero, uo), v_32_h);
                        const HVX_Vector q57 = Q6_Vh_vsub_VhVh(Q6_Vb_vshuffo_VbVb(v_zero, uo), v_32_h);
                        const unsigned j = 2u * h + cj;
                        tile_dst[2u * j + 0u] = Q6_Vb_vround_VhVh_sat(
                            Q6_Vh_vmpyi_VhVh(q13, m_h), Q6_Vh_vmpyi_VhVh(q02, m_h));
                        tile_dst[2u * j + 1u] = Q6_Vb_vround_VhVh_sat(
                            Q6_Vh_vmpyi_VhVh(q57, m_h), Q6_Vh_vmpyi_VhVh(q46, m_h));
                    }
                }
            }
        }
    }
}

/* unit = ct_local * n_groups + g, ct_local in [0, 2 * npairs_chunk). */
void apx_hmx_w8a8_rescale_range(
    const uint8_t *src_cbuf, uint8_t *dst_wbuf, float *dw_vtcm, uint8_t *bias_vtcm,
    const uint8_t *w8_meta, const struct apx_hmx_w8a8_plan *p, unsigned pair0,
    unsigned npairs_chunk, unsigned unit0, unsigned unit1) {
    const unsigned n_groups = p->n_groups;
    const unsigned n_kt = p->n_k_tiles;
    const unsigned gb = p->group_bytes;
    const unsigned total = (2u * npairs_chunk) * n_groups;
    if (unit1 > total) unit1 = total;
    if (unit0 >= unit1) return;

    if (p->layout == 5u) {
        const size_t tile_stride = p->chunk_weight_stride;
        const size_t g_src_bytes = (p->type == APX_Q6_K)
            ? (4u * APX_COMPACT_Q6_PAIR_BYTES)
            : (8u * APX_COMPACT_Q4_SB_BYTES);
        for (unsigned u = unit0; u < unit1; ++u) {
            const unsigned ct_local = u / n_groups;
            const unsigned g = u - ct_local * n_groups;
            const unsigned ct_global = pair0 * 2u + ct_local;
            const unsigned lp = ct_local >> 1u;
            const unsigned side = ct_local & 1u;
            const unsigned gp = ct_global >> 1u;

            const uint8_t *src_g = src_cbuf + (size_t)ct_local * tile_stride + (size_t)g * g_src_bytes;
            uint8_t *dst_wt = dst_wbuf + ((size_t)lp * n_kt + (size_t)g * 64u) * APX_W8A8_WT_PAIR_BYTES +
                              side * APX_W8A8_WT_TILE_BYTES;
            const uint8_t *mp = w8_meta + ((size_t)gp * n_groups + g) * APX_W8A8_META_PAIR_BYTES;
            const HVX_Vector v_sc = w8_ld128(mp + (size_t)side * 128u);
            w8_st128(dw_vtcm + ((size_t)ct_global * n_groups + g) * 32u,
                     w8_ld128(mp + 256u + (size_t)side * 128u));
            uint8_t *bias_base = bias_vtcm + ((size_t)gp * n_groups + g) * APX_W8A8_BIAS_PAIR_BYTES +
                                 side * (2u * APX_W8A8_BIAS_BANK_BYTES);
            const uint8_t *bsrc = mp + 512u + (size_t)side * 512u;
            w8_st128(bias_base + 0u, w8_ld128(bsrc + 0u));
            w8_st128(bias_base + 128u, w8_ld128(bsrc + 128u));
            w8_st128(bias_base + 256u, w8_ld128(bsrc + 256u));
            w8_st128(bias_base + 384u, w8_ld128(bsrc + 384u));
            if (p->type == APX_Q4_K)
                w8_rescale_q4_layout5(src_g, dst_wt, v_sc);
            else
                w8_rescale_q6_layout5(src_g, dst_wt, v_sc);
        }
        return;
    }

    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned ct_local = u / n_groups;
        const unsigned g = u - ct_local * n_groups;
        const unsigned ct_global = pair0 * 2u + ct_local;
        const unsigned lp = ct_local >> 1u;
        const unsigned side = ct_local & 1u;
        const unsigned gp = ct_global >> 1u;

        const uint8_t *src = src_cbuf + ((size_t)ct_local * n_kt + (size_t)g * 64u) * gb;
        uint8_t *dst_wt = dst_wbuf + ((size_t)lp * n_kt + (size_t)g * 64u) * APX_W8A8_WT_PAIR_BYTES +
                          side * APX_W8A8_WT_TILE_BYTES;
        float *dst_dw = dw_vtcm + ((size_t)ct_global * n_groups + g) * 32u;
        uint8_t *bias_base = bias_vtcm + ((size_t)gp * n_groups + g) * APX_W8A8_BIAS_PAIR_BYTES +
                             side * (2u * APX_W8A8_BIAS_BANK_BYTES);
        if (p->type == APX_Q4_K)
            w8_rescale_q4_group(src, dst_wt, dst_dw, bias_base, bias_base + APX_W8A8_BIAS_BANK_BYTES);
        else
            w8_rescale_q6_group(src, dst_wt, dst_dw, bias_base, bias_base + APX_W8A8_BIAS_BANK_BYTES);
    }
}

/* ---- 3. Output dequantization: u8/s8 split :cm -> FP32 row-major ----
 * Row-quad outer, sequential columns inner, zero division, native v79 sf ops.
 * unit = q * c_blocks + cb, where c_blocks in {1, 4}. */
static __attribute__((noinline)) void w8_out_ng1_unit(
    float *dst0, float *dst1, float *dst2, float *dst3, unsigned ct0, unsigned ct1,
    const uint8_t *ob, const float *dw_vtcm,
    HVX_Vector da0, HVX_Vector da1, HVX_Vector da2, HVX_Vector da3,
    int full_quad, int v1, int v2, int add_inplace) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R((int)0x80);
    const HVX_Vector zero = Q6_V_vzero();
    if (full_quad) {
        for (unsigned ct = ct0; ct < ct1; ++ct) {
            const unsigned pair = ct >> 1u;
            const unsigned side = ct & 1u;
            const HVX_Vector dw_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm + (size_t)ct * 32u), zero);
            const uint8_t *tp = ob + ((size_t)pair * 4u + side * 2u) * APX_W8A8_OUT_TILE_BYTES;
            const HVX_VectorPair vp16 = Q6_W_vshuff_VVR(
                Q6_V_vxor_VV(w8_ld128(tp), sign_80),
                w8_ld128(tp + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp16));
            const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp16));
            const unsigned off = ct * 32u;
            HVX_Vector z0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp01)), da0), dw_qf);
            HVX_Vector z1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp01)), da1), dw_qf);
            HVX_Vector z2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp23)), da2), dw_qf);
            HVX_Vector z3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp23)), da3), dw_qf);
            if (add_inplace) {
                z0 = Q6_Vqf32_vadd_Vqf32Vsf(z0, w8_ld128(dst0 + off));
                z1 = Q6_Vqf32_vadd_Vqf32Vsf(z1, w8_ld128(dst1 + off));
                z2 = Q6_Vqf32_vadd_Vqf32Vsf(z2, w8_ld128(dst2 + off));
                z3 = Q6_Vqf32_vadd_Vqf32Vsf(z3, w8_ld128(dst3 + off));
            }
            w8_st128(dst0 + off, Q6_Vsf_equals_Vqf32(z0));
            w8_st128(dst1 + off, Q6_Vsf_equals_Vqf32(z1));
            w8_st128(dst2 + off, Q6_Vsf_equals_Vqf32(z2));
            w8_st128(dst3 + off, Q6_Vsf_equals_Vqf32(z3));
        }
    } else {
        for (unsigned ct = ct0; ct < ct1; ++ct) {
            const unsigned pair = ct >> 1u;
            const unsigned side = ct & 1u;
            const HVX_Vector dw_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm + (size_t)ct * 32u), zero);
            const uint8_t *tp = ob + ((size_t)pair * 4u + side * 2u) * APX_W8A8_OUT_TILE_BYTES;
            const HVX_VectorPair vp16 = Q6_W_vshuff_VVR(
                Q6_V_vxor_VV(w8_ld128(tp), sign_80),
                w8_ld128(tp + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp16));
            const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp16));
            const unsigned off = ct * 32u;
            HVX_Vector z0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp01)), da0), dw_qf);
            if (add_inplace) z0 = Q6_Vqf32_vadd_Vqf32Vsf(z0, w8_ld128(dst0 + off));
            w8_st128(dst0 + off, Q6_Vsf_equals_Vqf32(z0));
            if (v1) {
                HVX_Vector z1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp01)), da1), dw_qf);
                if (add_inplace) z1 = Q6_Vqf32_vadd_Vqf32Vsf(z1, w8_ld128(dst1 + off));
                w8_st128(dst1 + off, Q6_Vsf_equals_Vqf32(z1));
            }
            if (v2) {
                HVX_Vector z2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp23)), da2), dw_qf);
                if (add_inplace) z2 = Q6_Vqf32_vadd_Vqf32Vsf(z2, w8_ld128(dst2 + off));
                w8_st128(dst2 + off, Q6_Vsf_equals_Vqf32(z2));
            }
        }
    }
}

static __attribute__((noinline)) void w8_out_ngm_unit(
    float *dst0, float *dst1, float *dst2, float *dst3, unsigned ct0, unsigned ct1,
    const uint8_t *ob_base, const float *da_base, unsigned da_g_stride,
    const float *dw_vtcm, unsigned ng, size_t out_g_stride,
    int full_quad, int v1, int v2, int add_inplace) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R((int)0x80);
    const HVX_Vector zero = Q6_V_vzero();
    for (unsigned ct = ct0; ct < ct1; ++ct) {
        const unsigned pair = ct >> 1u;
        const unsigned side = ct & 1u;
        const size_t pair_off = ((size_t)pair * 4u + side * 2u) * APX_W8A8_OUT_TILE_BYTES;
        const float *dw_ct = dw_vtcm + (size_t)ct * ng * 32u;
        HVX_Vector a0, a1, a2, a3;
        {
            const float *da = da_base;
            const HVX_Vector dw_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct), zero);
            const uint8_t *tp = ob_base + pair_off;
            const HVX_VectorPair vp16 = Q6_W_vshuff_VVR(
                Q6_V_vxor_VV(w8_ld128(tp), sign_80),
                w8_ld128(tp + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp16));
            const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp16));
            a0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp01)), w8_splatf(da[0])), dw_qf);
            a1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp01)), w8_splatf(da[1])), dw_qf);
            a2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp23)), w8_splatf(da[2])), dw_qf);
            a3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp23)), w8_splatf(da[3])), dw_qf);
        }
        if (ng == 3u) {
            const float *da1 = da_base + (size_t)da_g_stride;
            const HVX_Vector dw1 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 32u), zero);
            const uint8_t *tp1 = ob_base + out_g_stride + pair_off;
            const HVX_VectorPair p1_16 = Q6_W_vshuff_VVR(
                Q6_V_vxor_VV(w8_ld128(tp1), sign_80),
                w8_ld128(tp1 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p1_16));
            const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p1_16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), w8_splatf(da1[0])), dw1));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), w8_splatf(da1[1])), dw1));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), w8_splatf(da1[2])), dw1));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), w8_splatf(da1[3])), dw1));

            const float *da2 = da_base + (size_t)2u * da_g_stride;
            const HVX_Vector dw2 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 64u), zero);
            const uint8_t *tp2 = ob_base + (size_t)2u * out_g_stride + pair_off;
            const HVX_VectorPair p2_16 = Q6_W_vshuff_VVR(
                Q6_V_vxor_VV(w8_ld128(tp2), sign_80),
                w8_ld128(tp2 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p2_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p2_16));
            const HVX_VectorPair p2_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p2_16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_01)), w8_splatf(da2[0])), dw2));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_01)), w8_splatf(da2[1])), dw2));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_23)), w8_splatf(da2[2])), dw2));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_23)), w8_splatf(da2[3])), dw2));
        } else {
            for (unsigned g = 1u; g < ng; ++g) {
                const float *da = da_base + (size_t)g * da_g_stride;
                const HVX_Vector dw_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + (size_t)g * 32u), zero);
                const uint8_t *tp = ob_base + (size_t)g * out_g_stride + pair_off;
                const HVX_VectorPair vp16 = Q6_W_vshuff_VVR(
                    Q6_V_vxor_VV(w8_ld128(tp), sign_80),
                    w8_ld128(tp + APX_W8A8_OUT_TILE_BYTES), -1);
                const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp16));
                const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp16));
                const HVX_Vector t0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp01)), w8_splatf(da[0])), dw_qf);
                const HVX_Vector t1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp01)), w8_splatf(da[1])), dw_qf);
                const HVX_Vector t2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp23)), w8_splatf(da[2])), dw_qf);
                const HVX_Vector t3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp23)), w8_splatf(da[3])), dw_qf);
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, t0);
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, t1);
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, t2);
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, t3);
            }
        }
        const unsigned off = ct * 32u;
        if (add_inplace) a0 = Q6_Vqf32_vadd_Vqf32Vsf(a0, w8_ld128(dst0 + off));
        w8_st128(dst0 + off, Q6_Vsf_equals_Vqf32(a0));
        if (full_quad) {
            if (add_inplace) {
                a1 = Q6_Vqf32_vadd_Vqf32Vsf(a1, w8_ld128(dst1 + off));
                a2 = Q6_Vqf32_vadd_Vqf32Vsf(a2, w8_ld128(dst2 + off));
                a3 = Q6_Vqf32_vadd_Vqf32Vsf(a3, w8_ld128(dst3 + off));
            }
            w8_st128(dst1 + off, Q6_Vsf_equals_Vqf32(a1));
            w8_st128(dst2 + off, Q6_Vsf_equals_Vqf32(a2));
            w8_st128(dst3 + off, Q6_Vsf_equals_Vqf32(a3));
        } else {
            if (v1) {
                if (add_inplace) a1 = Q6_Vqf32_vadd_Vqf32Vsf(a1, w8_ld128(dst1 + off));
                w8_st128(dst1 + off, Q6_Vsf_equals_Vqf32(a1));
            }
            if (v2) {
                if (add_inplace) a2 = Q6_Vqf32_vadd_Vqf32Vsf(a2, w8_ld128(dst2 + off));
                w8_st128(dst2 + off, Q6_Vsf_equals_Vqf32(a2));
            }
        }
    }
}

void apx_hmx_w8a8_out_range(
    float *out, unsigned out_stride, const uint8_t *out_vtcm,
    const float *da_vtcm, const float *dw_vtcm,
    const struct apx_hmx_w8a8_plan *p, unsigned unit0, unsigned unit1,
    int add_inplace) {
    const unsigned ng = p->n_groups;
    const unsigned n_rt = p->n_row_tiles_64;
    const unsigned ncol = p->ncol;
    const unsigned npairs = p->npairs;
    const unsigned tokens = p->tokens;
    const unsigned c_blocks = (ncol >= 8u && (ncol & 3u) == 0u) ? 4u : 1u;
    const unsigned ct_step = (c_blocks == 4u) ? (ncol >> 2u) : ncol;
    const unsigned total = apx_hmx_w8a8_out_units(p);
    if (unit1 > total) unit1 = total;
    if (unit0 >= unit1) return;

    const size_t out_g_stride = (size_t)n_rt * npairs * (4u * APX_W8A8_OUT_TILE_BYTES);
    const unsigned da_g_stride = n_rt * 64u;

    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned q = (c_blocks == 4u) ? (u >> 2u) : u;
        const unsigned cb = (c_blocks == 4u) ? (u & 3u) : 0u;
        const unsigned i = q >> 4u;
        const unsigned rg = q & 15u;
        const unsigned r_base = q << 2u;
        const unsigned ct0 = cb * ct_step;
        const unsigned ct1 = ct0 + ct_step;
        const int full_quad = (r_base + 3u < tokens);
        const int v1 = (r_base + 1u < tokens);
        const int v2 = (r_base + 2u < tokens);

        float *dst0 = out + (size_t)r_base * out_stride;
        float *dst1 = dst0 + out_stride;
        float *dst2 = dst1 + out_stride;
        float *dst3 = dst2 + out_stride;
        if (add_inplace) {
            w8_l2fetch(dst0 + (size_t)ct0 * 32u, ct_step * 128u, out_stride * 4u,
                       full_quad ? 4u : (v2 ? 3u : (v1 ? 2u : 1u)));
        }
        const uint8_t *ob = out_vtcm + (size_t)i * npairs * (4u * APX_W8A8_OUT_TILE_BYTES) + rg * 128u;
        if (ng == 1u) {
            const float *da = da_vtcm + r_base;
            w8_out_ng1_unit(dst0, dst1, dst2, dst3, ct0, ct1, ob, dw_vtcm,
                            w8_splatf(da[0]), w8_splatf(da[1]),
                            w8_splatf(da[2]), w8_splatf(da[3]),
                            full_quad, v1, v2, add_inplace);
        } else {
            w8_out_ngm_unit(dst0, dst1, dst2, dst3, ct0, ct1, ob,
                            da_vtcm + r_base, da_g_stride, dw_vtcm, ng,
                            out_g_stride, full_quad, v1, v2, add_inplace);
        }
    }
}

/* ---- 4. HMX worker dispatch for one weight chunk ---- */
void apx_hmx_w8a8_run_chunk(
    const uint8_t *act_vtcm, const uint8_t *wbuf, const uint8_t *bias_vtcm,
    uint8_t *out_vtcm, const struct apx_hmx_w8a8_plan *p,
    unsigned pair0, unsigned npairs_chunk) {
    const unsigned ng = p->n_groups;
    const unsigned n_rt = p->n_row_tiles_64;
    const unsigned n_kt = p->n_k_tiles;
    const unsigned npairs = p->npairs;

    for (unsigned g = 0; g < ng; ++g) {
        for (unsigned lp = 0; lp < npairs_chunk; ++lp) {
            const unsigned gp = pair0 + lp;
            const uint8_t *wt_pair = wbuf + ((size_t)lp * n_kt + (size_t)g * 64u) * APX_W8A8_WT_PAIR_BYTES;
            const uint8_t *bias4 = bias_vtcm + ((size_t)gp * ng + g) * APX_W8A8_BIAS_PAIR_BYTES;
            apx_hmx_w8a8_load_bias4(bias4);
            for (unsigned i = 0; i < n_rt; ++i) {
                const uint8_t *act = act_vtcm + ((size_t)i * n_kt + (size_t)g * 64u) * APX_W8A8_ACT_TILE_BYTES;
                uint8_t *out4 = out_vtcm + (((size_t)g * n_rt + i) * npairs + gp) * (4u * APX_W8A8_OUT_TILE_BYTES);
                apx_hmx_w8a8_64x64_2k(act, wt_pair, out4);
            }
        }
    }
}

static __attribute__((noinline)) void w8_gu_pass1_half(
    const uint8_t *gb_base, const uint8_t *ub_base,
    const float *dw_gate, const float *dw_up, float da0_s, float da1_s,
    unsigned g_down, float *lt0, float *lt1, float *o0, float *o1,
    int write_fp32, int v0, int v1, int hi_half, float *amax0, float *amax1) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R((int)0x80);
    const HVX_Vector abs_mask = w8_splat(0x7fffffffu);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector da0 = w8_splatf(da0_s);
    const HVX_Vector da1 = w8_splatf(da1_s);
    const HVX_Vector neg80 = w8_splat(0xC2A00000u);
    const HVX_Vector pos80 = w8_splat(0x42A00000u);
    const HVX_Vector va = w8_splat(0x3fb8aa3bu);
    const HVX_Vector magic = w8_splat(0x4b400000u);
    const HVX_Vector ln2 = w8_splat(0x3f317218u);
    const HVX_Vector c4 = w8_splat(0x3d2aaaabu);
    const HVX_Vector c3 = w8_splat(0x3e2aaaabu);
    const HVX_Vector c2 = w8_splat(0x3f000000u);
    const HVX_Vector one = w8_splat(0x3f800000u);
    const HVX_Vector two_qf = Q6_Vqf32_vadd_VsfVsf(w8_splat(0x40000000u), zero);
    const HVX_Vector sbias = Q6_V_vsplat_R(127);
    const HVX_Vector rnd = w8_splat(0x7EF311C3u);
    HVX_Vector mx0 = zero, mx1 = zero;

#define W8_GU_HALF_BODY(DO_STORE_O, DO_V0, DO_V1) do { \
    const unsigned ct = g_down * 64u + kt; \
    const size_t p_off = ((size_t)(ct >> 1u) * 4u + (ct & 1u) * 2u) * APX_W8A8_OUT_TILE_BYTES; \
    const HVX_Vector dwg = w8_ld128(dw_gate + (size_t)ct * 32u); \
    const HVX_Vector dwu = w8_ld128(dw_up + (size_t)ct * 32u); \
    const HVX_VectorPair g16 = Q6_W_vshuff_VVR( \
        Q6_V_vxor_VV(w8_ld128(gb_base + p_off), sign_80), \
        w8_ld128(gb_base + p_off + APX_W8A8_OUT_TILE_BYTES), -1); \
    const HVX_VectorPair u16 = Q6_W_vshuff_VVR( \
        Q6_V_vxor_VV(w8_ld128(ub_base + p_off), sign_80), \
        w8_ld128(ub_base + p_off + APX_W8A8_OUT_TILE_BYTES), -1); \
    const HVX_VectorPair gp = Q6_Ww_vunpack_Vh(hi_half ? Q6_V_hi_W(g16) : Q6_V_lo_W(g16)); \
    const HVX_VectorPair up = Q6_Ww_vunpack_Vh(hi_half ? Q6_V_hi_W(u16) : Q6_V_lo_W(u16)); \
    const HVX_Vector g0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(gp)), da0), Q6_Vqf32_vadd_VsfVsf(dwg, zero)); \
    const HVX_Vector g1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(gp)), da1), Q6_Vqf32_vadd_VsfVsf(dwg, zero)); \
    const HVX_Vector u0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(up)), da0), Q6_Vqf32_vadd_VsfVsf(dwu, zero)); \
    const HVX_Vector u1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(up)), da1), Q6_Vqf32_vadd_VsfVsf(dwu, zero)); \
    const HVX_Vector gu0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(g0_qf, u0_qf); \
    const HVX_Vector gu1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(g1_qf, u1_qf); \
    const HVX_Vector x0 = Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vfneg_Vsf(Q6_Vsf_equals_Vqf32(g0_qf)), neg80), pos80); \
    const HVX_Vector x1 = Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vfneg_Vsf(Q6_Vsf_equals_Vqf32(g1_qf)), neg80), pos80); \
    const HVX_Vector z0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x0, va), magic)); \
    const HVX_Vector z1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x1, va), magic)); \
    const HVX_Vector nf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(z0, magic)); \
    const HVX_Vector nf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(z1, magic)); \
    const HVX_Vector r0_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(x0, zero), Q6_Vqf32_vmpy_VsfVsf(nf0, ln2))); \
    const HVX_Vector r1_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(x1, zero), Q6_Vqf32_vmpy_VsfVsf(nf1, ln2))); \
    const HVX_Vector r0 = Q6_Vqf32_vadd_VsfVsf(r0_sf, zero); \
    const HVX_Vector r1 = Q6_Vqf32_vadd_VsfVsf(r1_sf, zero); \
    HVX_Vector p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r0_sf, c4), c3); \
    HVX_Vector p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r1_sf, c4), c3); \
    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, r0), c2); \
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, r1), c2); \
    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, r0), one); \
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, r1), one); \
    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, r0), one); \
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, r1), one); \
    const HVX_Vector sb0 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(z0, sbias), 23); \
    const HVX_Vector sb1 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(z1, sbias), 23); \
    const HVX_Vector d0_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p0), sb0), one)); \
    const HVX_Vector d1_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p1), sb1), one)); \
    const HVX_Vector d0_qf = Q6_Vqf32_vadd_VsfVsf(d0_sf, zero); \
    const HVX_Vector d1_qf = Q6_Vqf32_vadd_VsfVsf(d1_sf, zero); \
    HVX_Vector rec0 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(rnd, d0_sf), zero); \
    HVX_Vector rec1 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(rnd, d1_sf), zero); \
    rec0 = Q6_Vqf32_vmpy_Vqf32Vqf32(rec0, Q6_Vqf32_vsub_Vqf32Vqf32(two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(d0_qf, rec0))); \
    rec1 = Q6_Vqf32_vmpy_Vqf32Vqf32(rec1, Q6_Vqf32_vsub_Vqf32Vqf32(two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(d1_qf, rec1))); \
    rec0 = Q6_Vqf32_vmpy_Vqf32Vqf32(rec0, Q6_Vqf32_vsub_Vqf32Vqf32(two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(d0_qf, rec0))); \
    rec1 = Q6_Vqf32_vmpy_Vqf32Vqf32(rec1, Q6_Vqf32_vsub_Vqf32Vqf32(two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(d1_qf, rec1))); \
    const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu0_qf, rec0)); \
    const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu1_qf, rec1)); \
    const unsigned loff = kt * 32u; \
    w8_st128(lt0 + loff, y0); \
    w8_st128(lt1 + loff, y1); \
    if (DO_V0) mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, Q6_V_vand_VV(y0, abs_mask)); \
    if (DO_V1) mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, Q6_V_vand_VV(y1, abs_mask)); \
    if (DO_STORE_O) { \
        const unsigned ooff = ct * 32u; \
        if (DO_V0) w8_st128(o0 + ooff, y0); \
        if (DO_V1) w8_st128(o1 + ooff, y1); \
    } \
} while (0)

    if (!write_fp32 && v0 && v1) {
#pragma clang loop unroll(disable)
        for (unsigned kt = 0; kt < 64u; ++kt) {
            W8_GU_HALF_BODY(0, 1, 1);
        }
    } else {
#pragma clang loop unroll(disable)
        for (unsigned kt = 0; kt < 64u; ++kt) {
            W8_GU_HALF_BODY(write_fp32, v0, v1);
        }
    }
#undef W8_GU_HALF_BODY
    *amax0 = v0 ? w8_hmax_sf(mx0) : 0.0f;
    *amax1 = v1 ? w8_hmax_sf(mx1) : 0.0f;
}

static __attribute__((noinline)) void w8_gu_pass1_unit(
    const uint8_t *gb_base, const uint8_t *ub_base,
    const float *dw_gate, const float *dw_up, const float *da_in,
    unsigned g_down, float *lt, float *out_fp32, unsigned out_stride,
    int write_fp32, int v1, int v2, int v3, float amax[4]) {
    w8_gu_pass1_half(gb_base, ub_base, dw_gate, dw_up, da_in[0], da_in[1],
                     g_down, lt + 0u * 2048u, lt + 1u * 2048u,
                     out_fp32, out_fp32 + out_stride, write_fp32, 1, v1, 0,
                     &amax[0], &amax[1]);
    if (v2) {
        w8_gu_pass1_half(gb_base, ub_base, dw_gate, dw_up, da_in[2], da_in[3],
                         g_down, lt + 2u * 2048u, lt + 3u * 2048u,
                         out_fp32 + 2u * out_stride, out_fp32 + 3u * out_stride,
                         write_fp32, 1, v3, 1, &amax[2], &amax[3]);
    } else {
        amax[2] = 0.0f;
        amax[3] = 0.0f;
    }
}

void apx_hmx_w8a8_gu_swiglu_pack_range(
    float *out_fp32, unsigned out_stride, int write_fp32, uint8_t *vtcm,
    const struct apx_hmx_w8a8_gu_plan *gu, unsigned lane,
    unsigned unit0, unsigned unit1) {
    const unsigned n_rt = gu->base.n_row_tiles_64;
    const unsigned tokens = gu->base.tokens;
    const unsigned npairs = gu->base.npairs;
    const unsigned total = n_rt * 3u * 16u;
    if (unit1 > total) unit1 = total;
    if (unit0 >= unit1) return;

    const uint8_t *gate_out = vtcm + gu->gate_out_off;
    const uint8_t *up_out = vtcm + gu->up_out_off;
    const float *dw_gate = (const float *)(vtcm + gu->dw_gate_off);
    const float *dw_up = (const float *)(vtcm + gu->dw_up_off);
    const float *da_in = (const float *)(vtcm + gu->da_in_off);
    uint8_t *act_down = vtcm + gu->act_down_off;
    float *da_down = (float *)(vtcm + gu->da_down_off);
    float *lt = (float *)(vtcm + gu->glu_tmp_off) + (size_t)lane * 4u * 2048u;
    const float inv127 = 1.0f / 127.0f;

    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned rg = u & 15u;
        const unsigned ig = u >> 4u;
        const unsigned g_down = ig % 3u;
        const unsigned i = ig / 3u;
        const unsigned r_base = i * 64u + rg * 4u;
        float *da_dst = da_down + (size_t)g_down * (n_rt * 64u) + r_base;
        uint8_t *tile_dst = act_down + ((size_t)i * 192u + (size_t)g_down * 64u) * APX_W8A8_ACT_TILE_BYTES + rg * 128u;

        if (r_base >= tokens) {
            const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            da_dst[0] = 0.0f; da_dst[1] = 0.0f; da_dst[2] = 0.0f; da_dst[3] = 0.0f;
            w8_pack_pass2(lt, 2048u, tile_dst, z, 0, 0, 0, 0);
            continue;
        }

        const int v1 = (r_base + 1u) < tokens;
        const int v2 = (r_base + 2u) < tokens;
        const int v3 = (r_base + 3u) < tokens;
        const size_t tile_row_off = (size_t)i * npairs * (4u * APX_W8A8_OUT_TILE_BYTES) + rg * 128u;
        float amax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        w8_gu_pass1_unit(gate_out + tile_row_off, up_out + tile_row_off,
                         dw_gate, dw_up, da_in + r_base, g_down, lt,
                         out_fp32 + (size_t)r_base * out_stride, out_stride,
                         write_fp32, v1, v2, v3, amax);
        da_dst[0] = amax[0] * inv127;
        da_dst[1] = amax[1] * inv127;
        da_dst[2] = amax[2] * inv127;
        da_dst[3] = amax[3] * inv127;
        w8_pack_pass2(lt, 2048u, tile_dst, amax, 1, v1, v2, v3);
    }
}

#endif
