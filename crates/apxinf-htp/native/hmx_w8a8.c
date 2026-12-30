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
    if (tokens < 2u || tokens > 512u) return -1;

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
    if (tokens > 256u && n_groups == 3u) {
        /* 8-pair (or 4/16-pair) grouped Down output for tokens > 256 (fits 512t in 8 MiB VTCM). */
        p->out_streamed = 1u;
        p->dw_off = off;
        p->dw_bytes = ncol * n_groups * 32u * (unsigned)sizeof(float);
        off = w8_align(off + p->dw_bytes, APX_W8A8_ALIGN);

        p->bias_off = off;
        p->bias_bytes = npairs * n_groups * APX_W8A8_BIAS_PAIR_BYTES;
        off = w8_align(off + p->bias_bytes, APX_W8A8_ALIGN);

        const unsigned sa_bytes = n_rt * 64u * (unsigned)sizeof(float);
        p->ssq_off = off;
        off = w8_align(off + sa_bytes, APX_W8A8_ALIGN);
        p->amax_off = off;
        off = w8_align(off + sa_bytes, 2048u);
        const unsigned wbase0 = off;
        const unsigned lt_hf_bytes = n_rt * 16u * 64u * 256u;

        if (vtcm_cap > 0xffffffffu) vtcm_cap = 0xffffffffu;
        if ((uint64_t)wbase0 >= (uint64_t)vtcm_cap) return -2;

        const uint64_t pair_O = (uint64_t)n_groups * n_rt * 4u * APX_W8A8_OUT_TILE_BYTES;
        const uint64_t pair_W = (uint64_t)n_k_tiles * APX_W8A8_WT_PAIR_BYTES;
        const uint64_t pair_C = (uint64_t)2u * tile_src_stride;
        unsigned og = 0u, chunk = 0u, use_hf = 0u, wbase = wbase0;
        const unsigned ch_try[2] = {2u, 1u};
        if ((uint64_t)wbase0 + lt_hf_bytes < (uint64_t)vtcm_cap) {
            const unsigned wb_hf = w8_align(wbase0 + lt_hf_bytes, 2048u);
            const unsigned og_hf[2] = {8u, 4u};
            for (unsigned oi = 0; oi < 2u && !og; ++oi) {
                const unsigned ogt = og_hf[oi];
                if (ogt > npairs) continue;
                for (unsigned ci = 0; ci < 2u; ++ci) {
                    const unsigned cht = ch_try[ci];
                    if (cht > ogt) continue;
                    const uint64_t need = (uint64_t)wb_hf + (uint64_t)ogt * pair_O +
                                          2u * (uint64_t)cht * (pair_W + pair_C);
                    if (need <= (uint64_t)vtcm_cap) {
                        og = ogt;
                        chunk = cht;
                        use_hf = 1u;
                        wbase = wb_hf;
                        break;
                    }
                }
            }
        }
        const unsigned og_try[3] = {16u, 8u, 4u};
        for (unsigned oi = 0; oi < 3u && !og; ++oi) {
            const unsigned ogt = og_try[oi];
            if (ogt > npairs) continue;
            if (ogt == 16u && n_rt > 6u) continue;
            for (unsigned ci = 0; ci < 2u; ++ci) {
                const unsigned cht = ch_try[ci];
                if (cht > ogt) continue;
                const uint64_t need = (uint64_t)wbase0 + (uint64_t)ogt * pair_O +
                                      2u * (uint64_t)cht * (pair_W + pair_C);
                if (need <= (uint64_t)vtcm_cap) {
                    og = ogt;
                    chunk = cht;
                    break;
                }
            }
        }
        if (!og || !chunk) return -3;
        p->lt_hf_off = use_hf ? wbase0 : 0u;
        const unsigned O = (unsigned)((uint64_t)og * pair_O);
        const unsigned W = (unsigned)((uint64_t)chunk * pair_W);
        const unsigned C = (unsigned)((uint64_t)chunk * pair_C);
        p->out_group_pairs = og;
        p->chunk_pairs = chunk;
        p->n_chunks = (npairs + chunk - 1u) / chunk;
        p->out_bytes = O;
        p->out_off = wbase;
        p->wbuf_off[0] = p->out_off + O;
        p->wbuf_off[1] = p->wbuf_off[0] + W;
        p->cbuf_off[0] = p->wbuf_off[1] + W;
        p->cbuf_off[1] = p->cbuf_off[0] + C;
        p->chunk_weight_stride = tile_src_stride;
        return 0;
    }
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
    if (n_groups == 1u && npairs == 32u && maxfit >= 9u) {
        chunk = 9u;
    } else if ((n_groups % 3u) != 0u && npairs > 4u && maxfit >= 3u && (chunk % 3u) != 0u) {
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
    if (!gu || tokens < 2u || tokens > 512u || !lanes || lanes > 6u) return -1;
    if (layout != 4u && layout != 5u) return -1;
    if (vtcm_cap > 0xffffffffu) vtcm_cap = 0xffffffffu;
    const unsigned cap = (unsigned)(vtcm_cap & ~(size_t)2047u);
    const unsigned n_kt = 64u, gb = APX_TILE_Q4_GROUP_BYTES;
    const unsigned tile_src_stride = (layout == 5u)
        ? (unsigned)apx_compact_tile_bytes(APX_Q4_K, 2048u)
        : n_kt * gb;
    const unsigned n_rt = (tokens + 63u) / 64u;
    if (tokens > 256u) {
        /* Chunk-streamed interleaved Gate+Up+SwiGLU for 257..512 tokens. */
        const unsigned ncol = 64u, npairs = 32u;
        memset(gu, 0, sizeof *gu);
        gu->lanes = lanes;
        gu->streamed_groups = 3u;
        gu->chunk_streamed = 1u;
        gu->act_down_off = 0u;
        gu->act_down_bytes = n_rt * 192u * APX_W8A8_ACT_TILE_BYTES;
        gu->da_down_off = gu->act_down_bytes;
        gu->da_down_bytes = 3u * n_rt * 64u * (unsigned)sizeof(float);
        gu->amax_off = w8_align(gu->da_down_off + gu->da_down_bytes, APX_W8A8_ALIGN);
        const unsigned amax_bytes = n_rt * 64u * (unsigned)sizeof(float);
        const unsigned tmp_off = w8_align(gu->amax_off + amax_bytes, APX_W8A8_ALIGN);
        const unsigned tmp_bytes = lanes * 32u * 256u;

        gu->act_in_bytes = n_rt * n_kt * APX_W8A8_ACT_TILE_BYTES;
        if ((uint64_t)tmp_off + gu->act_in_bytes >= (uint64_t)cap) return -2;
        gu->act_in_off = (cap - gu->act_in_bytes) & ~(unsigned)2047u;
        gu->da_in_bytes = w8_align(n_rt * 64u * (unsigned)sizeof(float), APX_W8A8_ALIGN);
        if (gu->act_in_off < gu->da_in_bytes) return -2;
        gu->da_in_off = (gu->act_in_off - gu->da_in_bytes) & ~(APX_W8A8_ALIGN - 1u);
        gu->dw_bytes = ncol * 32u * (unsigned)sizeof(float);
        if (gu->da_in_off < 2u * gu->dw_bytes) return -2;
        gu->dw_up_off = gu->da_in_off - gu->dw_bytes;
        gu->dw_gate_off = gu->dw_up_off - gu->dw_bytes;
        const unsigned bias_bytes = npairs * APX_W8A8_BIAS_PAIR_BYTES;
        if (gu->dw_gate_off < bias_bytes) return -2;
        const unsigned bias_off = (gu->dw_gate_off - bias_bytes) & ~(APX_W8A8_ALIGN - 1u);
        const unsigned wend = bias_off;

        const uint64_t pair_O = (uint64_t)n_rt * 4u * APX_W8A8_OUT_TILE_BYTES;
        const uint64_t pair_W = (uint64_t)n_kt * APX_W8A8_WT_PAIR_BYTES;
        const uint64_t pair_C = (uint64_t)2u * tile_src_stride;
        unsigned og = 0u, chunk = 0u, wbase = 0u;
        const unsigned ch_try[2] = {2u, 1u};

        /* Prefer half-streamed og=16 (1.00 MiB Half-0 + per-lane Half-1 scratch). */
        const unsigned hf0_off = w8_align(tmp_off + tmp_bytes, 2048u);
        const unsigned hf0_bytes = n_rt * 16u * 32u * 256u;
        const unsigned wb_h = w8_align(hf0_off + hf0_bytes, 2048u);
        if (wb_h < wend) {
            const uint64_t avail_h = (uint64_t)(wend - wb_h);
            for (unsigned ci = 0; ci < 2u; ++ci) {
                const unsigned cht = ch_try[ci];
                const uint64_t need = 2u * 16u * pair_O +
                                      2u * (uint64_t)cht * (pair_W + pair_C);
                if (need <= avail_h) {
                    og = 16u;
                    chunk = cht;
                    gu->chunk_streamed = 2u;
                    gu->glu_tmp_off = tmp_off;
                    gu->glu_tmp_bytes = tmp_bytes;
                    gu->glu_fp16_off = hf0_off;
                    wbase = wb_h;
                    break;
                }
            }
        }
        if (!og) {
            gu->glu_fp16_off = w8_align(gu->amax_off + amax_bytes, 2048u);
            const unsigned glu_fp16_bytes = n_rt * 16u * 64u * 256u;
            wbase = w8_align(gu->glu_fp16_off + glu_fp16_bytes, 2048u);
            if (wbase >= wend) return -3;
            const uint64_t avail = (uint64_t)(wend - wbase);
            const unsigned og_try[2] = {8u, 4u};
            for (unsigned oi = 0; oi < 2u && !og; ++oi) {
                const unsigned ogt = og_try[oi];
                for (unsigned ci = 0; ci < 2u; ++ci) {
                    const unsigned cht = ch_try[ci];
                    const uint64_t need = 2u * (uint64_t)ogt * pair_O +
                                          2u * (uint64_t)cht * (pair_W + pair_C);
                    if (need <= avail) {
                        og = ogt;
                        chunk = cht;
                        gu->chunk_streamed = 1u;
                        break;
                    }
                }
            }
        }
        if (!og || !chunk) return -5;
        const unsigned O = (unsigned)((uint64_t)og * pair_O);
        const unsigned W = (unsigned)((uint64_t)chunk * pair_W);
        const unsigned C = (unsigned)((uint64_t)chunk * pair_C);
        gu->gate_out_off = wbase;
        gu->up_out_off = wbase + O;
        gu->out_bytes = O;

        struct apx_hmx_w8a8_plan *p = &gu->base;
        p->cols = 2048u;
        p->rows = 2048u;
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
        p->out_bytes = O;
        p->out_streamed = 1u;
        p->out_group_pairs = og;
        p->dw_off = gu->dw_gate_off;
        p->dw_bytes = gu->dw_bytes;
        p->bias_off = bias_off;
        p->bias_bytes = bias_bytes;
        p->wbuf_off[0] = gu->up_out_off + O;
        p->wbuf_off[1] = p->wbuf_off[0] + W;
        p->cbuf_off[0] = p->wbuf_off[1] + W;
        p->cbuf_off[1] = p->cbuf_off[0] + C;
        p->chunk_pairs = chunk;
        p->n_chunks = (npairs + chunk - 1u) / chunk;
        p->chunk_weight_stride = tile_src_stride;
        return 0;
    }
    const unsigned streamed = (n_rt >= 3u) ? 3u : 1u;
    const unsigned ncol = (streamed == 3u) ? 64u : 192u;
    const unsigned npairs = ncol / 2u;

    memset(gu, 0, sizeof *gu);
    gu->lanes = lanes;
    gu->streamed_groups = streamed;
    gu->act_in_bytes = n_rt * n_kt * APX_W8A8_ACT_TILE_BYTES;
    gu->act_down_off = 0u;
    gu->act_down_bytes = n_rt * 192u * APX_W8A8_ACT_TILE_BYTES;
    gu->da_down_off = gu->act_down_bytes;
    gu->da_down_bytes = 3u * n_rt * 64u * (unsigned)sizeof(float);
    gu->glu_tmp_off = w8_align(gu->da_down_off + gu->da_down_bytes, APX_W8A8_ALIGN);
    gu->glu_tmp_bytes = lanes * 4u * 2048u * (unsigned)sizeof(float);

    gu->out_bytes = n_rt * npairs * 4u * APX_W8A8_OUT_TILE_BYTES;
    gu->dw_bytes = ncol * 32u * (unsigned)sizeof(float);
    gu->da_in_bytes = w8_align(n_rt * 64u * (unsigned)sizeof(float), APX_W8A8_ALIGN);
    const unsigned bias_bytes = npairs * APX_W8A8_BIAS_PAIR_BYTES;

    unsigned bias_off = 0u, wbase = 0u, wend = 0u;
    if (streamed == 3u) {
        if ((uint64_t)gu->act_in_bytes + 2u * gu->out_bytes >= (uint64_t)cap) return -2;
        gu->act_in_off = (cap - gu->act_in_bytes) & ~(unsigned)2047u;
        gu->up_out_off = gu->act_in_off - gu->out_bytes;
        gu->gate_out_off = gu->up_out_off - gu->out_bytes;
        if (gu->gate_out_off < 2u * gu->dw_bytes) return -2;
        gu->dw_up_off = gu->gate_out_off - gu->dw_bytes;
        gu->dw_gate_off = gu->dw_up_off - gu->dw_bytes;
        if (gu->dw_gate_off < gu->da_in_bytes) return -2;
        gu->da_in_off = (gu->dw_gate_off - gu->da_in_bytes) & ~(APX_W8A8_ALIGN - 1u);
        if (gu->da_in_off < bias_bytes) return -2;
        bias_off = (gu->da_in_off - bias_bytes) & ~(APX_W8A8_ALIGN - 1u);
        wbase = w8_align(gu->glu_tmp_off + gu->glu_tmp_bytes, 2048u);
        wend = bias_off;
        if (wbase >= wend) return -3;
    } else {
        gu->act_in_off = 0u;
        if ((uint64_t)2u * gu->out_bytes >= (uint64_t)cap) return -2;
        gu->up_out_off = cap - gu->out_bytes;
        gu->gate_out_off = gu->up_out_off - gu->out_bytes;
        if (gu->gate_out_off < 2u * gu->dw_bytes) return -2;
        gu->dw_up_off = gu->gate_out_off - gu->dw_bytes;
        gu->dw_gate_off = gu->dw_up_off - gu->dw_bytes;
        if (gu->dw_gate_off < gu->da_in_bytes) return -2;
        gu->da_in_off = (gu->dw_gate_off - gu->da_in_bytes) & ~(APX_W8A8_ALIGN - 1u);
        if ((uint64_t)gu->glu_tmp_off + gu->glu_tmp_bytes > gu->da_in_off) return -3;
        bias_off = w8_align(gu->act_in_bytes, APX_W8A8_ALIGN);
        wbase = w8_align(bias_off + bias_bytes, 2048u);
        wend = gu->da_in_off;
        if (wbase >= wend) return -4;
    }

    const uint64_t pair_W = (uint64_t)n_kt * APX_W8A8_WT_PAIR_BYTES;
    const uint64_t pair_C = (uint64_t)2u * tile_src_stride;
    const uint64_t avail = (uint64_t)(wend - wbase);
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
    p->rows = (streamed == 3u) ? 2048u : 6144u;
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
static inline float w8_rsqrt_f(float x) {
    if (!(x > 1e-30f)) return 0.0f;
    uint32_t bits;
    __builtin_memcpy(&bits, &x, 4);
    bits = 0x5f3759dfu - (bits >> 1u);
    float y;
    __builtin_memcpy(&y, &bits, 4);
    const float xh = 0.5f * x;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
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
    const HVX_Vector v_one_u8 = Q6_Vb_vsplat_R(1);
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
            HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
            HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y3, y2);
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES,
                     Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(vh23, vh01), v_one_u8));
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
            HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
            HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y3, y2);
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES,
                     Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(vh23, vh01), v_one_u8));
        }
    }
}

static __attribute__((noinline)) void w8_pack_pass1_interleaved(
    const float *lt, float amax[4]) {
    const HVX_Vector abs_mask = w8_splat(0x7fffffffu);
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector mx0 = zero, mx1 = zero, mx2 = zero, mx3 = zero;
    #pragma clang loop unroll(disable)
    for (unsigned kt = 0; kt < 64u; ++kt) {
        const float *p = lt + (size_t)kt * 128u;
        mx0 = Q6_Vsf_vfmax_VsfVsf(mx0, Q6_V_vand_VV(w8_ld128(p + 0u), abs_mask));
        mx1 = Q6_Vsf_vfmax_VsfVsf(mx1, Q6_V_vand_VV(w8_ld128(p + 32u), abs_mask));
        mx2 = Q6_Vsf_vfmax_VsfVsf(mx2, Q6_V_vand_VV(w8_ld128(p + 64u), abs_mask));
        mx3 = Q6_Vsf_vfmax_VsfVsf(mx3, Q6_V_vand_VV(w8_ld128(p + 96u), abs_mask));
    }
    amax[0] = w8_hmax_sf(mx0);
    amax[1] = w8_hmax_sf(mx1);
    amax[2] = w8_hmax_sf(mx2);
    amax[3] = w8_hmax_sf(mx3);
}

static __attribute__((noinline)) void w8_pack_pass2_interleaved(
    const float *lt, uint8_t *tile_dst, const float amax[4]) {
    const HVX_Vector v_128p5 = w8_splat(0x43008000u);
    const HVX_Vector v_one_u8 = Q6_Vb_vsplat_R(1);
    const HVX_Vector inv0 = w8_splatf(127.0f * w8_rcp_f(amax[0]));
    const HVX_Vector inv1 = w8_splatf(127.0f * w8_rcp_f(amax[1]));
    const HVX_Vector inv2 = w8_splatf(127.0f * w8_rcp_f(amax[2]));
    const HVX_Vector inv3 = w8_splatf(127.0f * w8_rcp_f(amax[3]));
    for (unsigned kt = 0; kt < 64u; kt += 2u) {
        const float *p0 = lt + (size_t)kt * 128u;
        const float *p1 = p0 + 128u;
        const HVX_Vector a0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p0 + 0u), inv0), v_128p5)));
        const HVX_Vector a1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p0 + 32u), inv1), v_128p5)));
        const HVX_Vector a2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p0 + 64u), inv2), v_128p5)));
        const HVX_Vector a3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p0 + 96u), inv3), v_128p5)));
        const HVX_Vector b0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p1 + 0u), inv0), v_128p5)));
        const HVX_Vector b1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p1 + 32u), inv1), v_128p5)));
        const HVX_Vector b2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p1 + 64u), inv2), v_128p5)));
        const HVX_Vector b3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w8_ld128(p1 + 96u), inv3), v_128p5)));
        const HVX_Vector ah01 = Q6_Vh_vpacke_VwVw(a1, a0);
        const HVX_Vector ah23 = Q6_Vh_vpacke_VwVw(a3, a2);
        const HVX_Vector bh01 = Q6_Vh_vpacke_VwVw(b1, b0);
        const HVX_Vector bh23 = Q6_Vh_vpacke_VwVw(b3, b2);
        w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES,
                 Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(ah23, ah01), v_one_u8));
        w8_st128(tile_dst + (size_t)(kt + 1u) * APX_W8A8_ACT_TILE_BYTES,
                 Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(bh23, bh01), v_one_u8));
    }
}

static __attribute__((noinline)) void w8_pack_pass2_hf(
    const uint8_t *lt_hf, uint8_t *tile_dst, const float amax[4]) {
    const HVX_Vector v_one_u8 = Q6_Vb_vsplat_R(1);
    const HVX_Vector inv0 = w8_splatf(127.0f * w8_rcp_f(amax[0]));
    const HVX_Vector inv1 = w8_splatf(127.0f * w8_rcp_f(amax[1]));
    const HVX_Vector inv2 = w8_splatf(127.0f * w8_rcp_f(amax[2]));
    const HVX_Vector inv3 = w8_splatf(127.0f * w8_rcp_f(amax[3]));
    if (amax[0] >= 0.01f && amax[1] >= 0.01f && amax[2] >= 0.01f && amax[3] >= 0.01f &&
        amax[0] <= 65000.0f && amax[1] <= 65000.0f && amax[2] <= 65000.0f && amax[3] <= 65000.0f) {
        const HVX_Vector zero = Q6_V_vzero();
        const HVX_Vector inv01_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vadd_VsfVsf(inv1, zero), Q6_Vqf32_vadd_VsfVsf(inv0, zero)));
        const HVX_Vector inv23_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vadd_VsfVsf(inv3, zero), Q6_Vqf32_vadd_VsfVsf(inv2, zero)));
        const HVX_Vector v_sign_hf = Q6_Vh_vsplat_R((int)0x8000);
        const HVX_Vector v_half_hf = Q6_Vh_vsplat_R(0x3800);
        const HVX_Vector v_128_h = Q6_Vh_vsplat_R(128);
        for (unsigned kt = 0; kt < 64u; kt += 2u) {
            const HVX_Vector x01_a = w8_ld128(lt_hf + (size_t)kt * 256u);
            const HVX_Vector x23_a = w8_ld128(lt_hf + (size_t)kt * 256u + 128u);
            const HVX_Vector x01_b = w8_ld128(lt_hf + (size_t)(kt + 1u) * 256u);
            const HVX_Vector x23_b = w8_ld128(lt_hf + (size_t)(kt + 1u) * 256u + 128u);
            const HVX_Vector b01_a = Q6_V_vor_VV(Q6_V_vand_VV(x01_a, v_sign_hf), v_half_hf);
            const HVX_Vector b23_a = Q6_V_vor_VV(Q6_V_vand_VV(x23_a, v_sign_hf), v_half_hf);
            const HVX_Vector b01_b = Q6_V_vor_VV(Q6_V_vand_VV(x01_b, v_sign_hf), v_half_hf);
            const HVX_Vector b23_b = Q6_V_vor_VV(Q6_V_vand_VV(x23_b, v_sign_hf), v_half_hf);
            const HVX_Vector p01_a = Q6_Vhf_equals_Vqf16(
                Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x01_a, inv01_hf), b01_a));
            const HVX_Vector p23_a = Q6_Vhf_equals_Vqf16(
                Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x23_a, inv23_hf), b23_a));
            const HVX_Vector p01_b = Q6_Vhf_equals_Vqf16(
                Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x01_b, inv01_hf), b01_b));
            const HVX_Vector p23_b = Q6_Vhf_equals_Vqf16(
                Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x23_b, inv23_hf), b23_b));
            const HVX_Vector h01_a = Q6_Vh_vadd_VhVh(Q6_Vh_vdeal_Vh(Q6_Vh_equals_Vhf(p01_a)), v_128_h);
            const HVX_Vector h23_a = Q6_Vh_vadd_VhVh(Q6_Vh_vdeal_Vh(Q6_Vh_equals_Vhf(p23_a)), v_128_h);
            const HVX_Vector h01_b = Q6_Vh_vadd_VhVh(Q6_Vh_vdeal_Vh(Q6_Vh_equals_Vhf(p01_b)), v_128_h);
            const HVX_Vector h23_b = Q6_Vh_vadd_VhVh(Q6_Vh_vdeal_Vh(Q6_Vh_equals_Vhf(p23_b)), v_128_h);
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES,
                     Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(h23_a, h01_a), v_one_u8));
            w8_st128(tile_dst + (size_t)(kt + 1u) * APX_W8A8_ACT_TILE_BYTES,
                     Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(h23_b, h01_b), v_one_u8));
        }
        return;
    }
    const HVX_Vector v_128p5 = w8_splat(0x43008000u);
    for (unsigned kt = 0; kt < 64u; ++kt) {
        const HVX_VectorPair s01 = Q6_Wsf_vcvt_Vhf(w8_ld128(lt_hf + (size_t)kt * 256u));
        const HVX_VectorPair s23 = Q6_Wsf_vcvt_Vhf(w8_ld128(lt_hf + (size_t)kt * 256u + 128u));
        const HVX_Vector y0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(s01), inv0), v_128p5)));
        const HVX_Vector y1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(s01), inv1), v_128p5)));
        const HVX_Vector y2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(s23), inv2), v_128p5)));
        const HVX_Vector y3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(s23), inv3), v_128p5)));
        const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
        const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y3, y2);
        w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES,
                 Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(vh23, vh01), v_one_u8));
    }
}

void apx_hmx_w8a8_pack_act_range(
    const float *x, unsigned cols, unsigned tokens, unsigned x_stride,
    uint8_t *act_vtcm, float *da_vtcm, unsigned n_row_tiles_64,
    unsigned lane, unsigned nlanes) {
    const unsigned n_groups = cols / 2048u;
    const unsigned n_k_tiles = cols / 32u;
    const unsigned total = n_row_tiles_64 * n_groups * 16u;
    if (!nlanes) return;

    const float inv127 = 1.0f / 127.0f;
    for (unsigned u = lane; u < total; u += nlanes) {
        const unsigned g = u % n_groups;
        const unsigned q = u / n_groups;
        const unsigned rg = q & 15u;
        const unsigned i = q >> 4u;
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
    const HVX_Vector v_one_u8 = Q6_Vb_vsplat_R(1);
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
            HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
            HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y3, y2);
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES,
                     Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(vh23, vh01), v_one_u8));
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
            HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
            HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y3, y2);
            w8_st128(tile_dst + (size_t)kt * APX_W8A8_ACT_TILE_BYTES,
                     Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(vh23, vh01), v_one_u8));
        }
    }
}

void apx_hmx_w8a8_rms_pack_range(
    const float *x, const float *w_rms, unsigned cols, float eps,
    unsigned tokens, unsigned x_stride, uint8_t *act_vtcm, float *da_vtcm,
    unsigned n_row_tiles_64, unsigned lane, unsigned nlanes) {
    (void)cols;
    const unsigned total = n_row_tiles_64 * 16u;
    if (!nlanes) return;

    const float inv_n = 1.0f / 2048.0f;
    const float inv127 = 1.0f / 127.0f;
    for (unsigned u = lane; u < total; u += nlanes) {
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
        da_dst[0] = v0 ? (amax[0] * w8_rsqrt_f(ssq[0] * inv_n + eps)) * inv127 : 0.0f;
        da_dst[1] = v1 ? (amax[1] * w8_rsqrt_f(ssq[1] * inv_n + eps)) * inv127 : 0.0f;
        da_dst[2] = v2 ? (amax[2] * w8_rsqrt_f(ssq[2] * inv_n + eps)) * inv127 : 0.0f;
        da_dst[3] = v3 ? (amax[3] * w8_rsqrt_f(ssq[3] * inv_n + eps)) * inv127 : 0.0f;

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

static inline void w8_rescale_q4_group_pipe(
    const uint8_t *gd, HVX_Vector *tile_dst, HVX_Vector alpha_h, HVX_Vector beta_h,
    HVX_Vector v_mask0f) {
    /* 2-deep SW-pipelined j=0..3: vzxt + vmpyiacc, bit-exact. */
    HVX_Vector vq0 = w8_ld128(gd + 0u * 128u);
    HVX_Vector vq1 = w8_ld128(gd + 1u * 128u);
    HVX_VectorPair qe0 = Q6_Wuh_vzxt_Vub(Q6_V_vand_VV(vq0, v_mask0f));
    HVX_VectorPair qo0 = Q6_Wuh_vzxt_Vub(Q6_Vub_vlsr_VubR(vq0, 4));
    HVX_VectorPair qe1 = Q6_Wuh_vzxt_Vub(Q6_V_vand_VV(vq1, v_mask0f));
    HVX_VectorPair qo1 = Q6_Wuh_vzxt_Vub(Q6_Vub_vlsr_VubR(vq1, 4));
    HVX_Vector p02 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(qe0), alpha_h);
    HVX_Vector p13 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(qo0), alpha_h);
    HVX_Vector p46 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(qe0), alpha_h);
    HVX_Vector p57 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(qo0), alpha_h);
    HVX_Vector vq2 = w8_ld128(gd + 2u * 128u);
    tile_dst[0] = Q6_Vb_vasr_VhVhR_rnd_sat(p13, p02, 6);
    tile_dst[1] = Q6_Vb_vasr_VhVhR_rnd_sat(p57, p46, 6);

    p02 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(qe1), alpha_h);
    p13 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(qo1), alpha_h);
    p46 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(qe1), alpha_h);
    p57 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(qo1), alpha_h);
    HVX_VectorPair qe2 = Q6_Wuh_vzxt_Vub(Q6_V_vand_VV(vq2, v_mask0f));
    HVX_VectorPair qo2 = Q6_Wuh_vzxt_Vub(Q6_Vub_vlsr_VubR(vq2, 4));
    HVX_Vector vq3 = w8_ld128(gd + 3u * 128u);
    tile_dst[2] = Q6_Vb_vasr_VhVhR_rnd_sat(p13, p02, 6);
    tile_dst[3] = Q6_Vb_vasr_VhVhR_rnd_sat(p57, p46, 6);

    p02 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(qe2), alpha_h);
    p13 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(qo2), alpha_h);
    p46 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(qe2), alpha_h);
    p57 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(qo2), alpha_h);
    HVX_VectorPair qe3 = Q6_Wuh_vzxt_Vub(Q6_V_vand_VV(vq3, v_mask0f));
    HVX_VectorPair qo3 = Q6_Wuh_vzxt_Vub(Q6_Vub_vlsr_VubR(vq3, 4));
    tile_dst[4] = Q6_Vb_vasr_VhVhR_rnd_sat(p13, p02, 6);
    tile_dst[5] = Q6_Vb_vasr_VhVhR_rnd_sat(p57, p46, 6);

    p02 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(qe3), alpha_h);
    p13 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(qo3), alpha_h);
    p46 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(qe3), alpha_h);
    p57 = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(qo3), alpha_h);
    tile_dst[6] = Q6_Vb_vasr_VhVhR_rnd_sat(p13, p02, 6);
    tile_dst[7] = Q6_Vb_vasr_VhVhR_rnd_sat(p57, p46, 6);
}

static __attribute__((noinline)) void w8_rescale_q4_layout5_sb(
    const uint8_t *src_g, uint8_t *dst_wt, HVX_Vector v_sc,
    unsigned b0, unsigned b1) {
    const HVX_Vector v_mask0f = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector m0f = w8_splat(0x0f0f0f0fu);
    const HVX_Vector m3f = w8_splat(0x3f3f3f3fu);
    const HVX_Vector m30 = w8_splat(0x30303030u);
    const HVX_Vector mff = w8_splat(0x000000ffu);
    const HVX_Vector sign_bit = w8_splat(0x80000000u);

#pragma clang loop unroll(disable)
    for (unsigned b = b0; b < b1; ++b) {
        const uint8_t *sb = src_g + (size_t)b * APX_COMPACT_Q4_SB_BYTES;
        const HVX_VectorPair dp = Q6_Wsf_vcvt_Vhf(w8_ld128(sb));
        const HVX_Vector d_sc = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dp), v_sc);
        const HVX_Vector neg_m_sc = Q6_Vsf_vmpy_VsfVsf(Q6_V_vxor_VV(Q6_V_hi_W(dp), sign_bit), v_sc);
        const HVX_Vector raw_s = w8_ld128(sb + 128u);
        const HVX_Vector raw_m = w8_ld128(sb + 256u);
        {
            const HVX_Vector s03 = Q6_V_vand_VV(raw_s, m3f);
            const HVX_Vector m03 = Q6_V_vand_VV(raw_m, m3f);
#pragma clang loop unroll(disable)
            for (unsigned gb = 0; gb < 4u; ++gb) {
                const HVX_Vector sv = w8_l5_u8_byte(s03, gb, mff);
                const HVX_Vector nv = w8_l5_u8_byte(m03, gb, mff);
                const HVX_Vector a_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(d_sc, Q6_Vsf_equals_Vw(sv)));
                const HVX_Vector b_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(neg_m_sc, Q6_Vsf_equals_Vw(nv)));
                const HVX_Vector alpha_h = Q6_Vh_vshuffe_VhVh(a_i32, a_i32);
                const HVX_Vector beta_h = Q6_Vh_vshuffe_VhVh(b_i32, b_i32);
                const uint8_t *gd = sb + 512u + (size_t)gb * 512u;
                HVX_Vector *tile_dst = (HVX_Vector *)(dst_wt + (size_t)(b * 8u + gb) * APX_W8A8_WT_PAIR_BYTES);
                w8_rescale_q4_group_pipe(gd, tile_dst, alpha_h, beta_h, v_mask0f);
            }
        }
        {
            const HVX_Vector h2 = w8_ld128(sb + 384u);
            const HVX_Vector s47 = Q6_V_vor_VV(Q6_V_vand_VV(h2, m0f),
                                               Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(raw_s, 2), m30));
            const HVX_Vector m47 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(h2, 4), m0f),
                                               Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(raw_m, 2), m30));
#pragma clang loop unroll(disable)
            for (unsigned gb = 0; gb < 4u; ++gb) {
                const HVX_Vector sv = w8_l5_u8_byte(s47, gb, mff);
                const HVX_Vector nv = w8_l5_u8_byte(m47, gb, mff);
                const HVX_Vector a_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(d_sc, Q6_Vsf_equals_Vw(sv)));
                const HVX_Vector b_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(neg_m_sc, Q6_Vsf_equals_Vw(nv)));
                const HVX_Vector alpha_h = Q6_Vh_vshuffe_VhVh(a_i32, a_i32);
                const HVX_Vector beta_h = Q6_Vh_vshuffe_VhVh(b_i32, b_i32);
                const uint8_t *gd = sb + 512u + (size_t)(gb + 4u) * 512u;
                HVX_Vector *tile_dst = (HVX_Vector *)(dst_wt + (size_t)(b * 8u + gb + 4u) * APX_W8A8_WT_PAIR_BYTES);
                w8_rescale_q4_group_pipe(gd, tile_dst, alpha_h, beta_h, v_mask0f);
            }
        }
    }
}

static __attribute__((noinline)) void w8_rescale_q6_sb_l5(
    const uint8_t *sd, uint8_t *dst_sb, HVX_Vector dsc) {
    const HVX_Vector v_32_b = Q6_Vb_vsplat_R(32);
    const HVX_Vector m0f = w8_splat(0x0f0f0f0fu);
    const HVX_Vector m30 = w8_splat(0x30303030u);
    #pragma clang loop unroll(disable)
    for (unsigned gb = 0; gb < 8u; ++gb) {
        const HVX_Vector scw = w8_ld128(sd + (size_t)(gb >> 1) * 128u);
        const unsigned bi = (gb & 1u) * 2u;
        HVX_Vector *tile_dst = (HVX_Vector *)(dst_sb + (size_t)gb * APX_W8A8_WT_PAIR_BYTES);
        for (unsigned h = 0; h < 2u; ++h) {
            const HVX_Vector m_i32 = w8_qf_to_i32_rnd(Q6_Vqf32_vmpy_VsfVsf(
                dsc, Q6_Vsf_equals_Vw(w8_l5_i8_byte(scw, bi + h))));
            const HVX_Vector m_h = Q6_Vh_vshuffe_VhVh(m_i32, m_i32);
            const uint8_t *base = sd + 512u + (size_t)(2u * gb + h) * 384u;
            const HVX_Vector hv = w8_ld128(base + 256u); /* pre-transposed */
            const HVX_Vector lw0 = w8_ld128(base);
            const HVX_Vector lw1 = w8_ld128(base + 128u);
            const HVX_Vector he0 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(hv, 4), m30);
            const HVX_Vector ho0 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(hv, 2), m30);
            const HVX_Vector he1 = Q6_V_vand_VV(hv, m30);
            const HVX_Vector ho1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hv, 2), m30);
            const HVX_VectorPair qe0 = Q6_Wh_vsxt_Vb(Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(lw0, m0f), he0), v_32_b));
            const HVX_VectorPair qo0 = Q6_Wh_vsxt_Vb(Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(lw0, 4), ho0), v_32_b));
            const HVX_VectorPair qe1 = Q6_Wh_vsxt_Vb(Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(lw1, m0f), he1), v_32_b));
            const HVX_VectorPair qo1 = Q6_Wh_vsxt_Vb(Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(lw1, 4), ho1), v_32_b));
            const unsigned j0 = 2u * h;
            tile_dst[2u * j0 + 0u] = Q6_Vb_vround_VhVh_sat(
                Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(qo0), m_h), Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(qe0), m_h));
            tile_dst[2u * j0 + 1u] = Q6_Vb_vround_VhVh_sat(
                Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(qo0), m_h), Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(qe0), m_h));
            tile_dst[2u * j0 + 2u] = Q6_Vb_vround_VhVh_sat(
                Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(qo1), m_h), Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(qe1), m_h));
            tile_dst[2u * j0 + 3u] = Q6_Vb_vround_VhVh_sat(
                Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(qo1), m_h), Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(qe1), m_h));
        }
    }
}

static __attribute__((noinline)) void w8_rescale_q6_layout5(
    const uint8_t *src_g, uint8_t *dst_wt, HVX_Vector v_sc) {
    for (unsigned pr = 0; pr < 4u; ++pr) {
        const uint8_t *pd = src_g + (size_t)pr * APX_COMPACT_Q6_PAIR_BYTES;
        const HVX_VectorPair dp = Q6_Wsf_vcvt_Vhf(w8_ld128(pd));
        const HVX_Vector dsc0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dp), v_sc);
        const HVX_Vector dsc1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dp), v_sc);
        w8_rescale_q6_sb_l5(pd + 128u, dst_wt + (size_t)(pr * 16u) * APX_W8A8_WT_PAIR_BYTES, dsc0);
        w8_rescale_q6_sb_l5(pd + 128u + APX_COMPACT_Q6_SB_BYTES,
                            dst_wt + (size_t)(pr * 16u + 8u) * APX_W8A8_WT_PAIR_BYTES, dsc1);
    }
}

/* Sub-superblock Q4_K layout5 rescale for small tails (e.g. K/V where rtot=4 < 6 lanes).
 * Each unit u is (g_unit << 3) | sb, sb in [0, 8). Only sb == 0 writes dw/bias metadata. */
void apx_hmx_w8a8_rescale_q4_sb_range(
    const uint8_t *src_cbuf, uint8_t *dst_wbuf, float *dw_vtcm, uint8_t *bias_vtcm,
    const uint8_t *w8_meta, const struct apx_hmx_w8a8_plan *p, unsigned pair0,
    unsigned npairs_chunk, unsigned sb0, unsigned sb1) {
    const unsigned n_groups = p->n_groups;
    const unsigned n_kt = p->n_k_tiles;
    const unsigned total = (2u * npairs_chunk) * n_groups * 8u;
    if (sb1 > total) sb1 = total;
    if (sb0 >= sb1) return;
    const size_t tile_stride = p->chunk_weight_stride;
    const size_t g_src_bytes = 8u * APX_COMPACT_Q4_SB_BYTES;
    unsigned s = sb0;
    while (s < sb1) {
        const unsigned u = s >> 3u;
        const unsigned b0 = s & 7u;
        const unsigned rem = 8u - b0;
        const unsigned b1 = b0 + ((sb1 - s < rem) ? (sb1 - s) : rem);
        unsigned ct_local, g;
        if (n_groups == 1u) {
            ct_local = u;
            g = 0u;
        } else if (n_groups == 3u) {
            ct_local = (unsigned)(((uint64_t)u * 0xaaaaaaabu) >> 33u);
            g = u - ct_local * 3u;
        } else {
            ct_local = u / n_groups;
            g = u - ct_local * n_groups;
        }
        const unsigned ct_global = pair0 * 2u + ct_local;
        const unsigned lp = ct_local >> 1u;
        const unsigned side = ct_local & 1u;
        const unsigned gp = ct_global >> 1u;
        const uint8_t *src_g = src_cbuf + (size_t)ct_local * tile_stride + (size_t)g * g_src_bytes;
        uint8_t *dst_wt = dst_wbuf + ((size_t)lp * n_kt + (size_t)g * 64u) * APX_W8A8_WT_PAIR_BYTES +
                          side * APX_W8A8_WT_TILE_BYTES;
        const uint8_t *mp = w8_meta + ((size_t)gp * n_groups + g) * APX_W8A8_META_PAIR_BYTES;
        const HVX_Vector v_sc = w8_ld128(mp + (size_t)side * 128u);
        if (b0 == 0u) {
            w8_st128(dw_vtcm + ((size_t)ct_global * n_groups + g) * 32u,
                     w8_ld128(mp + 256u + (size_t)side * 128u));
            uint8_t *bias_base = bias_vtcm + ((size_t)gp * n_groups + g) * APX_W8A8_BIAS_PAIR_BYTES +
                                 side * (2u * APX_W8A8_BIAS_BANK_BYTES);
            const uint8_t *bsrc = mp + 512u + (size_t)side * 512u;
            w8_st128(bias_base + 0u, w8_ld128(bsrc + 0u));
            w8_st128(bias_base + 128u, w8_ld128(bsrc + 128u));
            w8_st128(bias_base + 256u, w8_ld128(bsrc + 256u));
            w8_st128(bias_base + 384u, w8_ld128(bsrc + 384u));
        }
        w8_rescale_q4_layout5_sb(src_g, dst_wt, v_sc, b0, b1);
        s += (b1 - b0);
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

    unsigned ct_local, g;
    if (n_groups == 1u) {
        ct_local = unit0;
        g = 0u;
    } else if (n_groups == 3u) {
        ct_local = (unsigned)(((uint64_t)unit0 * 0xaaaaaaabu) >> 33u);
        g = unit0 - ct_local * 3u;
    } else {
        ct_local = unit0 / n_groups;
        g = unit0 - ct_local * n_groups;
    }

    if (p->layout == 5u) {
        const size_t tile_stride = p->chunk_weight_stride;
        const size_t g_src_bytes = (p->type == APX_Q6_K)
            ? (4u * APX_COMPACT_Q6_PAIR_BYTES)
            : (8u * APX_COMPACT_Q4_SB_BYTES);
        for (unsigned u = unit0; u < unit1; ++u) {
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
                w8_rescale_q4_layout5_sb(src_g, dst_wt, v_sc, 0u, 8u);
            else
                w8_rescale_q6_layout5(src_g, dst_wt, v_sc);
            if (++g == n_groups) { g = 0u; ++ct_local; }
        }
        return;
    }

    for (unsigned u = unit0; u < unit1; ++u) {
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
        if (++g == n_groups) { g = 0u; ++ct_local; }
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
            const HVX_Vector dw_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm + (size_t)ct * 32u), zero);
            const uint8_t *tp = ob + (size_t)ct * (2u * APX_W8A8_OUT_TILE_BYTES);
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
            const HVX_Vector dw_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm + (size_t)ct * 32u), zero);
            const uint8_t *tp = ob + (size_t)ct * (2u * APX_W8A8_OUT_TILE_BYTES);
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
    if (ng == 3u && full_quad && add_inplace) {
        const float *da0p = da_base;
        const float *da1p = da_base + (size_t)da_g_stride;
        const float *da2p = da_base + (size_t)2u * da_g_stride;
        const HVX_Vector d00 = w8_splatf(da0p[0]), d01 = w8_splatf(da0p[1]), d02 = w8_splatf(da0p[2]), d03 = w8_splatf(da0p[3]);
        const HVX_Vector d10 = w8_splatf(da1p[0]), d11 = w8_splatf(da1p[1]), d12 = w8_splatf(da1p[2]), d13 = w8_splatf(da1p[3]);
        const HVX_Vector d20 = w8_splatf(da2p[0]), d21 = w8_splatf(da2p[1]), d22 = w8_splatf(da2p[2]), d23 = w8_splatf(da2p[3]);
        for (unsigned ct = ct0; ct < ct1; ++ct) {
            const unsigned pair = ct >> 1u;
            const unsigned side = ct & 1u;
            const size_t pair_off = ((size_t)pair * 4u + side * 2u) * APX_W8A8_OUT_TILE_BYTES;
            const float *dw_ct = dw_vtcm + (size_t)ct * 3u * 32u;
            const HVX_Vector dw0 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 0u), zero);
            const HVX_Vector dw1 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 32u), zero);
            const HVX_Vector dw2 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 64u), zero);
            const uint8_t *tp0 = ob_base + pair_off;
            const uint8_t *tp1 = tp0 + out_g_stride;
            const uint8_t *tp2 = tp1 + out_g_stride;
            const HVX_VectorPair p0_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp0), sign_80), w8_ld128(tp0 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p0_16));
            const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p0_16));
            HVX_Vector a0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), d00), dw0);
            HVX_Vector a1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), d01), dw0);
            HVX_Vector a2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), d02), dw0);
            HVX_Vector a3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), d03), dw0);
            const HVX_VectorPair p1_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp1), sign_80), w8_ld128(tp1 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p1_16));
            const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p1_16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), d10), dw1));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), d11), dw1));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), d12), dw1));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), d13), dw1));
            const HVX_VectorPair p2_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp2), sign_80), w8_ld128(tp2 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p2_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p2_16));
            const HVX_VectorPair p2_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p2_16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_01)), d20), dw2));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_01)), d21), dw2));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_23)), d22), dw2));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_23)), d23), dw2));
            const unsigned off = ct * 32u;
            a0 = Q6_Vqf32_vadd_Vqf32Vsf(a0, w8_ld128(dst0 + off));
            a1 = Q6_Vqf32_vadd_Vqf32Vsf(a1, w8_ld128(dst1 + off));
            a2 = Q6_Vqf32_vadd_Vqf32Vsf(a2, w8_ld128(dst2 + off));
            a3 = Q6_Vqf32_vadd_Vqf32Vsf(a3, w8_ld128(dst3 + off));
            w8_st128(dst0 + off, Q6_Vsf_equals_Vqf32(a0));
            w8_st128(dst1 + off, Q6_Vsf_equals_Vqf32(a1));
            w8_st128(dst2 + off, Q6_Vsf_equals_Vqf32(a2));
            w8_st128(dst3 + off, Q6_Vsf_equals_Vqf32(a3));
        }
        return;
    }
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
            if (u + 1u < unit1) {
                const unsigned nq = (c_blocks == 4u) ? ((u + 1u) >> 2u) : (u + 1u);
                const unsigned ncb = (c_blocks == 4u) ? ((u + 1u) & 3u) : 0u;
                const unsigned nr = nq << 2u;
                const unsigned nct0 = ncb * ct_step;
                const unsigned nh = (nr + 3u < tokens) ? 4u : ((nr + 2u < tokens) ? 3u : ((nr + 1u < tokens) ? 2u : 1u));
                w8_l2fetch(out + (size_t)nr * out_stride + (size_t)nct0 * 32u,
                           ct_step * 128u, out_stride * 4u, nh);
            }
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

static inline void w8_deint_pair(HVX_Vector a, HVX_Vector b,
                                 HVX_Vector *e, HVX_Vector *o) {
    const HVX_VectorPair pr = Q6_W_vdeal_VVR(b, a, -4);
    *e = Q6_V_lo_W(pr);
    *o = Q6_V_hi_W(pr);
}
static inline void w8_reint_pair(HVX_Vector e, HVX_Vector o,
                                 HVX_Vector *a, HVX_Vector *b) {
    const HVX_VectorPair pr = Q6_W_vshuff_VVR(o, e, -4);
    *a = Q6_V_lo_W(pr);
    *b = Q6_V_hi_W(pr);
}
static inline void w8_rope_rot(HVX_Vector e, HVX_Vector o,
                               HVX_Vector cv, HVX_Vector sv,
                               HVX_Vector *ne, HVX_Vector *no) {
    *ne = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(e, cv), Q6_Vqf32_vmpy_VsfVsf(o, sv)));
    *no = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(e, sv), Q6_Vqf32_vmpy_VsfVsf(o, cv)));
}
static inline void w8_dec_ct_sf(const uint8_t *ob, const float *dw_vtcm,
                                unsigned ct, HVX_Vector da0, HVX_Vector da1,
                                HVX_Vector da2, HVX_Vector da3,
                                HVX_Vector sign_80, HVX_Vector zero,
                                HVX_Vector *f0, HVX_Vector *f1,
                                HVX_Vector *f2, HVX_Vector *f3) {
    const HVX_Vector dw_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm + (size_t)ct * 32u), zero);
    const uint8_t *tp = ob + (size_t)ct * (2u * APX_W8A8_OUT_TILE_BYTES);
    const HVX_VectorPair vp16 = Q6_W_vshuff_VVR(
        Q6_V_vxor_VV(w8_ld128(tp), sign_80),
        w8_ld128(tp + APX_W8A8_OUT_TILE_BYTES), -1);
    const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp16));
    const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp16));
    *f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp01)), da0), dw_qf));
    *f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp01)), da1), dw_qf));
    *f2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp23)), da2), dw_qf));
    *f3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp23)), da3), dw_qf));
}

static __attribute__((noinline)) void w8_out_qkv_unit(
    float *out, unsigned out_stride, unsigned r_base,
    unsigned ct0, unsigned ct1, const uint8_t *ob, const float *dw_vtcm,
    HVX_Vector da0, HVX_Vector da1, HVX_Vector da2, HVX_Vector da3,
    unsigned tokens, int full_quad, int v1, int v2,
    const struct apx_hmx_w8a8_qkv_epi *epi) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R((int)0x80);
    const HVX_Vector zero = Q6_V_vzero();
    const int mode = epi->mode;
    if (mode == APX_W8_EPI_Q_ROPE_TILE || mode == APX_W8_EPI_Q_ROPE_TILE_DDR) {
        const unsigned nh = (tokens + 31u) >> 5u;
        const unsigned half = r_base >> 5u;
        if (half >= nh) return;
        const unsigned pp0 = (r_base & 31u) >> 1u;
        uint8_t *q_base;
        unsigned nh_s, half_s;
        if (mode == APX_W8_EPI_Q_ROPE_TILE_DDR && epi->kv_dst) {
            if (half < 8u) {
                q_base = (uint8_t *)epi->kv_dst;
                nh_s = 8u;
                half_s = half;
            } else {
                q_base = (uint8_t *)out;
                nh_s = nh - 8u;
                half_s = half - 8u;
            }
        } else {
            q_base = (uint8_t *)out;
            nh_s = nh;
            half_s = half;
        }
        if (r_base >= tokens) {
            for (unsigned ct = ct0; ct < ct1; ct += 2u) {
                const unsigned h = ct >> 2u;
                const unsigned chunk = (ct >> 1u) & 1u;
                const unsigned kh = h >> 3u;
                const unsigned g = h & 7u;
                uint8_t *qd = q_base + (size_t)((kh * nh_s + half_s) * 8u + g) * 8192u;
                const size_t kt0_off = (size_t)(chunk * 2u) * 2048u;
                const size_t kt1_off = kt0_off + 2048u;
                w8_st128(qd + kt0_off + (size_t)pp0 * 128u, zero);
                w8_st128(qd + kt1_off + (size_t)pp0 * 128u, zero);
                w8_st128(qd + kt0_off + (size_t)(pp0 + 1u) * 128u, zero);
                w8_st128(qd + kt1_off + (size_t)(pp0 + 1u) * 128u, zero);
            }
            return;
        }
        const HVX_Vector sl2e = w8_splatf(0.127517993f);
        const HVX_Vector qda0 = Q6_Vsf_vmpy_VsfVsf(da0, sl2e);
        const HVX_Vector qda1 = Q6_Vsf_vmpy_VsfVsf(da1, sl2e);
        const HVX_Vector qda2 = Q6_Vsf_vmpy_VsfVsf(da2, sl2e);
        const HVX_Vector qda3 = Q6_Vsf_vmpy_VsfVsf(da3, sl2e);
        for (unsigned ct = ct0; ct < ct1; ct += 2u) {
            HVX_Vector a0, a1, a2, a3, b0, b1, b2, b3;
            w8_dec_ct_sf(ob, dw_vtcm, ct, qda0, qda1, qda2, qda3, sign_80, zero, &a0, &a1, &a2, &a3);
            w8_dec_ct_sf(ob, dw_vtcm, ct + 1u, qda0, qda1, qda2, qda3, sign_80, zero, &b0, &b1, &b2, &b3);
            const unsigned h = ct >> 2u;
            const unsigned chunk = (ct >> 1u) & 1u;
            const unsigned kh = h >> 3u;
            const unsigned g = h & 7u;
            const size_t cs_base = (size_t)r_base * 64u + (size_t)chunk * 32u;
            uint8_t *qd = q_base + (size_t)((kh * nh_s + half_s) * 8u + g) * 8192u;
            const size_t kt0_off = (size_t)(chunk * 2u) * 2048u;
            const size_t kt1_off = kt0_off + 2048u;

            HVX_Vector e0, o0, ne0, no0, r00, r10;
            w8_deint_pair(a0, b0, &e0, &o0);
            w8_rope_rot(e0, o0, w8_ld128(epi->cs + cs_base), w8_ld128(epi->sn + cs_base), &ne0, &no0);
            w8_reint_pair(ne0, no0, &r00, &r10);
            HVX_Vector r01 = zero, r11 = zero;
            if (v1) {
                HVX_Vector e1, o1, ne1, no1;
                w8_deint_pair(a1, b1, &e1, &o1);
                w8_rope_rot(e1, o1, w8_ld128(epi->cs + cs_base + 64u), w8_ld128(epi->sn + cs_base + 64u), &ne1, &no1);
                w8_reint_pair(ne1, no1, &r01, &r11);
            }
            w8_st128(qd + kt0_off + (size_t)pp0 * 128u, Q6_Vhf_vcvt_VsfVsf(r00, r01));
            w8_st128(qd + kt1_off + (size_t)pp0 * 128u, Q6_Vhf_vcvt_VsfVsf(r10, r11));

            HVX_Vector r02 = zero, r12 = zero, r03 = zero, r13 = zero;
            if (v2) {
                HVX_Vector e2, o2, ne2, no2;
                w8_deint_pair(a2, b2, &e2, &o2);
                w8_rope_rot(e2, o2, w8_ld128(epi->cs + cs_base + 128u), w8_ld128(epi->sn + cs_base + 128u), &ne2, &no2);
                w8_reint_pair(ne2, no2, &r02, &r12);
                if (full_quad) {
                    HVX_Vector e3, o3, ne3, no3;
                    w8_deint_pair(a3, b3, &e3, &o3);
                    w8_rope_rot(e3, o3, w8_ld128(epi->cs + cs_base + 192u), w8_ld128(epi->sn + cs_base + 192u), &ne3, &no3);
                    w8_reint_pair(ne3, no3, &r03, &r13);
                }
            }
            w8_st128(qd + kt0_off + (size_t)(pp0 + 1u) * 128u, Q6_Vhf_vcvt_VsfVsf(r02, r03));
            w8_st128(qd + kt1_off + (size_t)(pp0 + 1u) * 128u, Q6_Vhf_vcvt_VsfVsf(r12, r13));
            if (r_base + 4u >= tokens) {
                for (unsigned pp = pp0 + 2u; pp < 16u; ++pp) {
                    w8_st128(qd + kt0_off + (size_t)pp * 128u, zero);
                    w8_st128(qd + kt1_off + (size_t)pp * 128u, zero);
                }
            }
        }
        return;
    }
    if (r_base >= tokens) return;
    if (mode == APX_W8_EPI_V_KV_FP16) {
        const unsigned kvs = epi->kv_stride;
        uint16_t *kv0 = epi->kv_dst + (size_t)r_base * kvs;
        for (unsigned ct = ct0; ct < ct1; ct += 2u) {
            HVX_Vector a0, a1, a2, a3, b0, b1, b2, b3, e, o;
            w8_dec_ct_sf(ob, dw_vtcm, ct, da0, da1, da2, da3, sign_80, zero, &a0, &a1, &a2, &a3);
            w8_dec_ct_sf(ob, dw_vtcm, ct + 1u, da0, da1, da2, da3, sign_80, zero, &b0, &b1, &b2, &b3);
            const unsigned o_off = ct * 32u;
            w8_deint_pair(a0, b0, &e, &o);
            w8_st128(kv0 + o_off, Q6_Vhf_vcvt_VsfVsf(e, o));
            if (full_quad) {
                w8_deint_pair(a1, b1, &e, &o);
                w8_st128(kv0 + kvs + o_off, Q6_Vhf_vcvt_VsfVsf(e, o));
                w8_deint_pair(a2, b2, &e, &o);
                w8_st128(kv0 + 2u * kvs + o_off, Q6_Vhf_vcvt_VsfVsf(e, o));
                w8_deint_pair(a3, b3, &e, &o);
                w8_st128(kv0 + 3u * kvs + o_off, Q6_Vhf_vcvt_VsfVsf(e, o));
            } else {
                if (v1) { w8_deint_pair(a1, b1, &e, &o); w8_st128(kv0 + kvs + o_off, Q6_Vhf_vcvt_VsfVsf(e, o)); }
                if (v2) { w8_deint_pair(a2, b2, &e, &o); w8_st128(kv0 + 2u * kvs + o_off, Q6_Vhf_vcvt_VsfVsf(e, o)); }
            }
        }
        return;
    }
    if (mode == APX_W8_EPI_K_ROPE_FP16) {
        const unsigned kvs = epi->kv_stride;
        uint16_t *kv0 = epi->kv_dst + (size_t)r_base * kvs;
        for (unsigned ct = ct0; ct < ct1; ct += 2u) {
            HVX_Vector a0, a1, a2, a3, b0, b1, b2, b3, e, o, ne, no;
            w8_dec_ct_sf(ob, dw_vtcm, ct, da0, da1, da2, da3, sign_80, zero, &a0, &a1, &a2, &a3);
            w8_dec_ct_sf(ob, dw_vtcm, ct + 1u, da0, da1, da2, da3, sign_80, zero, &b0, &b1, &b2, &b3);
            const unsigned chunk = (ct >> 1u) & 1u;
            const size_t cs_base = (size_t)r_base * 64u + (size_t)chunk * 32u;
            const unsigned o_off = ct * 32u;
            w8_deint_pair(a0, b0, &e, &o);
            w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base), w8_ld128(epi->sn + cs_base), &ne, &no);
            w8_st128(kv0 + o_off, Q6_Vhf_vcvt_VsfVsf(ne, no));
            if (full_quad) {
                w8_deint_pair(a1, b1, &e, &o);
                w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base + 64u), w8_ld128(epi->sn + cs_base + 64u), &ne, &no);
                w8_st128(kv0 + kvs + o_off, Q6_Vhf_vcvt_VsfVsf(ne, no));
                w8_deint_pair(a2, b2, &e, &o);
                w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base + 128u), w8_ld128(epi->sn + cs_base + 128u), &ne, &no);
                w8_st128(kv0 + 2u * kvs + o_off, Q6_Vhf_vcvt_VsfVsf(ne, no));
                w8_deint_pair(a3, b3, &e, &o);
                w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base + 192u), w8_ld128(epi->sn + cs_base + 192u), &ne, &no);
                w8_st128(kv0 + 3u * kvs + o_off, Q6_Vhf_vcvt_VsfVsf(ne, no));
            } else {
                if (v1) {
                    w8_deint_pair(a1, b1, &e, &o);
                    w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base + 64u), w8_ld128(epi->sn + cs_base + 64u), &ne, &no);
                    w8_st128(kv0 + kvs + o_off, Q6_Vhf_vcvt_VsfVsf(ne, no));
                }
                if (v2) {
                    w8_deint_pair(a2, b2, &e, &o);
                    w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base + 128u), w8_ld128(epi->sn + cs_base + 128u), &ne, &no);
                    w8_st128(kv0 + 2u * kvs + o_off, Q6_Vhf_vcvt_VsfVsf(ne, no));
                }
            }
        }
        return;
    }
    /* APX_W8_EPI_Q_ROPE_F32 */
    float *dst0 = out + (size_t)r_base * out_stride;
    for (unsigned ct = ct0; ct < ct1; ct += 2u) {
        HVX_Vector a0, a1, a2, a3, b0, b1, b2, b3, e, o, ne, no, r0, r1;
        w8_dec_ct_sf(ob, dw_vtcm, ct, da0, da1, da2, da3, sign_80, zero, &a0, &a1, &a2, &a3);
        w8_dec_ct_sf(ob, dw_vtcm, ct + 1u, da0, da1, da2, da3, sign_80, zero, &b0, &b1, &b2, &b3);
        const unsigned chunk = (ct >> 1u) & 1u;
        const size_t cs_base = (size_t)r_base * 64u + (size_t)chunk * 32u;
        const unsigned off = ct * 32u;
        w8_deint_pair(a0, b0, &e, &o);
        w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base), w8_ld128(epi->sn + cs_base), &ne, &no);
        w8_reint_pair(ne, no, &r0, &r1);
        w8_st128(dst0 + off, r0);
        w8_st128(dst0 + off + 32u, r1);
        if (full_quad) {
            w8_deint_pair(a1, b1, &e, &o);
            w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base + 64u), w8_ld128(epi->sn + cs_base + 64u), &ne, &no);
            w8_reint_pair(ne, no, &r0, &r1);
            w8_st128(dst0 + out_stride + off, r0);
            w8_st128(dst0 + out_stride + off + 32u, r1);
            w8_deint_pair(a2, b2, &e, &o);
            w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base + 128u), w8_ld128(epi->sn + cs_base + 128u), &ne, &no);
            w8_reint_pair(ne, no, &r0, &r1);
            w8_st128(dst0 + 2u * out_stride + off, r0);
            w8_st128(dst0 + 2u * out_stride + off + 32u, r1);
            w8_deint_pair(a3, b3, &e, &o);
            w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base + 192u), w8_ld128(epi->sn + cs_base + 192u), &ne, &no);
            w8_reint_pair(ne, no, &r0, &r1);
            w8_st128(dst0 + 3u * out_stride + off, r0);
            w8_st128(dst0 + 3u * out_stride + off + 32u, r1);
        } else {
            if (v1) {
                w8_deint_pair(a1, b1, &e, &o);
                w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base + 64u), w8_ld128(epi->sn + cs_base + 64u), &ne, &no);
                w8_reint_pair(ne, no, &r0, &r1);
                w8_st128(dst0 + out_stride + off, r0);
                w8_st128(dst0 + out_stride + off + 32u, r1);
            }
            if (v2) {
                w8_deint_pair(a2, b2, &e, &o);
                w8_rope_rot(e, o, w8_ld128(epi->cs + cs_base + 128u), w8_ld128(epi->sn + cs_base + 128u), &ne, &no);
                w8_reint_pair(ne, no, &r0, &r1);
                w8_st128(dst0 + 2u * out_stride + off, r0);
                w8_st128(dst0 + 2u * out_stride + off + 32u, r1);
            }
        }
    }
}

void apx_hmx_w8a8_out_qkv_range(
    float *out, unsigned out_stride, const uint8_t *out_vtcm,
    const float *da_vtcm, const float *dw_vtcm,
    const struct apx_hmx_w8a8_plan *p, unsigned unit0, unsigned unit1,
    const struct apx_hmx_w8a8_qkv_epi *epi) {
    const unsigned n_rt = p->n_row_tiles_64;
    const unsigned ncol = p->ncol;
    const unsigned npairs = p->npairs;
    const unsigned tokens = p->tokens;
    const unsigned c_blocks = (ncol >= 8u && (ncol & 3u) == 0u) ? 4u : 1u;
    const unsigned ct_step = (c_blocks == 4u) ? (ncol >> 2u) : ncol;
    const unsigned total = apx_hmx_w8a8_out_units(p);
    if (unit1 > total) unit1 = total;
    if (unit0 >= unit1) return;
    (void)n_rt;
    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned q = (c_blocks == 4u) ? (u >> 2u) : u;
        const unsigned cb = (c_blocks == 4u) ? (u & 3u) : 0u;
        const unsigned i = q >> 4u;
        const unsigned rg = q & 15u;
        const unsigned r_base = q << 2u;
        const unsigned ct0 = cb * ct_step;
        const unsigned ct1 = ct0 + ct_step;
        const uint8_t *ob = out_vtcm + (size_t)i * npairs * (4u * APX_W8A8_OUT_TILE_BYTES) + rg * 128u;
        const float *da = da_vtcm + r_base;
        w8_out_qkv_unit(out, out_stride, r_base, ct0, ct1, ob, dw_vtcm,
                        w8_splatf(da[0]), w8_splatf(da[1]),
                        w8_splatf(da[2]), w8_splatf(da[3]),
                        tokens, (r_base + 3u < tokens),
                        (r_base + 1u < tokens), (r_base + 2u < tokens), epi);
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
    const unsigned out_np = p->out_streamed ? p->out_group_pairs : npairs;

    for (unsigned g = 0; g < ng; ++g) {
        for (unsigned lp = 0; lp < npairs_chunk; ++lp) {
            const unsigned gp = pair0 + lp;
            const unsigned out_p = p->out_streamed ? (gp & (out_np - 1u)) : gp;
            const uint8_t *wt_pair = wbuf + ((size_t)lp * n_kt + (size_t)g * 64u) * APX_W8A8_WT_PAIR_BYTES;
            const uint8_t *bias4 = bias_vtcm + ((size_t)gp * ng + g) * APX_W8A8_BIAS_PAIR_BYTES;
            apx_hmx_w8a8_load_bias4(bias4);
            for (unsigned i = 0; i < n_rt; ++i) {
                const uint8_t *act = act_vtcm + ((size_t)i * n_kt + (size_t)g * 64u) * APX_W8A8_ACT_TILE_BYTES;
                uint8_t *out4 = out_vtcm + (((size_t)g * n_rt + i) * out_np + out_p) * (4u * APX_W8A8_OUT_TILE_BYTES);
                apx_hmx_w8a8_64x64_2k(act, wt_pair, out4);
            }
        }
    }
}

static inline int w8_f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (int)u;
}

static inline HVX_Vector w8_sig_qf16(
    HVX_Vector g_hf, HVX_Vector zero,
    HVX_Vector sign_hf, HVX_Vector neg9_hf, HVX_Vector pos9_hf,
    HVX_Vector magic_hf, HVX_Vector c2_hf, HVX_Vector one_hf,
    HVX_Vector two_qf, HVX_Vector rnd16) {
    const HVX_Vector ng_hf = Q6_V_vxor_VV(g_hf, sign_hf);
    const HVX_Vector x_hf = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(ng_hf, neg9_hf), pos9_hf);
    const HVX_Vector z_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
        Q6_Vqf16_vmpy_VhfRhf(x_hf, 0x3dc53dc5), magic_hf));
    const HVX_Vector nf_hf = Q6_Vhf_vsub_VhfVhf(z_hf, magic_hf);
    const HVX_Vector r_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(
        Q6_Vqf16_vadd_VhfVhf(x_hf, zero), Q6_Vqf16_vmpy_VhfRhf(nf_hf, 0x398c398c)));
    HVX_Vector p_qf = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfRhf(r_hf, 0x31553155), c2_hf);
    p_qf = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p_qf, r_hf), one_hf);
    p_qf = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p_qf, r_hf), one_hf);
    const HVX_Vector e_hf = Q6_Vh_vadd_VhVh(Q6_Vhf_equals_Vqf16(p_qf), Q6_Vh_vasl_VhR(z_hf, 10));
    const HVX_Vector d_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(e_hf, one_hf));
    HVX_Vector rec = Q6_Vh_vsub_VhVh(rnd16, d_hf);
    rec = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
        Q6_Vqf16_vsub_Vqf16Vqf16(two_qf, Q6_Vqf16_vmpy_VhfVhf(d_hf, rec)), rec));
    rec = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
        Q6_Vqf16_vsub_Vqf16Vqf16(two_qf, Q6_Vqf16_vmpy_VhfVhf(d_hf, rec)), rec));
    return rec;
}

/* 32-entry symmetric PWL sigmoid LUT on |x| in [0, 7.75], step h=0.25,
 * placed at even halfwords for hardware vlut16 (max error 7.94e-4 < 0.8 ULP FP16). */
static const _Alignas(128) uint16_t w8_sig_lut32_hf[64] = {
    0x3800, 0, 0x387f, 0, 0x38fb, 0, 0x396f, 0, 0x39d9, 0, 0x3a38, 0, 0x3a8a, 0, 0x3ad1, 0,
    0x3b0c, 0, 0x3b3d, 0, 0x3b65, 0, 0x3b85, 0, 0x3b9f, 0, 0x3bb4, 0, 0x3bc4, 0, 0x3bd1, 0,
    0x3bdb, 0, 0x3be3, 0, 0x3be9, 0, 0x3bee, 0, 0x3bf2, 0, 0x3bf5, 0, 0x3bf8, 0, 0x3bfa, 0,
    0x3bfb, 0, 0x3bfc, 0, 0x3bfd, 0, 0x3bfe, 0, 0x3bfe, 0, 0x3bff, 0, 0x3bff, 0, 0x3bff, 0,
};
static const _Alignas(128) uint16_t w8_slp_lut32_hf[64] = {
    0x2c00, 0, 0x2be0, 0, 0x2b85, 0, 0x2af9, 0, 0x2a4b, 0, 0x298a, 0, 0x28c6, 0, 0x2809, 0,
    0x26b8, 0, 0x2585, 0, 0x247d, 0, 0x233b, 0, 0x21c8, 0, 0x2099, 0, 0x1f49, 0, 0x1dbf, 0,
    0x1c86, 0, 0x1b19, 0, 0x1990, 0, 0x185b, 0, 0x16cf, 0, 0x1551, 0, 0x1427, 0, 0x127a, 0,
    0x110d, 0, 0x0fe0, 0, 0x0e24, 0, 0x0cc9, 0, 0x0b75, 0, 0x09cf, 0, 0x0887, 0, 0x070d, 0,
};

static inline void w8_sig_vlut32_pair(
    HVX_Vector g01_hf, HVX_Vector g23_hf,
    HVX_Vector zero, HVX_Vector max_x_hf, HVX_Vector magic_1024_hf,
    HVX_Vector one_hf, HVX_Vector mask1f_b,
    HVX_Vector sig_lut, HVX_Vector slp_lut,
    HVX_Vector *sig01_out, HVX_Vector *sig23_out) {
    const HVX_Vector a01 = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vabs_Vhf(g01_hf), max_x_hf);
    const HVX_Vector a23 = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vabs_Vhf(g23_hf), max_x_hf);
    const HVX_Vector u01_qf = Q6_Vqf16_vmpy_VhfRhf(a01, 0x44004400);
    const HVX_Vector u23_qf = Q6_Vqf16_vmpy_VhfRhf(a23, 0x44004400);
    const HVX_Vector t01 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(u01_qf, magic_1024_hf));
    const HVX_Vector t23 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(u23_qf, magic_1024_hf));
    const HVX_Vector f01 = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vsub_Vqf16Vhf(u01_qf, Q6_Vhf_vsub_VhfVhf(t01, magic_1024_hf)));
    const HVX_Vector f23 = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vsub_Vqf16Vhf(u23_qf, Q6_Vhf_vsub_VhfVhf(t23, magic_1024_hf)));
    const HVX_Vector idx01 = Q6_V_vand_VV(Q6_Vb_vshuffe_VbVb(t23, t01), mask1f_b);
    HVX_VectorPair vp = Q6_Wh_vlut16_VbVhI(idx01, sig_lut, 0);
    vp = Q6_Wh_vlut16or_WhVbVhI(vp, idx01, sig_lut, 1);
    HVX_VectorPair sp = Q6_Wh_vlut16_VbVhI(idx01, slp_lut, 0);
    sp = Q6_Wh_vlut16or_WhVbVhI(sp, idx01, slp_lut, 1);
    const HVX_Vector s01 = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f01, Q6_V_lo_W(sp)), Q6_V_lo_W(vp)));
    const HVX_Vector s23 = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f23, Q6_V_hi_W(sp)), Q6_V_hi_W(vp)));
    const HVX_VectorPred n01 = Q6_Q_vcmp_gt_VhVh(zero, g01_hf);
    const HVX_VectorPred n23 = Q6_Q_vcmp_gt_VhVh(zero, g23_hf);
    *sig01_out = Q6_V_vmux_QVV(n01, Q6_Vhf_vsub_VhfVhf(one_hf, s01), s01);
    *sig23_out = Q6_V_vmux_QVV(n23, Q6_Vhf_vsub_VhfVhf(one_hf, s23), s23);
}

static __attribute__((noinline)) void w8_gu_pass1_quad(
    const uint8_t *gb_base, const uint8_t *ub_base,
    const float *dw_gate, const float *dw_up, const float *da_in,
    unsigned g_local, uint8_t *lt_hf, float amax[4]) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R((int)0x80);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector max_x_hf = Q6_Vh_vsplat_R((int)0x47c0);      /* 7.75 */
    const HVX_Vector magic_1024_hf = Q6_Vh_vsplat_R((int)0x6400); /* 1024.0 */
    const HVX_Vector one_hf = Q6_Vh_vsplat_R((int)0x3c00);
    const HVX_Vector mask1f_b = Q6_Vb_vsplat_R(0x1f);
    const HVX_Vector sig_lut = w8_ld128(w8_sig_lut32_hf);
    const HVX_Vector slp_lut = w8_ld128(w8_slp_lut32_hf);
    const int da0_b = w8_f32_bits(da_in[0]);
    const int da1_b = w8_f32_bits(da_in[1]);
    const int da2_b = w8_f32_bits(da_in[2]);
    const int da3_b = w8_f32_bits(da_in[3]);
    const int da0_sq_b = w8_f32_bits(da_in[0] * da_in[0]);
    const int da1_sq_b = w8_f32_bits(da_in[1] * da_in[1]);
    const int da2_sq_b = w8_f32_bits(da_in[2] * da_in[2]);
    const int da3_sq_b = w8_f32_bits(da_in[3] * da_in[3]);
    HVX_Vector mx01_hf = zero, mx23_hf = zero;
    const unsigned ct_base = g_local * 64u;
    size_t p_off = (size_t)ct_base * (2u * APX_W8A8_OUT_TILE_BYTES);
    #pragma clang loop unroll(disable)
    for (unsigned kt = 0; kt < 64u; ++kt, p_off += (2u * APX_W8A8_OUT_TILE_BYTES)) {
        const unsigned ct_loc = ct_base + kt;
        const size_t loff = (size_t)kt * 256u;
        const HVX_Vector dwg_sf = w8_ld128(dw_gate + (size_t)ct_loc * 32u);
        const HVX_Vector dwu_sf = w8_ld128(dw_up + (size_t)ct_loc * 32u);
        const HVX_Vector dwg_qf = Q6_Vqf32_vadd_VsfVsf(dwg_sf, zero);
        const HVX_Vector dw_gu_qf = Q6_Vqf32_vmpy_VsfVsf(dwg_sf, dwu_sf);
        const HVX_VectorPair g16 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(w8_ld128(gb_base + p_off), sign_80),
            w8_ld128(gb_base + p_off + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair u16 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(w8_ld128(ub_base + p_off), sign_80),
            w8_ld128(ub_base + p_off + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair gp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(g16));
        const HVX_VectorPair gp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(g16));
        const HVX_Vector g0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(gp01)), da0_b), dwg_qf);
        const HVX_Vector g1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(gp01)), da1_b), dwg_qf);
        const HVX_Vector g2_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(gp23)), da2_b), dwg_qf);
        const HVX_Vector g3_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(gp23)), da3_b), dwg_qf);
        HVX_VectorPair gu01_i = Q6_Ww_vmpy_VhVh(Q6_V_lo_W(g16), Q6_V_lo_W(u16));
        gu01_i = Q6_W_vshuff_VVR(Q6_V_hi_W(gu01_i), Q6_V_lo_W(gu01_i), -4);
        HVX_VectorPair gu23_i = Q6_Ww_vmpy_VhVh(Q6_V_hi_W(g16), Q6_V_hi_W(u16));
        gu23_i = Q6_W_vshuff_VVR(Q6_V_hi_W(gu23_i), Q6_V_lo_W(gu23_i), -4);
        const HVX_Vector gu0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(gu01_i)), da0_sq_b), dw_gu_qf);
        const HVX_Vector gu1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(gu01_i)), da1_sq_b), dw_gu_qf);
        const HVX_Vector gu2_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(gu23_i)), da2_sq_b), dw_gu_qf);
        const HVX_Vector gu3_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(gu23_i)), da3_sq_b), dw_gu_qf);
        const HVX_Vector g01_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(g1_qf, g0_qf));
        const HVX_Vector g23_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(g3_qf, g2_qf));
        HVX_Vector sig01_hf, sig23_hf;
        w8_sig_vlut32_pair(g01_hf, g23_hf, zero, max_x_hf, magic_1024_hf, one_hf,
                           mask1f_b, sig_lut, slp_lut, &sig01_hf, &sig23_hf);
        /* Keep gu*sig in QF32 to avoid FP16 overflow when |gate*up| is large. */
        const HVX_VectorPair sig01_qf = Q6_Wqf32_vmpy_VhfVhf(sig01_hf, one_hf);
        const HVX_VectorPair sig23_qf = Q6_Wqf32_vmpy_VhfVhf(sig23_hf, one_hf);
        const HVX_Vector y01_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_Vqf32Vqf32(gu1_qf, Q6_V_hi_W(sig01_qf)),
            Q6_Vqf32_vmpy_Vqf32Vqf32(gu0_qf, Q6_V_lo_W(sig01_qf))));
        const HVX_Vector y23_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_Vqf32Vqf32(gu3_qf, Q6_V_hi_W(sig23_qf)),
            Q6_Vqf32_vmpy_Vqf32Vqf32(gu2_qf, Q6_V_lo_W(sig23_qf))));
        w8_st128(lt_hf + loff, y01_hf);
        w8_st128(lt_hf + loff + 128u, y23_hf);
        mx01_hf = Q6_Vhf_vmax_VhfVhf(mx01_hf, Q6_Vhf_vabs_Vhf(y01_hf));
        mx23_hf = Q6_Vhf_vmax_VhfVhf(mx23_hf, Q6_Vhf_vabs_Vhf(y23_hf));
    }
    const HVX_VectorPair mx01 = Q6_Wsf_vcvt_Vhf(mx01_hf);
    const HVX_VectorPair mx23 = Q6_Wsf_vcvt_Vhf(mx23_hf);
    amax[0] = w8_hmax_sf(Q6_V_lo_W(mx01));
    amax[1] = w8_hmax_sf(Q6_V_hi_W(mx01));
    amax[2] = w8_hmax_sf(Q6_V_lo_W(mx23));
    amax[3] = w8_hmax_sf(Q6_V_hi_W(mx23));
}

#define W8_GU_HALF_BODY(DO_STORE_O, DO_V0, DO_V1, HI_HALF) do { \
    const unsigned ct_loc = g_local * 64u + kt; \
    const unsigned ct_out = g_down * 64u + kt; \
    const size_t p_off = ((size_t)(ct_loc >> 1u) * 4u + (ct_loc & 1u) * 2u) * APX_W8A8_OUT_TILE_BYTES; \
    const HVX_Vector dwg_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_gate + (size_t)ct_loc * 32u), zero); \
    const HVX_Vector dwu_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_up + (size_t)ct_loc * 32u), zero); \
    const HVX_VectorPair g16 = Q6_W_vshuff_VVR( \
        Q6_V_vxor_VV(w8_ld128(gb_base + p_off), sign_80), \
        w8_ld128(gb_base + p_off + APX_W8A8_OUT_TILE_BYTES), -1); \
    const HVX_VectorPair u16 = Q6_W_vshuff_VVR( \
        Q6_V_vxor_VV(w8_ld128(ub_base + p_off), sign_80), \
        w8_ld128(ub_base + p_off + APX_W8A8_OUT_TILE_BYTES), -1); \
    const HVX_VectorPair gp = Q6_Ww_vunpack_Vh((HI_HALF) ? Q6_V_hi_W(g16) : Q6_V_lo_W(g16)); \
    const HVX_VectorPair up = Q6_Ww_vunpack_Vh((HI_HALF) ? Q6_V_hi_W(u16) : Q6_V_lo_W(u16)); \
    const HVX_Vector g0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(gp)), da0_b), dwg_qf); \
    const HVX_Vector g1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(gp)), da1_b), dwg_qf); \
    const HVX_Vector u0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(up)), da0_b), dwu_qf); \
    const HVX_Vector u1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(up)), da1_b), dwu_qf); \
    const HVX_Vector gu0_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(g0_qf, u0_qf)); \
    const HVX_Vector gu1_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(g1_qf, u1_qf)); \
    const HVX_Vector g_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(g1_qf, g0_qf)); \
    const HVX_Vector sig_hf = w8_sig_qf16(g_hf, zero, sign_hf, neg9_hf, pos9_hf, \
        magic_hf, c2_hf, one_hf, two_qf, rnd16); \
    const HVX_VectorPair sig_sf = Q6_Wsf_vcvt_Vhf(sig_hf); \
    const HVX_Vector y0_qf = Q6_Vqf32_vmpy_VsfVsf(gu0_sf, Q6_V_lo_W(sig_sf)); \
    const HVX_Vector y1_qf = Q6_Vqf32_vmpy_VsfVsf(gu1_sf, Q6_V_hi_W(sig_sf)); \
    const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(y0_qf); \
    const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(y1_qf); \
    mx_hf = Q6_Vhf_vmax_VhfVhf(mx_hf, Q6_Vhf_vabs_Vhf(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(y1_qf, y0_qf)))); \
    const unsigned loff = kt * 32u; \
    w8_st128(lt0 + loff, y0); \
    w8_st128(lt1 + loff, y1); \
    if (DO_STORE_O) { \
        const unsigned ooff = ct_out * 32u; \
        if (DO_V0) w8_st128(o0 + ooff, y0); \
        if (DO_V1) w8_st128(o1 + ooff, y1); \
    } \
} while (0)

#define DEFINE_W8_GU_HALF(NAME, HI_HALF) \
static __attribute__((noinline)) void NAME( \
    const uint8_t *gb_base, const uint8_t *ub_base, \
    const float *dw_gate, const float *dw_up, float da0_s, float da1_s, \
    unsigned g_down, unsigned g_local, float *lt0, float *lt1, float *o0, float *o1, \
    int write_fp32, int v0, int v1, float *amax0, float *amax1) { \
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R((int)0x80); \
    const HVX_Vector zero = Q6_V_vzero(); \
    const HVX_Vector sign_hf = Q6_Vh_vsplat_R((int)0x8000); \
    const HVX_Vector neg9_hf = Q6_Vh_vsplat_R((int)0xc880); \
    const HVX_Vector pos9_hf = Q6_Vh_vsplat_R((int)0x4880); \
    const HVX_Vector magic_hf = Q6_Vh_vsplat_R((int)0x6600); \
    const HVX_Vector c2_hf = Q6_Vh_vsplat_R((int)0x3800); \
    const HVX_Vector one_hf = Q6_Vh_vsplat_R((int)0x3c00); \
    const HVX_Vector two_qf = Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vsplat_R((int)0x4000), zero); \
    const HVX_Vector rnd16 = Q6_Vh_vsplat_R((int)0x77e6); \
    const int da0_b = w8_f32_bits(da0_s); \
    const int da1_b = w8_f32_bits(da1_s); \
    HVX_Vector mx_hf = zero; \
    if (!write_fp32 && v0 && v1) { \
        _Pragma("clang loop unroll(disable)") \
        for (unsigned kt = 0; kt < 64u; ++kt) { \
            W8_GU_HALF_BODY(0, 1, 1, HI_HALF); \
        } \
    } else { \
        _Pragma("clang loop unroll(disable)") \
        for (unsigned kt = 0; kt < 64u; ++kt) { \
            W8_GU_HALF_BODY(write_fp32, v0, v1, HI_HALF); \
        } \
    } \
    const HVX_VectorPair mx_sf = Q6_Wsf_vcvt_Vhf(mx_hf); \
    *amax0 = v0 ? w8_hmax_sf(Q6_V_lo_W(mx_sf)) : 0.0f; \
    *amax1 = v1 ? w8_hmax_sf(Q6_V_hi_W(mx_sf)) : 0.0f; \
}

DEFINE_W8_GU_HALF(w8_gu_pass1_lo, 0)
DEFINE_W8_GU_HALF(w8_gu_pass1_hi, 1)
#undef DEFINE_W8_GU_HALF
#undef W8_GU_HALF_BODY

static __attribute__((noinline)) int w8_gu_pass1_unit(
    const uint8_t *gb_base, const uint8_t *ub_base,
    const float *dw_gate, const float *dw_up, const float *da_in,
    unsigned g_down, unsigned g_local, float *lt, uint8_t *lt_hf,
    float *out_fp32, unsigned out_stride,
    int write_fp32, int v1, int v2, int v3, float amax[4]) {
    if (!write_fp32 && v3) {
        w8_gu_pass1_quad(gb_base, ub_base, dw_gate, dw_up, da_in, g_local, lt_hf, amax);
        if ((amax[0] <= 65000.0f) && (amax[1] <= 65000.0f) &&
            (amax[2] <= 65000.0f) && (amax[3] <= 65000.0f)) {
            return 1;
        }
    }
    w8_gu_pass1_lo(gb_base, ub_base, dw_gate, dw_up, da_in[0], da_in[1],
                   g_down, g_local, lt + 0u * 2048u, lt + 1u * 2048u,
                   out_fp32, out_fp32 + out_stride, write_fp32, 1, v1,
                   &amax[0], &amax[1]);
    if (v2) {
        w8_gu_pass1_hi(gb_base, ub_base, dw_gate, dw_up, da_in[2], da_in[3],
                       g_down, g_local, lt + 2u * 2048u, lt + 3u * 2048u,
                       out_fp32 + 2u * out_stride, out_fp32 + 3u * out_stride,
                       write_fp32, 1, v3, &amax[2], &amax[3]);
    } else {
        amax[2] = 0.0f;
        amax[3] = 0.0f;
    }
    return 0;
}

void apx_hmx_w8a8_gu_swiglu_pack_range(
    float *out_fp32, unsigned out_stride, int write_fp32, uint8_t *vtcm,
    const struct apx_hmx_w8a8_gu_plan *gu, unsigned lane, unsigned nlanes,
    unsigned g_only) {
    const unsigned n_rt = gu->base.n_row_tiles_64;
    const unsigned tokens = gu->base.tokens;
    const unsigned npairs = gu->base.npairs;
    const unsigned streamed = gu->streamed_groups == 3u;
    const unsigned total = streamed ? (n_rt * 16u) : (n_rt * 3u * 16u);
    if (!nlanes) return;

    const uint8_t *gate_out = vtcm + gu->gate_out_off;
    const uint8_t *up_out = vtcm + gu->up_out_off;
    const float *dw_gate = (const float *)(vtcm + gu->dw_gate_off);
    const float *dw_up = (const float *)(vtcm + gu->dw_up_off);
    const float *da_in = (const float *)(vtcm + gu->da_in_off);
    uint8_t *act_down = vtcm + gu->act_down_off;
    float *da_down = (float *)(vtcm + gu->da_down_off);
    float *lt = (float *)(vtcm + gu->glu_tmp_off) + (size_t)lane * 4u * 2048u;
    uint8_t *lt_hf = (uint8_t *)lt + (size_t)(lane & 7u) * 128u;
    const float inv127 = 1.0f / 127.0f;

    for (unsigned u = lane; u < total; u += nlanes) {
        const unsigned g_down = streamed ? g_only : (u % 3u);
        const unsigned q = streamed ? u : (u / 3u);
        const unsigned rg = q & 15u;
        const unsigned i = q >> 4u;
        const unsigned g_local = streamed ? 0u : g_down;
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
        const int used_hf = w8_gu_pass1_unit(gate_out + tile_row_off, up_out + tile_row_off,
                         dw_gate, dw_up, da_in + r_base, g_down, g_local, lt, lt_hf,
                         out_fp32 + (size_t)r_base * out_stride, out_stride,
                         write_fp32, v1, v2, v3, amax);
        da_dst[0] = amax[0] * inv127;
        da_dst[1] = amax[1] * inv127;
        da_dst[2] = amax[2] * inv127;
        da_dst[3] = amax[3] * inv127;
        if (used_hf) {
            w8_pack_pass2_hf(lt_hf, tile_dst, amax);
        } else {
            w8_pack_pass2(lt, 2048u, tile_dst, amax, 1, v1, v2, v3);
        }
    }
}

void apx_hmx_w8a8_copy_vtcm_range(
    uint8_t *dst, const uint8_t *src, unsigned u0, unsigned u1) {
    for (unsigned u = u0; u < u1; ++u) {
        const size_t off = (size_t)u * 128u;
        w8_st128(dst + off, w8_ld128(src + off));
    }
}

/* ---- 3b. Fused W8A8 output + residual add + RMSNorm + next W8A8 pack ---- */
static inline int w8_f32_bits_out(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (int)u;
}

static __attribute__((noinline)) void w8_out_add_rms_ng1_pass1(
    float *dst0, unsigned out_stride, const uint8_t *ob,
    const float *dw_vtcm, const float da[4], const float *w_rms,
    float *lt, int full_quad, int v1, int v2, float ssq[4], float amax[4]) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R((int)0x80);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector abs_mask = w8_splat(0x7fffffffu);
    float *dst1 = dst0 + out_stride;
    float *dst2 = dst1 + out_stride;
    float *dst3 = dst2 + out_stride;
    const int da0_b = w8_f32_bits_out(da[0]);
    const int da1_b = w8_f32_bits_out(da[1]);
    const int da2_b = w8_f32_bits_out(da[2]);
    const int da3_b = w8_f32_bits_out(da[3]);

    if (full_quad) {
        HVX_Vector s0, s1, s2, s3, mx01_hf, mx23_hf;
        {
            const HVX_Vector dw_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm), zero);
            const HVX_VectorPair vp16 = Q6_W_vshuff_VVR(
                Q6_V_vxor_VV(w8_ld128(ob), sign_80),
                w8_ld128(ob + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp16));
            const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp16));
            const HVX_Vector wv = w8_ld128u(w_rms);
            const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp01)), da0_b), dw_qf),
                w8_ld128(dst0)));
            const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp01)), da1_b), dw_qf),
                w8_ld128(dst1)));
            const HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp23)), da2_b), dw_qf),
                w8_ld128(dst2)));
            const HVX_Vector y3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp23)), da3_b), dw_qf),
                w8_ld128(dst3)));
            w8_st128(dst0, y0);
            w8_st128(dst1, y1);
            w8_st128(dst2, y2);
            w8_st128(dst3, y3);
            s0 = Q6_Vqf32_vmpy_VsfVsf(y0, y0);
            s1 = Q6_Vqf32_vmpy_VsfVsf(y1, y1);
            s2 = Q6_Vqf32_vmpy_VsfVsf(y2, y2);
            s3 = Q6_Vqf32_vmpy_VsfVsf(y3, y3);
            const HVX_Vector z0_qf = Q6_Vqf32_vmpy_VsfVsf(y0, wv);
            const HVX_Vector z1_qf = Q6_Vqf32_vmpy_VsfVsf(y1, wv);
            w8_st128(lt + 0u, Q6_Vsf_equals_Vqf32(z0_qf));
            w8_st128(lt + 32u, Q6_Vsf_equals_Vqf32(z1_qf));
            mx01_hf = Q6_Vhf_vabs_Vhf(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(z1_qf, z0_qf)));
            const HVX_Vector z2_qf = Q6_Vqf32_vmpy_VsfVsf(y2, wv);
            const HVX_Vector z3_qf = Q6_Vqf32_vmpy_VsfVsf(y3, wv);
            w8_st128(lt + 64u, Q6_Vsf_equals_Vqf32(z2_qf));
            w8_st128(lt + 96u, Q6_Vsf_equals_Vqf32(z3_qf));
            mx23_hf = Q6_Vhf_vabs_Vhf(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(z3_qf, z2_qf)));
        }
        #pragma clang loop unroll(disable)
        for (unsigned ct = 1u; ct < 64u; ++ct) {
            const unsigned off = ct * 32u;
            const unsigned loff = ct * 128u;
            const HVX_Vector dw_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm + off), zero);
            const uint8_t *tp = ob + (size_t)ct * (2u * APX_W8A8_OUT_TILE_BYTES);
            const HVX_VectorPair vp16 = Q6_W_vshuff_VVR(
                Q6_V_vxor_VV(w8_ld128(tp), sign_80),
                w8_ld128(tp + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp16));
            const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp16));
            const HVX_Vector wv = w8_ld128u(w_rms + off);
            const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp01)), da0_b), dw_qf),
                w8_ld128(dst0 + off)));
            w8_st128(dst0 + off, y0);
            s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(y0, y0));
            const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp01)), da1_b), dw_qf),
                w8_ld128(dst1 + off)));
            w8_st128(dst1 + off, y1);
            s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(y1, y1));
            const HVX_Vector z0_qf = Q6_Vqf32_vmpy_VsfVsf(y0, wv);
            const HVX_Vector z1_qf = Q6_Vqf32_vmpy_VsfVsf(y1, wv);
            w8_st128(lt + loff + 0u, Q6_Vsf_equals_Vqf32(z0_qf));
            w8_st128(lt + loff + 32u, Q6_Vsf_equals_Vqf32(z1_qf));
            mx01_hf = Q6_Vhf_vmax_VhfVhf(mx01_hf, Q6_Vhf_vabs_Vhf(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(z1_qf, z0_qf))));
            const HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp23)), da2_b), dw_qf),
                w8_ld128(dst2 + off)));
            w8_st128(dst2 + off, y2);
            s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2, Q6_Vqf32_vmpy_VsfVsf(y2, y2));
            const HVX_Vector y3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp23)), da3_b), dw_qf),
                w8_ld128(dst3 + off)));
            w8_st128(dst3 + off, y3);
            s3 = Q6_Vqf32_vadd_Vqf32Vqf32(s3, Q6_Vqf32_vmpy_VsfVsf(y3, y3));
            const HVX_Vector z2_qf = Q6_Vqf32_vmpy_VsfVsf(y2, wv);
            const HVX_Vector z3_qf = Q6_Vqf32_vmpy_VsfVsf(y3, wv);
            w8_st128(lt + loff + 64u, Q6_Vsf_equals_Vqf32(z2_qf));
            w8_st128(lt + loff + 96u, Q6_Vsf_equals_Vqf32(z3_qf));
            mx23_hf = Q6_Vhf_vmax_VhfVhf(mx23_hf, Q6_Vhf_vabs_Vhf(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(z3_qf, z2_qf))));
        }
        ssq[0] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s0));
        ssq[1] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s1));
        ssq[2] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s2));
        ssq[3] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s3));
        const HVX_VectorPair mx01 = Q6_Wsf_vcvt_Vhf(mx01_hf);
        const HVX_VectorPair mx23 = Q6_Wsf_vcvt_Vhf(mx23_hf);
        amax[0] = w8_hmax_sf(Q6_V_lo_W(mx01));
        amax[1] = w8_hmax_sf(Q6_V_hi_W(mx01));
        amax[2] = w8_hmax_sf(Q6_V_lo_W(mx23));
        amax[3] = w8_hmax_sf(Q6_V_hi_W(mx23));
        return;
    }

    HVX_Vector s0 = zero, s1 = zero, s2 = zero;
    HVX_Vector m0 = zero, m1 = zero, m2 = zero;
    #pragma clang loop unroll(disable)
    for (unsigned ct = 0u; ct < 64u; ++ct) {
        const unsigned pair = ct >> 1u;
        const unsigned side = ct & 1u;
        const unsigned off = ct * 32u;
        const HVX_Vector dw_qf = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm + off), zero);
        const uint8_t *tp = ob + ((size_t)pair * 4u + side * 2u) * APX_W8A8_OUT_TILE_BYTES;
        const HVX_VectorPair vp16 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(w8_ld128(tp), sign_80),
            w8_ld128(tp + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp16));
        const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp16));
        const HVX_Vector wv = w8_ld128u(w_rms + off);
        const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp01)), da0_b), dw_qf),
            w8_ld128(dst0 + off)));
        w8_st128(dst0 + off, y0);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(y0, y0));
        m0 = Q6_Vsf_vfmax_VsfVsf(m0, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(y0, wv), abs_mask));
        if (v1) {
            const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp01)), da1_b), dw_qf),
                w8_ld128(dst1 + off)));
            w8_st128(dst1 + off, y1);
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(y1, y1));
            m1 = Q6_Vsf_vfmax_VsfVsf(m1, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(y1, wv), abs_mask));
        }
        if (v2) {
            const HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp23)), da2_b), dw_qf),
                w8_ld128(dst2 + off)));
            w8_st128(dst2 + off, y2);
            s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(y2, y2));
            m2 = Q6_Vsf_vfmax_VsfVsf(m2, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(y2, wv), abs_mask));
        }
    }
    ssq[0] = w8_hsum_sf(s0);
    ssq[1] = v1 ? w8_hsum_sf(s1) : 0.0f;
    ssq[2] = v2 ? w8_hsum_sf(s2) : 0.0f;
    ssq[3] = 0.0f;
    amax[0] = w8_hmax_sf(m0);
    amax[1] = v1 ? w8_hmax_sf(m1) : 0.0f;
    amax[2] = v2 ? w8_hmax_sf(m2) : 0.0f;
    amax[3] = 0.0f;
}

static __attribute__((noinline)) void w8_out_add_rms_ng3_pass1(
    float *dst0, unsigned out_stride, const uint8_t *ob_base,
    const float da0[4], const float da1[4], const float da2[4],
    const float *dw_vtcm, size_t out_g_stride, const float *w_rms,
    float *lt, int full_quad, int v1, int v2, float ssq[4], float amax[4]) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R((int)0x80);
    const HVX_Vector abs_mask = w8_splat(0x7fffffffu);
    float *dst1 = dst0 + out_stride;
    float *dst2 = dst1 + out_stride;
    float *dst3 = dst2 + out_stride;
    const int d00 = w8_f32_bits_out(da0[0]), d01 = w8_f32_bits_out(da0[1]);
    const int d02 = w8_f32_bits_out(da0[2]), d03 = w8_f32_bits_out(da0[3]);
    const int d10 = w8_f32_bits_out(da1[0]), d11 = w8_f32_bits_out(da1[1]);
    const int d12 = w8_f32_bits_out(da1[2]), d13 = w8_f32_bits_out(da1[3]);
    const int d20 = w8_f32_bits_out(da2[0]), d21 = w8_f32_bits_out(da2[1]);
    const int d22 = w8_f32_bits_out(da2[2]), d23 = w8_f32_bits_out(da2[3]);

    if (full_quad) {
        const HVX_Vector zero = Q6_V_vzero();
        HVX_Vector s0, s1, s2, s3, mx01_hf, mx23_hf;
        {
            const HVX_Vector dw0 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm + 0u), zero);
            const uint8_t *tp0 = ob_base;
            const HVX_VectorPair p0_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp0), sign_80), w8_ld128(tp0 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p0_16));
            const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p0_16));
            HVX_Vector a0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), d00), dw0);
            HVX_Vector a1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), d01), dw0);
            HVX_Vector a2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), d02), dw0);
            HVX_Vector a3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), d03), dw0);
            const HVX_Vector dw1 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm + 32u), zero);
            const uint8_t *tp1 = tp0 + out_g_stride;
            const HVX_VectorPair p1_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp1), sign_80), w8_ld128(tp1 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p1_16));
            const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p1_16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), d10), dw1));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), d11), dw1));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), d12), dw1));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), d13), dw1));
            const HVX_Vector dw2 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_vtcm + 64u), zero);
            const uint8_t *tp2 = tp1 + out_g_stride;
            const HVX_VectorPair p2_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp2), sign_80), w8_ld128(tp2 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p2_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p2_16));
            const HVX_VectorPair p2_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p2_16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_01)), d20), dw2));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_01)), d21), dw2));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_23)), d22), dw2));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_23)), d23), dw2));
            const HVX_Vector wv = w8_ld128u(w_rms);
            const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, w8_ld128(dst0)));
            const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a1, w8_ld128(dst1)));
            const HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a2, w8_ld128(dst2)));
            const HVX_Vector y3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a3, w8_ld128(dst3)));
            w8_st128(dst0, y0);
            w8_st128(dst1, y1);
            w8_st128(dst2, y2);
            w8_st128(dst3, y3);
            s0 = Q6_Vqf32_vmpy_VsfVsf(y0, y0);
            s1 = Q6_Vqf32_vmpy_VsfVsf(y1, y1);
            s2 = Q6_Vqf32_vmpy_VsfVsf(y2, y2);
            s3 = Q6_Vqf32_vmpy_VsfVsf(y3, y3);
            const HVX_Vector z0_qf = Q6_Vqf32_vmpy_VsfVsf(y0, wv);
            const HVX_Vector z1_qf = Q6_Vqf32_vmpy_VsfVsf(y1, wv);
            w8_st128(lt + 0u, Q6_Vsf_equals_Vqf32(z0_qf));
            w8_st128(lt + 32u, Q6_Vsf_equals_Vqf32(z1_qf));
            mx01_hf = Q6_Vhf_vabs_Vhf(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(z1_qf, z0_qf)));
            const HVX_Vector z2_qf = Q6_Vqf32_vmpy_VsfVsf(y2, wv);
            const HVX_Vector z3_qf = Q6_Vqf32_vmpy_VsfVsf(y3, wv);
            w8_st128(lt + 64u, Q6_Vsf_equals_Vqf32(z2_qf));
            w8_st128(lt + 96u, Q6_Vsf_equals_Vqf32(z3_qf));
            mx23_hf = Q6_Vhf_vabs_Vhf(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(z3_qf, z2_qf)));
        }
        #pragma clang loop unroll(disable)
        for (unsigned ct = 1u; ct < 64u; ++ct) {
            const size_t pair_off = (size_t)ct * (2u * APX_W8A8_OUT_TILE_BYTES);
            const float *dw_ct = dw_vtcm + (size_t)ct * 3u * 32u;
            const HVX_Vector dw0 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 0u), zero);
            const uint8_t *tp0 = ob_base + pair_off;
            const HVX_VectorPair p0_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp0), sign_80), w8_ld128(tp0 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p0_16));
            const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p0_16));
            HVX_Vector a0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), d00), dw0);
            HVX_Vector a1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), d01), dw0);
            HVX_Vector a2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), d02), dw0);
            HVX_Vector a3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), d03), dw0);
            const HVX_Vector dw1 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 32u), zero);
            const uint8_t *tp1 = tp0 + out_g_stride;
            const HVX_VectorPair p1_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp1), sign_80), w8_ld128(tp1 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p1_16));
            const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p1_16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), d10), dw1));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), d11), dw1));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), d12), dw1));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), d13), dw1));
            const HVX_Vector dw2 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 64u), zero);
            const uint8_t *tp2 = tp1 + out_g_stride;
            const HVX_VectorPair p2_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp2), sign_80), w8_ld128(tp2 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p2_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p2_16));
            const HVX_VectorPair p2_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p2_16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_01)), d20), dw2));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_01)), d21), dw2));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_23)), d22), dw2));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_23)), d23), dw2));
            const unsigned off = ct * 32u;
            const unsigned loff = ct * 128u;
            const HVX_Vector wv = w8_ld128u(w_rms + off);
            const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, w8_ld128(dst0 + off)));
            w8_st128(dst0 + off, y0);
            s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(y0, y0));
            const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a1, w8_ld128(dst1 + off)));
            w8_st128(dst1 + off, y1);
            s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(y1, y1));
            const HVX_Vector z0_qf = Q6_Vqf32_vmpy_VsfVsf(y0, wv);
            const HVX_Vector z1_qf = Q6_Vqf32_vmpy_VsfVsf(y1, wv);
            w8_st128(lt + loff + 0u, Q6_Vsf_equals_Vqf32(z0_qf));
            w8_st128(lt + loff + 32u, Q6_Vsf_equals_Vqf32(z1_qf));
            mx01_hf = Q6_Vhf_vmax_VhfVhf(mx01_hf, Q6_Vhf_vabs_Vhf(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(z1_qf, z0_qf))));
            const HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a2, w8_ld128(dst2 + off)));
            w8_st128(dst2 + off, y2);
            s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2, Q6_Vqf32_vmpy_VsfVsf(y2, y2));
            const HVX_Vector y3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a3, w8_ld128(dst3 + off)));
            w8_st128(dst3 + off, y3);
            s3 = Q6_Vqf32_vadd_Vqf32Vqf32(s3, Q6_Vqf32_vmpy_VsfVsf(y3, y3));
            const HVX_Vector z2_qf = Q6_Vqf32_vmpy_VsfVsf(y2, wv);
            const HVX_Vector z3_qf = Q6_Vqf32_vmpy_VsfVsf(y3, wv);
            w8_st128(lt + loff + 64u, Q6_Vsf_equals_Vqf32(z2_qf));
            w8_st128(lt + loff + 96u, Q6_Vsf_equals_Vqf32(z3_qf));
            mx23_hf = Q6_Vhf_vmax_VhfVhf(mx23_hf, Q6_Vhf_vabs_Vhf(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(z3_qf, z2_qf))));
        }
        ssq[0] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s0));
        ssq[1] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s1));
        ssq[2] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s2));
        ssq[3] = w8_hsum_sf(Q6_Vsf_equals_Vqf32(s3));
        const HVX_VectorPair mx01 = Q6_Wsf_vcvt_Vhf(mx01_hf);
        const HVX_VectorPair mx23 = Q6_Wsf_vcvt_Vhf(mx23_hf);
        amax[0] = w8_hmax_sf(Q6_V_lo_W(mx01));
        amax[1] = w8_hmax_sf(Q6_V_hi_W(mx01));
        amax[2] = w8_hmax_sf(Q6_V_lo_W(mx23));
        amax[3] = w8_hmax_sf(Q6_V_hi_W(mx23));
        return;
    }

    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector s0 = zero, s1 = zero, s2 = zero;
    HVX_Vector m0 = zero, m1 = zero, m2 = zero;
    #pragma clang loop unroll(disable)
    for (unsigned ct = 0u; ct < 64u; ++ct) {
        const unsigned pair = ct >> 1u;
        const unsigned side = ct & 1u;
        const size_t pair_off = ((size_t)pair * 4u + side * 2u) * APX_W8A8_OUT_TILE_BYTES;
        const float *dw_ct = dw_vtcm + (size_t)ct * 3u * 32u;
        const HVX_Vector dw0 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 0u), zero);
        const uint8_t *tp0 = ob_base + pair_off;
        const HVX_VectorPair p0_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp0), sign_80), w8_ld128(tp0 + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p0_16));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p0_16));
        HVX_Vector a0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), d00), dw0);
        HVX_Vector a1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), d01), dw0);
        HVX_Vector a2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), d02), dw0);
        const HVX_Vector dw1 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 32u), zero);
        const uint8_t *tp1 = tp0 + out_g_stride;
        const HVX_VectorPair p1_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp1), sign_80), w8_ld128(tp1 + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p1_16));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p1_16));
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), d10), dw1));
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), d11), dw1));
        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), d12), dw1));
        const HVX_Vector dw2 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 64u), zero);
        const uint8_t *tp2 = tp1 + out_g_stride;
        const HVX_VectorPair p2_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp2), sign_80), w8_ld128(tp2 + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair p2_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p2_16));
        const HVX_VectorPair p2_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p2_16));
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_01)), d20), dw2));
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_01)), d21), dw2));
        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_23)), d22), dw2));
        const unsigned off = ct * 32u;
        const HVX_Vector wv = w8_ld128u(w_rms + off);
        const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, w8_ld128(dst0 + off)));
        w8_st128(dst0 + off, y0);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(y0, y0));
        m0 = Q6_Vsf_vfmax_VsfVsf(m0, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(y0, wv), abs_mask));
        if (v1) {
            const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a1, w8_ld128(dst1 + off)));
            w8_st128(dst1 + off, y1);
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(y1, y1));
            m1 = Q6_Vsf_vfmax_VsfVsf(m1, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(y1, wv), abs_mask));
        }
        if (v2) {
            const HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a2, w8_ld128(dst2 + off)));
            w8_st128(dst2 + off, y2);
            s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(y2, y2));
            m2 = Q6_Vsf_vfmax_VsfVsf(m2, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(y2, wv), abs_mask));
        }
    }
    ssq[0] = w8_hsum_sf(s0);
    ssq[1] = v1 ? w8_hsum_sf(s1) : 0.0f;
    ssq[2] = v2 ? w8_hsum_sf(s2) : 0.0f;
    ssq[3] = 0.0f;
    amax[0] = w8_hmax_sf(m0);
    amax[1] = v1 ? w8_hmax_sf(m1) : 0.0f;
    amax[2] = v2 ? w8_hmax_sf(m2) : 0.0f;
    amax[3] = 0.0f;
}

void apx_hmx_w8a8_out_add_rms_pack_range(
    float *out, unsigned out_stride, uint8_t *vtcm,
    const struct apx_hmx_w8a8_plan *p, const float *w_rms, float eps,
    unsigned act_dst_off, unsigned da_dst_off, unsigned lane, unsigned nlanes) {
    if (!nlanes) return;
    const unsigned ng = p->n_groups;
    const unsigned n_rt = p->n_row_tiles_64;
    const unsigned npairs = p->npairs;
    const unsigned tokens = p->tokens;
    const unsigned total = n_rt * 16u;
    const size_t out_g_stride = (size_t)n_rt * npairs * (4u * APX_W8A8_OUT_TILE_BYTES);
    const unsigned da_g_stride = n_rt * 64u;
    const uint8_t *out_vtcm = vtcm + p->out_off;
    const float *old_da = (const float *)(vtcm + p->da_off);
    const float *dw_vtcm = (const float *)(vtcm + p->dw_off);
    uint8_t *new_act = vtcm + act_dst_off;
    float *new_da = (float *)(vtcm + da_dst_off);
    float *lt = (float *)(vtcm + p->wbuf_off[0] + (size_t)lane * 32896u);
    const float inv_n = 1.0f / 2048.0f;
    const float inv127 = 1.0f / 127.0f;

    if (lane < total) {
        const unsigned r0 = (lane >> 4u) * 64u + (lane & 15u) * 4u;
        if (r0 < tokens) {
            const unsigned nh = (r0 + 3u < tokens) ? 4u : ((r0 + 2u < tokens) ? 3u : ((r0 + 1u < tokens) ? 2u : 1u));
            w8_l2fetch(out + (size_t)r0 * out_stride, 2048u * 4u, out_stride * 4u, nh);
        }
    }

    for (unsigned u = lane; u < total; u += nlanes) {
        const unsigned i = u >> 4u;
        const unsigned rg = u & 15u;
        const unsigned r_base = i * 64u + rg * 4u;
        uint8_t *tile_dst = new_act + (size_t)i * 64u * APX_W8A8_ACT_TILE_BYTES + rg * 128u;
        float *da_dst = new_da + r_base;

        if (u + nlanes < total) {
            const unsigned nu = u + nlanes;
            const unsigned nr = (nu >> 4u) * 64u + (nu & 15u) * 4u;
            if (nr < tokens) {
                const unsigned nh = (nr + 3u < tokens) ? 4u : ((nr + 2u < tokens) ? 3u : ((nr + 1u < tokens) ? 2u : 1u));
                w8_l2fetch(out + (size_t)nr * out_stride, 2048u * 4u, out_stride * 4u, nh);
            }
        }

        if (r_base >= tokens) {
            const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            da_dst[0] = 0.0f; da_dst[1] = 0.0f; da_dst[2] = 0.0f; da_dst[3] = 0.0f;
            w8_rms_pack_pass2(out, out_stride, w_rms, tile_dst, z, 0, 0, 0, 0);
            continue;
        }

        const int full_quad = (r_base + 3u < tokens);
        const int v1 = (r_base + 1u < tokens);
        const int v2 = (r_base + 2u < tokens);
        const int v3 = full_quad;
        const uint8_t *ob = out_vtcm + (size_t)i * npairs * (4u * APX_W8A8_OUT_TILE_BYTES) + rg * 128u;
        float *dst0 = out + (size_t)r_base * out_stride;
        float ssq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float amax[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        /* Copy old_da before writing new_da (they alias when ng == 1 and da_dst_off == da_off). */
        if (ng == 1u) {
            const float d0[4] = {old_da[r_base + 0u], old_da[r_base + 1u],
                                 old_da[r_base + 2u], old_da[r_base + 3u]};
            w8_out_add_rms_ng1_pass1(dst0, out_stride, ob, dw_vtcm, d0, w_rms,
                                     lt, full_quad, v1, v2, ssq, amax);
        } else {
            const float *p0 = old_da + r_base;
            const float *p1 = p0 + da_g_stride;
            const float *p2 = p1 + da_g_stride;
            const float d0[4] = {p0[0], p0[1], p0[2], p0[3]};
            const float d1[4] = {p1[0], p1[1], p1[2], p1[3]};
            const float d2[4] = {p2[0], p2[1], p2[2], p2[3]};
            w8_out_add_rms_ng3_pass1(dst0, out_stride, ob, d0, d1, d2, dw_vtcm,
                                     out_g_stride, w_rms, lt, full_quad, v1, v2, ssq, amax);
        }

        if (full_quad && !(amax[0] <= 60000.0f && amax[1] <= 60000.0f &&
                           amax[2] <= 60000.0f && amax[3] <= 60000.0f)) {
            w8_pack_pass1_interleaved(lt, amax);
        }
        da_dst[0] = (amax[0] * w8_rsqrt_f(ssq[0] * inv_n + eps)) * inv127;
        da_dst[1] = v1 ? (amax[1] * w8_rsqrt_f(ssq[1] * inv_n + eps)) * inv127 : 0.0f;
        da_dst[2] = v2 ? (amax[2] * w8_rsqrt_f(ssq[2] * inv_n + eps)) * inv127 : 0.0f;
        da_dst[3] = v3 ? (amax[3] * w8_rsqrt_f(ssq[3] * inv_n + eps)) * inv127 : 0.0f;
        if (full_quad) {
            w8_pack_pass2_interleaved(lt, tile_dst, amax);
        } else {
            w8_rms_pack_pass2(dst0, out_stride, w_rms, tile_dst, amax, 1, v1, v2, v3);
        }
    }
}

/* ---- 4. Chunk-streamed helpers for 257..512-token W8A8 prefill ---- */
void apx_hmx_w8a8_out_chunk_range(
    float *out, unsigned out_stride, const uint8_t *obuf,
    const float *da_vtcm, const float *dw_vtcm,
    const struct apx_hmx_w8a8_plan *p, unsigned pair0, unsigned chunk_np,
    unsigned unit0, unsigned unit1, int add_inplace) {
    const unsigned ng = p->n_groups;
    const unsigned n_rt = p->n_row_tiles_64;
    const unsigned tokens = p->tokens;
    const unsigned total = (tokens + 3u) >> 2u;
    if (unit1 > total) unit1 = total;
    if (unit0 >= unit1 || !chunk_np) return;

    const unsigned ct_cnt = 2u * chunk_np;
    const size_t col_off = (size_t)pair0 * 64u;
    const unsigned out_np = p->out_group_pairs;
    const size_t out_g_stride = (size_t)n_rt * out_np * (4u * APX_W8A8_OUT_TILE_BYTES);
    const unsigned da_g_stride = n_rt * 64u;
    const float *dw_chunk = dw_vtcm + col_off * ng;

    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned i = u >> 4u;
        const unsigned rg = u & 15u;
        const unsigned r_base = u << 2u;
        const int full_quad = (r_base + 3u < tokens);
        const int v1 = (r_base + 1u < tokens);
        const int v2 = (r_base + 2u < tokens);
        float *dst0 = out + (size_t)r_base * out_stride + col_off;
        float *dst1 = dst0 + out_stride;
        float *dst2 = dst1 + out_stride;
        float *dst3 = dst2 + out_stride;
        if (add_inplace && u + 1u < unit1) {
            const unsigned nr = (u + 1u) << 2u;
            const unsigned nh = (nr + 3u < tokens) ? 4u
                : ((nr + 2u < tokens) ? 3u : ((nr + 1u < tokens) ? 2u : 1u));
            w8_l2fetch(out + (size_t)nr * out_stride + col_off,
                       ct_cnt * 128u, out_stride * 4u, nh);
        }
        const uint8_t *ob = obuf + (size_t)i * out_np * (4u * APX_W8A8_OUT_TILE_BYTES) + rg * 128u;
        w8_out_ngm_unit(dst0, dst1, dst2, dst3, 0u, ct_cnt, ob,
                        da_vtcm + r_base, da_g_stride, dw_chunk, ng,
                        out_g_stride, full_quad, v1, v2, add_inplace);
    }
}

static __attribute__((noinline)) void w8_pack_pass2_hf_split(
    const uint8_t *lt_hf0, const uint8_t *lt_hf1, uint8_t *tile_dst, const float amax[4]) {
    const HVX_Vector v_one_u8 = Q6_Vb_vsplat_R(1);
    const HVX_Vector inv0 = w8_splatf(127.0f * w8_rcp_f(amax[0]));
    const HVX_Vector inv1 = w8_splatf(127.0f * w8_rcp_f(amax[1]));
    const HVX_Vector inv2 = w8_splatf(127.0f * w8_rcp_f(amax[2]));
    const HVX_Vector inv3 = w8_splatf(127.0f * w8_rcp_f(amax[3]));
    if (amax[0] >= 0.01f && amax[1] >= 0.01f && amax[2] >= 0.01f && amax[3] >= 0.01f &&
        amax[0] <= 65000.0f && amax[1] <= 65000.0f && amax[2] <= 65000.0f && amax[3] <= 65000.0f) {
        const HVX_Vector zero = Q6_V_vzero();
        const HVX_Vector inv01_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vadd_VsfVsf(inv1, zero), Q6_Vqf32_vadd_VsfVsf(inv0, zero)));
        const HVX_Vector inv23_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vadd_VsfVsf(inv3, zero), Q6_Vqf32_vadd_VsfVsf(inv2, zero)));
        const HVX_Vector v_sign_hf = Q6_Vh_vsplat_R((int)0x8000);
        const HVX_Vector v_half_hf = Q6_Vh_vsplat_R(0x3800);
        const HVX_Vector v_128_h = Q6_Vh_vsplat_R(128);
        for (unsigned h = 0u; h < 2u; ++h) {
            const uint8_t *src = h ? lt_hf1 : lt_hf0;
            uint8_t *dst_base = tile_dst + (size_t)h * 32u * APX_W8A8_ACT_TILE_BYTES;
            for (unsigned kt = 0u; kt < 32u; kt += 2u) {
                const HVX_Vector x01_a = w8_ld128(src + (size_t)kt * 256u);
                const HVX_Vector x23_a = w8_ld128(src + (size_t)kt * 256u + 128u);
                const HVX_Vector x01_b = w8_ld128(src + (size_t)(kt + 1u) * 256u);
                const HVX_Vector x23_b = w8_ld128(src + (size_t)(kt + 1u) * 256u + 128u);
                const HVX_Vector b01_a = Q6_V_vor_VV(Q6_V_vand_VV(x01_a, v_sign_hf), v_half_hf);
                const HVX_Vector b23_a = Q6_V_vor_VV(Q6_V_vand_VV(x23_a, v_sign_hf), v_half_hf);
                const HVX_Vector b01_b = Q6_V_vor_VV(Q6_V_vand_VV(x01_b, v_sign_hf), v_half_hf);
                const HVX_Vector b23_b = Q6_V_vor_VV(Q6_V_vand_VV(x23_b, v_sign_hf), v_half_hf);
                const HVX_Vector p01_a = Q6_Vhf_equals_Vqf16(
                    Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x01_a, inv01_hf), b01_a));
                const HVX_Vector p23_a = Q6_Vhf_equals_Vqf16(
                    Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x23_a, inv23_hf), b23_a));
                const HVX_Vector p01_b = Q6_Vhf_equals_Vqf16(
                    Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x01_b, inv01_hf), b01_b));
                const HVX_Vector p23_b = Q6_Vhf_equals_Vqf16(
                    Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x23_b, inv23_hf), b23_b));
                const HVX_Vector h01_a = Q6_Vh_vadd_VhVh(Q6_Vh_vdeal_Vh(Q6_Vh_equals_Vhf(p01_a)), v_128_h);
                const HVX_Vector h23_a = Q6_Vh_vadd_VhVh(Q6_Vh_vdeal_Vh(Q6_Vh_equals_Vhf(p23_a)), v_128_h);
                const HVX_Vector h01_b = Q6_Vh_vadd_VhVh(Q6_Vh_vdeal_Vh(Q6_Vh_equals_Vhf(p01_b)), v_128_h);
                const HVX_Vector h23_b = Q6_Vh_vadd_VhVh(Q6_Vh_vdeal_Vh(Q6_Vh_equals_Vhf(p23_b)), v_128_h);
                w8_st128(dst_base + (size_t)kt * APX_W8A8_ACT_TILE_BYTES,
                         Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(h23_a, h01_a), v_one_u8));
                w8_st128(dst_base + (size_t)(kt + 1u) * APX_W8A8_ACT_TILE_BYTES,
                         Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(h23_b, h01_b), v_one_u8));
            }
        }
        return;
    }
    const HVX_Vector v_128p5 = w8_splat(0x43008000u);
    for (unsigned h = 0u; h < 2u; ++h) {
        const uint8_t *src = h ? lt_hf1 : lt_hf0;
        uint8_t *dst_base = tile_dst + (size_t)h * 32u * APX_W8A8_ACT_TILE_BYTES;
        for (unsigned kt = 0u; kt < 32u; ++kt) {
            const HVX_VectorPair s01 = Q6_Wsf_vcvt_Vhf(w8_ld128(src + (size_t)kt * 256u));
            const HVX_VectorPair s23 = Q6_Wsf_vcvt_Vhf(w8_ld128(src + (size_t)kt * 256u + 128u));
            const HVX_Vector y0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(s01), inv0), v_128p5)));
            const HVX_Vector y1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(s01), inv1), v_128p5)));
            const HVX_Vector y2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(s23), inv2), v_128p5)));
            const HVX_Vector y3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(s23), inv3), v_128p5)));
            const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
            const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y3, y2);
            w8_st128(dst_base + (size_t)kt * APX_W8A8_ACT_TILE_BYTES,
                     Q6_Vub_vmax_VubVub(Q6_Vub_vpack_VhVh_sat(vh23, vh01), v_one_u8));
        }
    }
}

static __attribute__((noinline)) void w8_out_group_add_rms_ng3_quad(
    float *dst0, unsigned out_stride, const uint8_t *ob_base,
    const float da0[4], const float da1[4], const float da2[4],
    const float *dw_chunk, size_t out_g_stride, const float *w_rms_col,
    unsigned n_ct, int full_quad, int v1, int v2,
    float ssq_out[4], float amax_out[4], int first_group, uint8_t *lt_hf_col) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R((int)0x80);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector abs_mask = w8_splat(0x7fffffffu);
    float *dst1 = dst0 + out_stride;
    float *dst2 = dst1 + out_stride;
    float *dst3 = dst2 + out_stride;
    const int d00 = w8_f32_bits_out(da0[0]), d01 = w8_f32_bits_out(da0[1]);
    const int d02 = w8_f32_bits_out(da0[2]), d03 = w8_f32_bits_out(da0[3]);
    const int d10 = w8_f32_bits_out(da1[0]), d11 = w8_f32_bits_out(da1[1]);
    const int d12 = w8_f32_bits_out(da1[2]), d13 = w8_f32_bits_out(da1[3]);
    const int d20 = w8_f32_bits_out(da2[0]), d21 = w8_f32_bits_out(da2[1]);
    const int d22 = w8_f32_bits_out(da2[2]), d23 = w8_f32_bits_out(da2[3]);

    if (full_quad) {
        HVX_Vector s0 = zero, s1 = zero, s2 = zero, s3 = zero;
        HVX_Vector m0 = zero, m1 = zero, m2 = zero, m3 = zero;
        #pragma clang loop unroll(disable)
        for (unsigned ct = 0u; ct < n_ct; ++ct) {
            const size_t pair_off = (size_t)ct * (2u * APX_W8A8_OUT_TILE_BYTES);
            const float *dw_ct = dw_chunk + (size_t)ct * 3u * 32u;
            const HVX_Vector dw0 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 0u), zero);
            const uint8_t *tp0 = ob_base + pair_off;
            const HVX_VectorPair p0_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp0), sign_80), w8_ld128(tp0 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p0_16));
            const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p0_16));
            HVX_Vector a0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), d00), dw0);
            HVX_Vector a1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), d01), dw0);
            HVX_Vector a2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), d02), dw0);
            HVX_Vector a3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), d03), dw0);
            const HVX_Vector dw1 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 32u), zero);
            const uint8_t *tp1 = tp0 + out_g_stride;
            const HVX_VectorPair p1_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp1), sign_80), w8_ld128(tp1 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p1_16));
            const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p1_16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), d10), dw1));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), d11), dw1));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), d12), dw1));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), d13), dw1));
            const HVX_Vector dw2 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 64u), zero);
            const uint8_t *tp2 = tp1 + out_g_stride;
            const HVX_VectorPair p2_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp2), sign_80), w8_ld128(tp2 + APX_W8A8_OUT_TILE_BYTES), -1);
            const HVX_VectorPair p2_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p2_16));
            const HVX_VectorPair p2_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p2_16));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_01)), d20), dw2));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_01)), d21), dw2));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_23)), d22), dw2));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_23)), d23), dw2));
            const unsigned off = ct * 32u;
            const HVX_Vector wv = w8_ld128u(w_rms_col + off);
            const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, w8_ld128(dst0 + off)));
            const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a1, w8_ld128(dst1 + off)));
            const HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a2, w8_ld128(dst2 + off)));
            const HVX_Vector y3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a3, w8_ld128(dst3 + off)));
            w8_st128(dst0 + off, y0);
            w8_st128(dst1 + off, y1);
            w8_st128(dst2 + off, y2);
            w8_st128(dst3 + off, y3);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(y0, y0));
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(y1, y1));
            s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(y2, y2));
            s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vmpy_VsfVsf(y3, y3));
            const HVX_Vector z0_qf = Q6_Vqf32_vmpy_VsfVsf(y0, wv);
            const HVX_Vector z1_qf = Q6_Vqf32_vmpy_VsfVsf(y1, wv);
            const HVX_Vector z2_qf = Q6_Vqf32_vmpy_VsfVsf(y2, wv);
            const HVX_Vector z3_qf = Q6_Vqf32_vmpy_VsfVsf(y3, wv);
            m0 = Q6_Vsf_vfmax_VsfVsf(m0, Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(z0_qf), abs_mask));
            m1 = Q6_Vsf_vfmax_VsfVsf(m1, Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(z1_qf), abs_mask));
            m2 = Q6_Vsf_vfmax_VsfVsf(m2, Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(z2_qf), abs_mask));
            m3 = Q6_Vsf_vfmax_VsfVsf(m3, Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(z3_qf), abs_mask));
            if (lt_hf_col) {
                w8_st128(lt_hf_col + (size_t)ct * 256u,
                         Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(z1_qf, z0_qf)));
                w8_st128(lt_hf_col + (size_t)ct * 256u + 128u,
                         Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(z3_qf, z2_qf)));
            }
        }
        const float gs0 = w8_hsum_sf(s0), gs1 = w8_hsum_sf(s1), gs2 = w8_hsum_sf(s2), gs3 = w8_hsum_sf(s3);
        const float gm0 = w8_hmax_sf(m0), gm1 = w8_hmax_sf(m1), gm2 = w8_hmax_sf(m2), gm3 = w8_hmax_sf(m3);
        if (first_group) {
            ssq_out[0] = gs0; ssq_out[1] = gs1; ssq_out[2] = gs2; ssq_out[3] = gs3;
            amax_out[0] = gm0; amax_out[1] = gm1; amax_out[2] = gm2; amax_out[3] = gm3;
        } else {
            ssq_out[0] += gs0; ssq_out[1] += gs1; ssq_out[2] += gs2; ssq_out[3] += gs3;
            if (gm0 > amax_out[0]) amax_out[0] = gm0;
            if (gm1 > amax_out[1]) amax_out[1] = gm1;
            if (gm2 > amax_out[2]) amax_out[2] = gm2;
            if (gm3 > amax_out[3]) amax_out[3] = gm3;
        }
        return;
    }

    HVX_Vector s0 = zero, s1 = zero, s2 = zero;
    HVX_Vector m0 = zero, m1 = zero, m2 = zero;
    #pragma clang loop unroll(disable)
    for (unsigned ct = 0u; ct < n_ct; ++ct) {
        const size_t pair_off = (size_t)ct * (2u * APX_W8A8_OUT_TILE_BYTES);
        const float *dw_ct = dw_chunk + (size_t)ct * 3u * 32u;
        const HVX_Vector dw0 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 0u), zero);
        const uint8_t *tp0 = ob_base + pair_off;
        const HVX_VectorPair p0_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp0), sign_80), w8_ld128(tp0 + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p0_16));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p0_16));
        HVX_Vector a0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), d00), dw0);
        HVX_Vector a1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), d01), dw0);
        HVX_Vector a2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), d02), dw0);
        const HVX_Vector dw1 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 32u), zero);
        const uint8_t *tp1 = tp0 + out_g_stride;
        const HVX_VectorPair p1_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp1), sign_80), w8_ld128(tp1 + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p1_16));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p1_16));
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), d10), dw1));
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), d11), dw1));
        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), d12), dw1));
        const HVX_Vector dw2 = Q6_Vqf32_vadd_VsfVsf(w8_ld128(dw_ct + 64u), zero);
        const uint8_t *tp2 = tp1 + out_g_stride;
        const HVX_VectorPair p2_16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(w8_ld128(tp2), sign_80), w8_ld128(tp2 + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair p2_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p2_16));
        const HVX_VectorPair p2_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p2_16));
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_01)), d20), dw2));
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_01)), d21), dw2));
        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_23)), d22), dw2));
        const unsigned off = ct * 32u;
        const HVX_Vector wv = w8_ld128u(w_rms_col + off);
        const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, w8_ld128(dst0 + off)));
        w8_st128(dst0 + off, y0);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(y0, y0));
        m0 = Q6_Vsf_vfmax_VsfVsf(m0, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(y0, wv), abs_mask));
        if (v1) {
            const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a1, w8_ld128(dst1 + off)));
            w8_st128(dst1 + off, y1);
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(y1, y1));
            m1 = Q6_Vsf_vfmax_VsfVsf(m1, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(y1, wv), abs_mask));
        }
        if (v2) {
            const HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a2, w8_ld128(dst2 + off)));
            w8_st128(dst2 + off, y2);
            s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(y2, y2));
            m2 = Q6_Vsf_vfmax_VsfVsf(m2, Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(y2, wv), abs_mask));
        }
    }
    const float gs0 = w8_hsum_sf(s0);
    const float gs1 = v1 ? w8_hsum_sf(s1) : 0.0f;
    const float gs2 = v2 ? w8_hsum_sf(s2) : 0.0f;
    const float gm0 = w8_hmax_sf(m0);
    const float gm1 = v1 ? w8_hmax_sf(m1) : 0.0f;
    const float gm2 = v2 ? w8_hmax_sf(m2) : 0.0f;
    if (first_group) {
        ssq_out[0] = gs0; ssq_out[1] = gs1; ssq_out[2] = gs2; ssq_out[3] = 0.0f;
        amax_out[0] = gm0; amax_out[1] = gm1; amax_out[2] = gm2; amax_out[3] = 0.0f;
    } else {
        ssq_out[0] += gs0; ssq_out[1] += gs1; ssq_out[2] += gs2;
        if (gm0 > amax_out[0]) amax_out[0] = gm0;
        if (gm1 > amax_out[1]) amax_out[1] = gm1;
        if (gm2 > amax_out[2]) amax_out[2] = gm2;
    }
}

void apx_hmx_w8a8_out_group_add_rms_range(
    float *out, unsigned out_stride, uint8_t *vtcm,
    const struct apx_hmx_w8a8_plan *p, const float *w_rms,
    unsigned g_pair0, unsigned g_np, unsigned unit0, unsigned unit1) {
    const unsigned n_rt = p->n_row_tiles_64;
    const unsigned tokens = p->tokens;
    const unsigned total = (tokens + 3u) >> 2u;
    if (unit1 > total) unit1 = total;
    if (unit0 >= unit1 || !g_np) return;
    const unsigned n_ct = 2u * g_np;
    const size_t col_off = (size_t)g_pair0 * 64u;
    const unsigned out_np = p->out_group_pairs;
    const size_t out_g_stride = (size_t)n_rt * out_np * (4u * APX_W8A8_OUT_TILE_BYTES);
    const unsigned da_g_stride = n_rt * 64u;
    const uint8_t *out_vtcm = vtcm + p->out_off;
    const float *old_da = (const float *)(vtcm + p->da_off);
    const float *dw_chunk = (const float *)(vtcm + p->dw_off) + col_off * 3u;
    float *ssq_all = (float *)(vtcm + p->ssq_off);
    float *amax_all = (float *)(vtcm + p->amax_off);
    const float *w_rms_col = w_rms + col_off;
    uint8_t *lt_hf_base = p->lt_hf_off ? (vtcm + p->lt_hf_off) : NULL;
    const int first_group = (g_pair0 == 0u);

    for (unsigned u = unit0; u < unit1; ++u) {
        const unsigned i = u >> 4u;
        const unsigned rg = u & 15u;
        const unsigned r_base = u << 2u;
        const int full_quad = (r_base + 3u < tokens);
        const int v1 = (r_base + 1u < tokens);
        const int v2 = (r_base + 2u < tokens);
        if (u + 1u < unit1) {
            const unsigned nr = (u + 1u) << 2u;
            const unsigned nh = (nr + 3u < tokens) ? 4u
                : ((nr + 2u < tokens) ? 3u : ((nr + 1u < tokens) ? 2u : 1u));
            w8_l2fetch(out + (size_t)nr * out_stride + col_off,
                       n_ct * 128u, out_stride * 4u, nh);
        }
        const uint8_t *ob = out_vtcm + (size_t)i * out_np * (4u * APX_W8A8_OUT_TILE_BYTES) + rg * 128u;
        const float *p0 = old_da + r_base;
        const float *p1 = p0 + da_g_stride;
        const float *p2 = p1 + da_g_stride;
        const float d0[4] = {p0[0], p0[1], p0[2], p0[3]};
        const float d1[4] = {p1[0], p1[1], p1[2], p1[3]};
        const float d2[4] = {p2[0], p2[1], p2[2], p2[3]};
        uint8_t *lt_hf_col = lt_hf_base ? (lt_hf_base + (size_t)u * 16384u + (size_t)g_pair0 * 512u) : NULL;
        w8_out_group_add_rms_ng3_quad(out + (size_t)r_base * out_stride + col_off,
                                      out_stride, ob, d0, d1, d2, dw_chunk,
                                      out_g_stride, w_rms_col, n_ct,
                                      full_quad, v1, v2,
                                      ssq_all + r_base, amax_all + r_base, first_group,
                                      lt_hf_col);
    }
}

void apx_hmx_w8a8_rms_pack_pass2_range(
    const float *x, unsigned x_stride, uint8_t *vtcm,
    const struct apx_hmx_w8a8_plan *p, const float *w_rms, float eps,
    unsigned act_dst_off, unsigned da_dst_off, unsigned lane, unsigned nlanes) {
    if (!nlanes) return;
    const unsigned n_rt = p->n_row_tiles_64;
    const unsigned tokens = p->tokens;
    const unsigned total = n_rt * 16u;
    const float *ssq_all = (const float *)(vtcm + p->ssq_off);
    const float *amax_all = (const float *)(vtcm + p->amax_off);
    const uint8_t *lt_hf_base = p->lt_hf_off ? (vtcm + p->lt_hf_off) : NULL;
    uint8_t *new_act = vtcm + act_dst_off;
    float *new_da = (float *)(vtcm + da_dst_off);
    const float inv_n = 1.0f / 2048.0f;
    const float inv127 = 1.0f / 127.0f;

    if (!lt_hf_base && lane < total) {
        const unsigned r0 = lane << 2u;
        if (r0 < tokens) {
            const unsigned nh = (r0 + 3u < tokens) ? 4u : ((r0 + 2u < tokens) ? 3u : ((r0 + 1u < tokens) ? 2u : 1u));
            w8_l2fetch(x + (size_t)r0 * x_stride, 2048u * 4u, x_stride * 4u, nh);
        }
    }
    for (unsigned u = lane; u < total; u += nlanes) {
        const unsigned i = u >> 4u;
        const unsigned rg = u & 15u;
        const unsigned r_base = u << 2u;
        uint8_t *tile_dst = new_act + (size_t)i * 64u * APX_W8A8_ACT_TILE_BYTES + rg * 128u;
        float *da_dst = new_da + r_base;
        if (!lt_hf_base && u + nlanes < total) {
            const unsigned nr = (u + nlanes) << 2u;
            if (nr < tokens) {
                const unsigned nh = (nr + 3u < tokens) ? 4u : ((nr + 2u < tokens) ? 3u : ((nr + 1u < tokens) ? 2u : 1u));
                w8_l2fetch(x + (size_t)nr * x_stride, 2048u * 4u, x_stride * 4u, nh);
            }
        }
        if (r_base >= tokens) {
            const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            da_dst[0] = 0.0f; da_dst[1] = 0.0f; da_dst[2] = 0.0f; da_dst[3] = 0.0f;
            w8_rms_pack_pass2(x, x_stride, w_rms, tile_dst, z, 0, 0, 0, 0);
            continue;
        }
        const int v1 = (r_base + 1u < tokens);
        const int v2 = (r_base + 2u < tokens);
        const int v3 = (r_base + 3u < tokens);
        const float *ssq = ssq_all + r_base;
        const float *amax = amax_all + r_base;
        da_dst[0] = (amax[0] * w8_rsqrt_f(ssq[0] * inv_n + eps)) * inv127;
        da_dst[1] = v1 ? (amax[1] * w8_rsqrt_f(ssq[1] * inv_n + eps)) * inv127 : 0.0f;
        da_dst[2] = v2 ? (amax[2] * w8_rsqrt_f(ssq[2] * inv_n + eps)) * inv127 : 0.0f;
        da_dst[3] = v3 ? (amax[3] * w8_rsqrt_f(ssq[3] * inv_n + eps)) * inv127 : 0.0f;
        if (lt_hf_base && v3 &&
            amax[0] <= 60000.0f && amax[1] <= 60000.0f &&
            amax[2] <= 60000.0f && amax[3] <= 60000.0f) {
            w8_pack_pass2_hf(lt_hf_base + (size_t)u * 16384u, tile_dst, amax);
        } else {
            w8_rms_pack_pass2(x + (size_t)r_base * x_stride, x_stride, w_rms,
                              tile_dst, amax, 1, v1, v2, v3);
        }
    }
}

static __attribute__((noinline)) void w8_gu_pass1_chunk_quad(
    const uint8_t *gb_base, const uint8_t *ub_base,
    const float *dw_gate, const float *dw_up, const float da_in[4],
    unsigned pair0, unsigned np, uint8_t *lt_dst, float amax[4]) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R((int)0x80);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector max_x_hf = Q6_Vh_vsplat_R((int)0x47c0);      /* 7.75 */
    const HVX_Vector magic_1024_hf = Q6_Vh_vsplat_R((int)0x6400); /* 1024.0 */
    const HVX_Vector one_hf = Q6_Vh_vsplat_R((int)0x3c00);
    const HVX_Vector mask1f_b = Q6_Vb_vsplat_R(0x1f);
    const HVX_Vector sig_lut = w8_ld128(w8_sig_lut32_hf);
    const HVX_Vector slp_lut = w8_ld128(w8_slp_lut32_hf);
    const int da0_b = w8_f32_bits(da_in[0]);
    const int da1_b = w8_f32_bits(da_in[1]);
    const int da2_b = w8_f32_bits(da_in[2]);
    const int da3_b = w8_f32_bits(da_in[3]);
    const int da0_sq_b = w8_f32_bits(da_in[0] * da_in[0]);
    const int da1_sq_b = w8_f32_bits(da_in[1] * da_in[1]);
    const int da2_sq_b = w8_f32_bits(da_in[2] * da_in[2]);
    const int da3_sq_b = w8_f32_bits(da_in[3] * da_in[3]);
    HVX_Vector mx01_hf = zero, mx23_hf = zero;
    const unsigned ct_base = pair0 * 2u;
    const unsigned n_ct = np * 2u;
    size_t p_off = 0u;
    #pragma clang loop unroll(disable)
    for (unsigned kt = 0; kt < n_ct; ++kt, p_off += (2u * APX_W8A8_OUT_TILE_BYTES)) {
        const unsigned ct_loc = ct_base + kt;
        const size_t loff = (size_t)kt * 256u;
        const HVX_Vector dwg_sf = w8_ld128(dw_gate + (size_t)ct_loc * 32u);
        const HVX_Vector dwu_sf = w8_ld128(dw_up + (size_t)ct_loc * 32u);
        const HVX_Vector dwg_qf = Q6_Vqf32_vadd_VsfVsf(dwg_sf, zero);
        const HVX_Vector dw_gu_qf = Q6_Vqf32_vmpy_VsfVsf(dwg_sf, dwu_sf);
        const HVX_VectorPair g16 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(w8_ld128(gb_base + p_off), sign_80),
            w8_ld128(gb_base + p_off + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair u16 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(w8_ld128(ub_base + p_off), sign_80),
            w8_ld128(ub_base + p_off + APX_W8A8_OUT_TILE_BYTES), -1);
        const HVX_VectorPair gp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(g16));
        const HVX_VectorPair gp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(g16));
        const HVX_Vector g0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(gp01)), da0_b), dwg_qf);
        const HVX_Vector g1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(gp01)), da1_b), dwg_qf);
        const HVX_Vector g2_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(gp23)), da2_b), dwg_qf);
        const HVX_Vector g3_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(gp23)), da3_b), dwg_qf);
        HVX_VectorPair gu01_i = Q6_Ww_vmpy_VhVh(Q6_V_lo_W(g16), Q6_V_lo_W(u16));
        gu01_i = Q6_W_vshuff_VVR(Q6_V_hi_W(gu01_i), Q6_V_lo_W(gu01_i), -4);
        HVX_VectorPair gu23_i = Q6_Ww_vmpy_VhVh(Q6_V_hi_W(g16), Q6_V_hi_W(u16));
        gu23_i = Q6_W_vshuff_VVR(Q6_V_hi_W(gu23_i), Q6_V_lo_W(gu23_i), -4);
        const HVX_Vector gu0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(gu01_i)), da0_sq_b), dw_gu_qf);
        const HVX_Vector gu1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(gu01_i)), da1_sq_b), dw_gu_qf);
        const HVX_Vector gu2_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(gu23_i)), da2_sq_b), dw_gu_qf);
        const HVX_Vector gu3_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(gu23_i)), da3_sq_b), dw_gu_qf);
        const HVX_Vector g01_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(g1_qf, g0_qf));
        const HVX_Vector g23_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(g3_qf, g2_qf));
        HVX_Vector sig01_hf, sig23_hf;
        w8_sig_vlut32_pair(g01_hf, g23_hf, zero, max_x_hf, magic_1024_hf, one_hf,
                           mask1f_b, sig_lut, slp_lut, &sig01_hf, &sig23_hf);
        const HVX_VectorPair sig01_qf = Q6_Wqf32_vmpy_VhfVhf(sig01_hf, one_hf);
        const HVX_VectorPair sig23_qf = Q6_Wqf32_vmpy_VhfVhf(sig23_hf, one_hf);
        const HVX_Vector y01_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_Vqf32Vqf32(gu1_qf, Q6_V_hi_W(sig01_qf)),
            Q6_Vqf32_vmpy_Vqf32Vqf32(gu0_qf, Q6_V_lo_W(sig01_qf))));
        const HVX_Vector y23_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_Vqf32Vqf32(gu3_qf, Q6_V_hi_W(sig23_qf)),
            Q6_Vqf32_vmpy_Vqf32Vqf32(gu2_qf, Q6_V_lo_W(sig23_qf))));
        w8_st128(lt_dst + loff, y01_hf);
        w8_st128(lt_dst + loff + 128u, y23_hf);
        mx01_hf = Q6_Vhf_vmax_VhfVhf(mx01_hf, Q6_Vhf_vabs_Vhf(y01_hf));
        mx23_hf = Q6_Vhf_vmax_VhfVhf(mx23_hf, Q6_Vhf_vabs_Vhf(y23_hf));
    }
    const HVX_VectorPair mx01 = Q6_Wsf_vcvt_Vhf(mx01_hf);
    const HVX_VectorPair mx23 = Q6_Wsf_vcvt_Vhf(mx23_hf);
    const float cm0 = w8_hmax_sf(Q6_V_lo_W(mx01));
    const float cm1 = w8_hmax_sf(Q6_V_hi_W(mx01));
    const float cm2 = w8_hmax_sf(Q6_V_lo_W(mx23));
    const float cm3 = w8_hmax_sf(Q6_V_hi_W(mx23));
    if (pair0 == 0u) {
        amax[0] = cm0; amax[1] = cm1; amax[2] = cm2; amax[3] = cm3;
    } else {
        if (cm0 > amax[0]) amax[0] = cm0;
        if (cm1 > amax[1]) amax[1] = cm1;
        if (cm2 > amax[2]) amax[2] = cm2;
        if (cm3 > amax[3]) amax[3] = cm3;
    }
}

void apx_hmx_w8a8_gu_chunk_swiglu_range(
    uint8_t *vtcm, const struct apx_hmx_w8a8_gu_plan *gu,
    const uint8_t *gate_chunk, const uint8_t *up_chunk,
    unsigned pair0, unsigned np, unsigned lane, unsigned nlanes) {
    if (!nlanes || !np) return;
    const unsigned n_rt = gu->base.n_row_tiles_64;
    const unsigned tokens = gu->base.tokens;
    const unsigned out_np = gu->base.out_group_pairs;
    const unsigned total = n_rt * 16u;
    const float *dw_gate = (const float *)(vtcm + gu->dw_gate_off);
    const float *dw_up = (const float *)(vtcm + gu->dw_up_off);
    const float *da_in = (const float *)(vtcm + gu->da_in_off);
    float *amax_all = (float *)(vtcm + gu->amax_off);
    uint8_t *fp16_base = vtcm + gu->glu_fp16_off;
    const int half_mode = (gu->chunk_streamed == 2u);

    for (unsigned u = lane; u < total; u += nlanes) {
        const unsigned i = u >> 4u;
        const unsigned rg = u & 15u;
        const unsigned r_base = i * 64u + rg * 4u;
        if (r_base >= tokens) continue;
        const float da_q[4] = {
            da_in[r_base + 0u],
            (r_base + 1u < tokens) ? da_in[r_base + 1u] : 0.0f,
            (r_base + 2u < tokens) ? da_in[r_base + 2u] : 0.0f,
            (r_base + 3u < tokens) ? da_in[r_base + 3u] : 0.0f,
        };
        const size_t tile_row_off = (size_t)i * out_np * (4u * APX_W8A8_OUT_TILE_BYTES) + rg * 128u;
        uint8_t *lt_dst = half_mode
            ? (fp16_base + (size_t)u * 8192u)
            : (fp16_base + (size_t)u * 16384u + (size_t)pair0 * 512u);
        w8_gu_pass1_chunk_quad(gate_chunk + tile_row_off, up_chunk + tile_row_off,
                               dw_gate, dw_up, da_q, pair0, np,
                               lt_dst, amax_all + (size_t)u * 4u);
    }
}

void apx_hmx_w8a8_gu_half1_swiglu_pack_range(
    uint8_t *vtcm, const struct apx_hmx_w8a8_gu_plan *gu,
    const uint8_t *gate_chunk, const uint8_t *up_chunk,
    unsigned g_down, unsigned pair0, unsigned np,
    unsigned lane, unsigned nlanes) {
    if (!nlanes || !np) return;
    const unsigned n_rt = gu->base.n_row_tiles_64;
    const unsigned tokens = gu->base.tokens;
    const unsigned out_np = gu->base.out_group_pairs;
    const unsigned total = n_rt * 16u;
    const float *dw_gate = (const float *)(vtcm + gu->dw_gate_off);
    const float *dw_up = (const float *)(vtcm + gu->dw_up_off);
    const float *da_in = (const float *)(vtcm + gu->da_in_off);
    uint8_t *act_down = vtcm + gu->act_down_off;
    float *da_down = (float *)(vtcm + gu->da_down_off);
    float *amax_all = (float *)(vtcm + gu->amax_off);
    const uint8_t *fp16_base = vtcm + gu->glu_fp16_off;
    uint8_t *lt_tmp = vtcm + gu->glu_tmp_off + (size_t)lane * 8192u;
    const float inv127 = 1.0f / 127.0f;

    for (unsigned u = lane; u < total; u += nlanes) {
        const unsigned i = u >> 4u;
        const unsigned rg = u & 15u;
        const unsigned r_base = i * 64u + rg * 4u;
        float *da_dst = da_down + (size_t)g_down * (n_rt * 64u) + r_base;
        uint8_t *tile_dst = act_down + ((size_t)i * 192u + (size_t)g_down * 64u) * APX_W8A8_ACT_TILE_BYTES + rg * 128u;
        if (r_base >= tokens) {
            const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            da_dst[0] = 0.0f; da_dst[1] = 0.0f; da_dst[2] = 0.0f; da_dst[3] = 0.0f;
            w8_pack_pass2(NULL, 2048u, tile_dst, z, 0, 0, 0, 0);
            continue;
        }
        const float da_q[4] = {
            da_in[r_base + 0u],
            (r_base + 1u < tokens) ? da_in[r_base + 1u] : 0.0f,
            (r_base + 2u < tokens) ? da_in[r_base + 2u] : 0.0f,
            (r_base + 3u < tokens) ? da_in[r_base + 3u] : 0.0f,
        };
        const size_t tile_row_off = (size_t)i * out_np * (4u * APX_W8A8_OUT_TILE_BYTES) + rg * 128u;
        float *amax = amax_all + (size_t)u * 4u;
        w8_gu_pass1_chunk_quad(gate_chunk + tile_row_off, up_chunk + tile_row_off,
                               dw_gate, dw_up, da_q, pair0, np, lt_tmp, amax);
        da_dst[0] = amax[0] * inv127;
        da_dst[1] = amax[1] * inv127;
        da_dst[2] = amax[2] * inv127;
        da_dst[3] = amax[3] * inv127;
        w8_pack_pass2_hf_split(fp16_base + (size_t)u * 8192u, lt_tmp, tile_dst, amax);
    }
}

void apx_hmx_w8a8_gu_pass2_pack_range(
    uint8_t *vtcm, const struct apx_hmx_w8a8_gu_plan *gu,
    unsigned g_down, unsigned lane, unsigned nlanes) {
    if (!nlanes) return;
    const unsigned n_rt = gu->base.n_row_tiles_64;
    const unsigned tokens = gu->base.tokens;
    const unsigned total = n_rt * 16u;
    uint8_t *act_down = vtcm + gu->act_down_off;
    float *da_down = (float *)(vtcm + gu->da_down_off);
    const float *amax_all = (const float *)(vtcm + gu->amax_off);
    const uint8_t *fp16_base = vtcm + gu->glu_fp16_off;
    const float inv127 = 1.0f / 127.0f;

    for (unsigned u = lane; u < total; u += nlanes) {
        const unsigned i = u >> 4u;
        const unsigned rg = u & 15u;
        const unsigned r_base = i * 64u + rg * 4u;
        float *da_dst = da_down + (size_t)g_down * (n_rt * 64u) + r_base;
        uint8_t *tile_dst = act_down + ((size_t)i * 192u + (size_t)g_down * 64u) * APX_W8A8_ACT_TILE_BYTES + rg * 128u;
        if (r_base >= tokens) {
            const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            da_dst[0] = 0.0f; da_dst[1] = 0.0f; da_dst[2] = 0.0f; da_dst[3] = 0.0f;
            w8_pack_pass2(NULL, 2048u, tile_dst, z, 0, 0, 0, 0);
            continue;
        }
        const float *amax = amax_all + (size_t)u * 4u;
        da_dst[0] = amax[0] * inv127;
        da_dst[1] = amax[1] * inv127;
        da_dst[2] = amax[2] * inv127;
        da_dst[3] = amax[3] * inv127;
        w8_pack_pass2_hf(fp16_base + (size_t)u * 16384u, tile_dst, amax);
    }
}

#endif
