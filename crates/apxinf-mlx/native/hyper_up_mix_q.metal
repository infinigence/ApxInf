// Quantized-weight variant of the hyper read's up projection, sigmoid, and stream mean.
//
// For 4-bit weights (`BITS_Q == 4`), uses a single-pass coalesced `TN = 8` traversal
// (`32 * 8 = 256 = LOWRANK`), reading 1 coalesced `uint` per lane per row with
// hoisted `sum_v` across all 4 streams and `TM = 2` columns.
//
// template args: GROUPS, WIDTH, LOWRANK, BITS_Q, GS_Q.
// inputs: a, w_q, w_s, w_b, normed. output: mixed.
    constexpr int HC = 4;
    constexpr int BM = 8;
    constexpr int TM = 2;
    constexpr int NPER = 32 / BITS_Q;

    const uint tg = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float act_tg[LOWRANK];
    for (uint i = lid; i < uint(LOWRANK); i += uint(BM * 32)) {
        act_tg[i] = float(a[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int h_base = (int(tg) * BM + int(sg)) * TM;
    if (h_base >= WIDTH) return;

    bfloat16_t up_vals[HC][TM];

    if constexpr (BITS_Q == 4) {
        const int bn = int(lane) * 8;
        const float v0 = act_tg[bn + 0], v1 = act_tg[bn + 1], v2 = act_tg[bn + 2], v3 = act_tg[bn + 3];
        const float v4 = act_tg[bn + 4], v5 = act_tg[bn + 5], v6 = act_tg[bn + 6], v7 = act_tg[bn + 7];
        const float sum_v = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
        const int g = bn / GS_Q;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const size_t row = size_t(s) * size_t(WIDTH) + size_t(h_base);
            const device uint* mq = w_q + row * size_t(LOWRANK / 8);
            const device bfloat16_t* ms = w_s + row * size_t(LOWRANK / GS_Q);
            const device bfloat16_t* mb = w_b + row * size_t(LOWRANK / GS_Q);
            float res[TM];
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const uint word = mq[size_t(tm) * size_t(LOWRANK / 8) + size_t(lane)];
                const size_t goff = size_t(tm) * size_t(LOWRANK / GS_Q) + size_t(g);
                const float sc = float(ms[goff]);
                const float bi = float(mb[goff]);
                float dq = float(word & 0xFu) * v0;
                dq += float((word >> 4) & 0xFu) * v1;
                dq += float((word >> 8) & 0xFu) * v2;
                dq += float((word >> 12) & 0xFu) * v3;
                dq += float((word >> 16) & 0xFu) * v4;
                dq += float((word >> 20) & 0xFu) * v5;
                dq += float((word >> 24) & 0xFu) * v6;
                dq += float((word >> 28) & 0xFu) * v7;
                res[tm] = sc * dq + bi * sum_v;
            }
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    res[tm] += simd_shuffle_down(res[tm], sn);
                }
                if (lane == 0u) {
                    up_vals[s][tm] = bfloat16_t(res[tm]);
                }
            }
        }
    } else {
        constexpr int TN = 4;
        constexpr int blockN = 32 * TN;
        const int bn0 = int(lane) * TN;
        const int bn1 = blockN + bn0;
        const float v00 = act_tg[bn0 + 0], v01 = act_tg[bn0 + 1], v02 = act_tg[bn0 + 2], v03 = act_tg[bn0 + 3];
        const float v10 = act_tg[bn1 + 0], v11 = act_tg[bn1 + 1], v12 = act_tg[bn1 + 2], v13 = act_tg[bn1 + 3];
        const float sum_v0 = (v00 + v01) + (v02 + v03);
        const float sum_v1 = (v10 + v11) + (v12 + v13);
        const int g0 = bn0 / GS_Q;
        const int g1 = bn1 / GS_Q;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const size_t row = size_t(s) * size_t(WIDTH) + size_t(h_base);
            const device uint* mq = w_q + row * size_t(LOWRANK / 4);
            const device bfloat16_t* ms = w_s + row * size_t(LOWRANK / GS_Q);
            const device bfloat16_t* mb = w_b + row * size_t(LOWRANK / GS_Q);
            float res[TM] = {0.0f};
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const uint w0 = mq[size_t(tm) * size_t(LOWRANK / 4) + size_t(lane)];
                const size_t go0 = size_t(tm) * size_t(LOWRANK / GS_Q) + size_t(g0);
                float dq0 = float(w0 & 0xFFu) * v00 + float((w0 >> 8) & 0xFFu) * v01
                          + float((w0 >> 16) & 0xFFu) * v02 + float((w0 >> 24) & 0xFFu) * v03;
                res[tm] += float(ms[go0]) * dq0 + float(mb[go0]) * sum_v0;

                const uint w1 = mq[size_t(tm) * size_t(LOWRANK / 4) + size_t(32 + lane)];
                const size_t go1 = size_t(tm) * size_t(LOWRANK / GS_Q) + size_t(g1);
                float dq1 = float(w1 & 0xFFu) * v10 + float((w1 >> 8) & 0xFFu) * v11
                          + float((w1 >> 16) & 0xFFu) * v12 + float((w1 >> 24) & 0xFFu) * v13;
                res[tm] += float(ms[go1]) * dq1 + float(mb[go1]) * sum_v1;
            }
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    res[tm] += simd_shuffle_down(res[tm], sn);
                }
                if (lane == 0u) {
                    up_vals[s][tm] = bfloat16_t(res[tm]);
                }
            }
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int h = h_base + tm;
            mixed[h] = apxinf_hc_exact_stream_mean_bf16(
                up_vals[0][tm], up_vals[1][tm], up_vals[2][tm], up_vals[3][tm],
                bfloat16_t(normed[0 * WIDTH + h]),
                bfloat16_t(normed[1 * WIDTH + h]),
                bfloat16_t(normed[2 * WIDTH + h]),
                bfloat16_t(normed[3 * WIDTH + h])
            );
        }
    }
