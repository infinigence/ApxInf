// Quantized-weight variant of the hyper read's down + inject GEMV and activations.
//
// For 4-bit weights (`BITS_Q == 4`), uses coalesced 1-uint-per-lane loads (`TN = 8`,
// 4 iterations across `IN_K = 8192`) with hoisted `sum_x` and vectorized `bfloat4`
// activation loads, eliminating duplicate word reads and per-element bias multiplies.
// For 8-bit weights (`BITS_Q == 8`), `TN = 4` already reads 1 full uint per lane.
//
// template args: GROUPS (int), DOWN_ROWS (int), OUT_N (int), BITS_Q (int), GS_Q (int).
// inputs: normed, w_q, w_s, w_b. outputs: a, gate.
    constexpr int BN = 8;
    constexpr int SN = 32;
    constexpr int TM = 4;
    constexpr int IN_K = 8192;
    constexpr int NPER = 32 / BITS_Q;
    constexpr int TN = NPER; // 8 for 4-bit, 4 for 8-bit: always 1 coalesced uint per lane.
    constexpr int blockN = BN * SN * TN;

    const uint tg = threadgroup_position_in_grid.x;
    const uint sg_phys = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float tgp_results[BN * TM];

    int out_row = int(tg) * TM;
    if (out_row >= OUT_N) return;
    out_row = (out_row + TM <= OUT_N) ? out_row : (OUT_N - TM);

    const device uint* mq = w_q + size_t(out_row) * size_t(IN_K / NPER);
    const device bfloat16_t* ms = w_s + size_t(out_row) * size_t(IN_K / GS_Q);
    const device bfloat16_t* mb = w_b + size_t(out_row) * size_t(IN_K / GS_Q);

    float result[TM] = {0.0f};
    const int tid_flat = int(sg_phys) * 32 + int(lane);

    if constexpr (BITS_Q == 4) {
        int bn = tid_flat * 8;
        int w_col = tid_flat;
        for (int iter = 0; iter < IN_K / blockN; ++iter) {
            const bfloat4 x0 = *reinterpret_cast<const device bfloat4*>(normed + bn);
            const bfloat4 x1 = *reinterpret_cast<const device bfloat4*>(normed + bn + 4);
            const float v0 = float(x0[0]), v1 = float(x0[1]), v2 = float(x0[2]), v3 = float(x0[3]);
            const float v4 = float(x1[0]), v5 = float(x1[1]), v6 = float(x1[2]), v7 = float(x1[3]);
            const float sum_x = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
            const int g = bn / GS_Q;
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const uint word = mq[size_t(tm) * size_t(IN_K / 8) + size_t(w_col)];
                const size_t goff = size_t(tm) * size_t(IN_K / GS_Q) + size_t(g);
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
                result[tm] += sc * dq + bi * sum_x;
            }
            bn += blockN;
            w_col += BN * SN;
        }
    } else {
        int bn = tid_flat * 4;
        int w_col = tid_flat;
        for (int iter = 0; iter < IN_K / blockN; ++iter) {
            const bfloat4 x0 = *reinterpret_cast<const device bfloat4*>(normed + bn);
            const float v0 = float(x0[0]), v1 = float(x0[1]), v2 = float(x0[2]), v3 = float(x0[3]);
            const float sum_x = (v0 + v1) + (v2 + v3);
            const int g = bn / GS_Q;
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const uint word = mq[size_t(tm) * size_t(IN_K / 4) + size_t(w_col)];
                const size_t goff = size_t(tm) * size_t(IN_K / GS_Q) + size_t(g);
                const float sc = float(ms[goff]);
                const float bi = float(mb[goff]);
                float dq = float(word & 0xFFu) * v0;
                dq += float((word >> 8) & 0xFFu) * v1;
                dq += float((word >> 16) & 0xFFu) * v2;
                dq += float((word >> 24) & 0xFFu) * v3;
                result[tm] += sc * dq + bi * sum_x;
            }
            bn += blockN;
            w_col += BN * SN;
        }
    }

#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
        for (ushort sn = 16; sn >= 1; sn >>= 1) result[tm] += simd_shuffle_down(result[tm], sn);
    }
    if (lane == 0u) {
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) tgp_results[sg_phys * TM + tm] = result[tm];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_phys == 0u && lane == 0u) {
#pragma unroll
        for (int sgn = 1; sgn < BN; ++sgn) {
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) result[tm] += tgp_results[sgn * TM + tm];
        }
        const bfloat16_t groups_bf16 = bfloat16_t(float(GROUPS));
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int r = out_row + tm;
            const bfloat16_t v = bfloat16_t(result[tm]);
            if (r < DOWN_ROWS) {
                a[r] = apxinf_hc_exact_silu_div_bf16(v, groups_bf16);
            } else {
                gate[r - DOWN_ROWS] = apxinf_hc_exact_inj_div_bf16(v, groups_bf16);
            }
        }
    }
