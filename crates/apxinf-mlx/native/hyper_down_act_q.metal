// Quantized-weight variant of the hyper read's down + inject GEMV and activations.
//
// Preserves the exact lane->element mapping, simd_shuffle_down reduction order,
// FP32 accumulation, and contract-off BF16 epilogue of `hyper_down_act.metal`,
// replacing BF16 weight fetches with packed affine (4-bit or 8-bit) reads over
// the concatenated `[down; inject]` matrix (`OUT_N = DOWN_ROWS + GROUPS` or `DOWN_ROWS`).
//
// template args: GROUPS (int), DOWN_ROWS (int), OUT_N (int), BITS_Q (int), GS_Q (int).
// inputs: normed, w_q, w_s, w_b. outputs: a, gate.
    constexpr int BN = 8;
    constexpr int SN = 32;
    constexpr int TN = 4;
    constexpr int TM = 4;
    constexpr int IN_K = 8192;
    constexpr int blockN = BN * SN * TN;
    constexpr int NPER = 32 / BITS_Q;
    constexpr uint MASK = (BITS_Q == 8) ? 0xFFu : 0xFu;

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
    float inter[TN];
    float v_coeff[TN];

    int bn = (int(sg_phys) * 32 + int(lane)) * TN;
    for (int iter = 0; iter < IN_K / blockN; ++iter) {
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) v_coeff[tn] = float(normed[bn + tn]);
        int mat_offset = 0;
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int e0 = bn + mat_offset;
            const uint word = mq[e0 / NPER];
            const int g = e0 / GS_Q;
            const float sc = float(ms[g]);
            const float bi = float(mb[g]);
            const uint j0 = uint(e0) - uint(e0 / NPER) * NPER;
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                inter[tn] = apxinf_hc_deq(word, j0 + uint(tn), uint(BITS_Q), MASK, sc, bi);
            }
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) result[tm] += inter[tn] * v_coeff[tn];
            mat_offset += IN_K;
        }
        bn += blockN;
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
