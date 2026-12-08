// Quantized-weight variant of the hyper read's up projection, sigmoid, and stream mean.
//
// Preserves the exact traversal, FP32 accumulation, and contract-off BF16 epilogue of
// `hyper_up_mix.metal`, reading packed affine (4-bit or 8-bit) `up` weights `[GROUPS*WIDTH, LOWRANK]`.
//
// template args: GROUPS, WIDTH, LOWRANK, BITS_Q, GS_Q.
// inputs: a, w_q, w_s, w_b, normed. output: mixed.
    constexpr int HC = 4;
    constexpr int BM = 8;
    constexpr int TM = 2;
    constexpr int TN = 4;
    constexpr int blockN = 32 * TN;
    constexpr int NPER = 32 / BITS_Q;
    constexpr uint MASK = (BITS_Q == 8) ? 0xFFu : 0xFu;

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

    float v0[TN], v1[TN];
    const int bn0 = int(lane) * TN;
    const int bn1 = blockN + bn0;
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        v0[tn] = act_tg[bn0 + tn];
        v1[tn] = act_tg[bn1 + tn];
    }

    bfloat16_t up_vals[HC][TM];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const size_t row = size_t(s) * size_t(WIDTH) + size_t(h_base);
        const device uint* mq = w_q + row * size_t(LOWRANK / NPER);
        const device bfloat16_t* ms = w_s + row * size_t(LOWRANK / GS_Q);
        const device bfloat16_t* mb = w_b + row * size_t(LOWRANK / GS_Q);
        float res[TM] = {0.0f};
        float inter[TN];

        int mat_offset = 0;
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int e0 = bn0 + mat_offset;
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
            for (int tn = 0; tn < TN; ++tn) res[tm] += inter[tn] * v0[tn];
            mat_offset += LOWRANK;
        }
        mat_offset = 0;
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int e0 = bn1 + mat_offset;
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
            for (int tn = 0; tn < TN; ++tn) res[tm] += inter[tn] * v1[tn];
            mat_offset += LOWRANK;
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
