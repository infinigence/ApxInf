// The hyper read's two input-side projections and their activations.
//
// Exact transcription of MLX GEMVKernel<bfloat16_t, 1, 8, 1, 32, TM=4, TN=4>
// (BN=8 simdgroups, SN=32 lanes, TN=4, blockN=1024, default FP contraction)
// fused with a contract-off BF16 epilogue matching MLX's Sigmoid, SiLU and
// scaling primitives:
//   rows 0..DOWN_ROWS-1         -> a[r] = silu(v / GROUPS)
//   rows DOWN_ROWS..OUT_N-1     -> gate[r - DOWN_ROWS] = 2 * sigmoid(v / GROUPS)
//
// `down` [DOWN_ROWS, 8192] and `inject` [GROUPS, 8192] are read directly from
// their separate weight buffers without concatenation (DOWN_ROWS is divisible
// by TM=4, so no threadgroup straddles the boundary).
//
// template args: T (dtype), GROUPS (int), DOWN_ROWS (int), OUT_N (int), M_TOTAL (int), M_TILE (int).
// inputs: normed, down, inject. outputs: a, gate.
    constexpr int BN = 8;
    constexpr int SN = 32;
    constexpr int TN = 4;
    constexpr int TM = 4;
    constexpr int IN_K = 8192;
    constexpr int blockN = BN * SN * TN;

    const uint tg = threadgroup_position_in_grid.x;
    const int row0 = int(threadgroup_position_in_grid.y) * M_TILE;
    const uint sg_phys = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float tgp_results[M_TILE][BN * TM];

    int out_row = int(tg) * TM;
    if (out_row >= OUT_N) return;
    out_row = (out_row + TM <= OUT_N) ? out_row : (OUT_N - TM);

    const device T* mp = (out_row < DOWN_ROWS)
        ? (down + size_t(out_row) * IN_K)
        : (inject + size_t(out_row - DOWN_ROWS) * IN_K);

    float result[M_TILE][TM];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) result[m][tm] = 0.0f;
    }
    T inter[TN];
    float v_coeff[M_TILE][TN];

    int bn = (int(sg_phys) * 32 + int(lane)) * TN;
    for (int iter = 0; iter < IN_K / blockN; ++iter) {
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            const int mr = min(row0 + m, M_TOTAL - 1);
            const size_t xoff = size_t(mr) * IN_K + size_t(bn);
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) v_coeff[m][tn] = float(normed[xoff + tn]);
        }
        int mat_offset = 0;
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tn] = mp[mat_offset + bn + tn];
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) result[m][tm] += float(inter[tn]) * v_coeff[m][tn];
            }
            mat_offset += IN_K;
        }
        bn += blockN;
    }

#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
            for (ushort sn = 16; sn >= 1; sn >>= 1) result[m][tm] += simd_shuffle_down(result[m][tm], sn);
        }
        if (lane == 0u) {
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) tgp_results[m][sg_phys * TM + tm] = result[m][tm];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_phys == 0u && lane == 0u) {
        const bfloat16_t groups_bf16 = bfloat16_t(float(GROUPS));
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            const int mr = row0 + m;
            if (mr >= M_TOTAL) continue;
#pragma unroll
            for (int sgn = 1; sgn < BN; ++sgn) {
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) result[m][tm] += tgp_results[m][sgn * TM + tm];
            }
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const int r = out_row + tm;
                const bfloat16_t v = bfloat16_t(result[m][tm]);
                if (r < DOWN_ROWS) {
                    a[size_t(mr) * size_t(DOWN_ROWS) + size_t(r)] =
                        static_cast<T>(apxinf_hc_exact_silu_div_bf16(v, groups_bf16));
                } else {
                    gate[size_t(mr) * size_t(GROUPS) + size_t(r - DOWN_ROWS)] =
                        static_cast<T>(apxinf_hc_exact_inj_div_bf16(v, groups_bf16));
                }
            }
        }
    }
