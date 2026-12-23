// The hyper read's output projection, its sigmoid, and the group mean.
//
// Exact transcription of MLX GEMVKernel<bfloat16_t, BM=8, 1, 1, 32, TM=2, TN=4>
// (default FP contraction) fused with a contract-off BF16 epilogue matching
// MLX's Sigmoid, multiply, and sequential BF16 stream mean `((p0+p1)+p2)+p3 * 0.25`.
//
// `a` [LOWRANK=256] is cooperatively staged into threadgroup memory once per
// threadgroup; each simdgroup computes TM=2 output columns across all GROUPS=4
// streams with coalesced reads of `up` [GROUPS * WIDTH, LOWRANK].
//
// template args: T, GROUPS, WIDTH, LOWRANK, M_TOTAL, M_TILE. inputs: a, up, normed. output: mixed.
    constexpr int HC = 4;
    constexpr int BM = 8;
    constexpr int TM = 2;
    constexpr int TN = 4;
    constexpr int blockN = 32 * TN;

    const uint tg = threadgroup_position_in_grid.x;
    const int row0 = int(threadgroup_position_in_grid.y) * M_TILE;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float act_tg[M_TILE][LOWRANK];
    for (int m = 0; m < M_TILE; ++m) {
        const int mr = min(row0 + m, M_TOTAL - 1);
        const size_t aoff = size_t(mr) * size_t(LOWRANK);
        for (uint i = lid; i < uint(LOWRANK); i += uint(BM * 32)) {
            act_tg[m][i] = float(a[aoff + i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int h_base = (int(tg) * BM + int(sg)) * TM;
    if (h_base >= WIDTH) return;

    float v0[M_TILE][TN], v1[M_TILE][TN];
    const int bn0 = int(lane) * TN;
    const int bn1 = blockN + bn0;
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            v0[m][tn] = act_tg[m][bn0 + tn];
            v1[m][tn] = act_tg[m][bn1 + tn];
        }
    }

    bfloat16_t up_vals[M_TILE][HC][TM];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const device T* mp = up + (size_t(s) * size_t(WIDTH) + size_t(h_base)) * size_t(LOWRANK);
        float res[M_TILE][TM];
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) res[m][tm] = 0.0f;
        }
        T inter[TN];

        int mat_offset = 0;
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tn] = mp[mat_offset + bn0 + tn];
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) res[m][tm] += float(inter[tn]) * v0[m][tn];
            }
            mat_offset += LOWRANK;
        }
        mat_offset = 0;
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tn] = mp[mat_offset + bn1 + tn];
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) res[m][tm] += float(inter[tn]) * v1[m][tn];
            }
            mat_offset += LOWRANK;
        }
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    res[m][tm] += simd_shuffle_down(res[m][tm], sn);
                }
                if (lane == 0u) {
                    up_vals[m][s][tm] = bfloat16_t(res[m][tm]);
                }
            }
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            const int mr = row0 + m;
            if (mr >= M_TOTAL) continue;
            const size_t nbase = size_t(mr) * size_t(HC * WIDTH);
            const size_t obase = size_t(mr) * size_t(WIDTH);
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const int h = h_base + tm;
                mixed[obase + size_t(h)] = static_cast<T>(apxinf_hc_exact_stream_mean_bf16(
                    up_vals[m][0][tm], up_vals[m][1][tm], up_vals[m][2][tm], up_vals[m][3][tm],
                    bfloat16_t(normed[nbase + 0 * WIDTH + h]),
                    bfloat16_t(normed[nbase + 1 * WIDTH + h]),
                    bfloat16_t(normed[nbase + 2 * WIDTH + h]),
                    bfloat16_t(normed[nbase + 3 * WIDTH + h])
                ));
            }
        }
    }
