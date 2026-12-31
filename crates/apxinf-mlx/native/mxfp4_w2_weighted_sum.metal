// Fused MXFP4 g32 routed down-projection (4096 -> 768) and weighted sum over top-10 experts.
// Grid: ((768 / 2) * 160, M, 1), threadgroup: (160, 1, 1).
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
constexpr uint K_SG = 5;
constexpr uint K_PER_SG = 2;
constexpr uint R_PER_TG = 2;

const uint tid = thread_position_in_threadgroup.x;
const uint tg_x = threadgroup_position_in_grid.x;
const uint tok = threadgroup_position_in_grid.y;

const uint sg = tid >> 5;
const uint lane = tid & 31;

const uint row_base = tg_x * R_PER_TG;
const device uint4* w4 = (const device uint4*)weight;

float acc[R_PER_TG];
#pragma unroll
for (uint r = 0; r < R_PER_TG; ++r) {
    acc[r] = 0.0f;
}

const size_t idx_tok_base = size_t(tok) * 10;
const uint k_start = sg * K_PER_SG;
const uint k_end = k_start + K_PER_SG;

for (uint k = k_start; k < k_end; ++k) {
    const uint expert = uint(indices[idx_tok_base + k]);
    const float sc = float(scores[idx_tok_base + k]);
    const device uint4* hu4 = (const device uint4*)(h + (idx_tok_base + k) * 4096);
    const size_t exp_row_base = size_t(expert) * 768 + row_base;

    #pragma unroll
    for (uint gi = 0; gi < 4; ++gi) {
        const uint g = lane + gi * 32;
        const uint4 u0 = hu4[g * 4 + 0];
        const uint4 u1 = hu4[g * 4 + 1];
        const uint4 u2 = hu4[g * 4 + 2];
        const uint4 u3 = hu4[g * 4 + 3];

        float4 a0, a1, a2, a3, a4, a5, a6, a7;
        unpack_bf16x8(u0, a0, a1);
        unpack_bf16x8(u1, a2, a3);
        unpack_bf16x8(u2, a4, a5);
        unpack_bf16x8(u3, a6, a7);

        #pragma unroll
        for (uint r = 0; r < R_PER_TG; ++r) {
            const size_t idx = (exp_row_base + r) * 128 + g;
            const uint4 w = w4[idx];
            const float scale = e8m0_to_float(uint(scales[idx]));
            const float dot = dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
            acc[r] = fma((dot * 16384.0f) * scale, sc, acc[r]);
        }
    }
}

threadgroup float sg_partial[K_SG][R_PER_TG];
#pragma unroll
for (uint r = 0; r < R_PER_TG; ++r) {
    float sum_r = simd_sum(acc[r]);
    if (lane == 0) {
        sg_partial[sg][r] = sum_r;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0 && lane < R_PER_TG) {
    float total = 0.0f;
    #pragma unroll
    for (uint s = 0; s < K_SG; ++s) {
        total += sg_partial[s][lane];
    }
    out[size_t(tok) * 768 + row_base + lane] = bfloat(total);
}
