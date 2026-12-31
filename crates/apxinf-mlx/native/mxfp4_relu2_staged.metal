// Threadgroup-staged MXFP4 g32 routed up-projection (768 -> 4096) with clamped ReLU2.
// Grid: ((4096 / 32) * 128, M * 10, 1), threadgroup: (128, 1, 1).
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
constexpr uint NUM_SG = 4;
constexpr uint R_PER_LG = 2;
constexpr uint TGS = NUM_SG * 32;
constexpr uint ROWS_PER_TG = NUM_SG * 4 * R_PER_LG;

const uint tid = thread_position_in_threadgroup.x;
const uint tg_x = threadgroup_position_in_grid.x;
const uint slot = threadgroup_position_in_grid.y;

const uint sg = tid >> 5;
const uint lane = tid & 31;
const uint lg = lane >> 3;
const uint rlane = lane & 7;

const uint tok = slot / 10;
const uint expert = uint(indices[slot]);

threadgroup float4 x_sh[24][9];
const device bfloat4* x4 = (const device bfloat4*)(x + size_t(tok) * 768);
for (uint idx4 = tid; idx4 < 192; idx4 += TGS) {
    x_sh[idx4 >> 3][idx4 & 7] = float4(x4[idx4]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint row_base = tg_x * ROWS_PER_TG + (sg * 4 + lg) * R_PER_LG;
const size_t exp_row_base = size_t(expert) * 4096 + row_base;
const device uint4* w4 = (const device uint4*)weight;

float acc[R_PER_LG];
#pragma unroll
for (uint r = 0; r < R_PER_LG; ++r) {
    acc[r] = 0.0f;
}

#pragma unroll
for (uint gi = 0; gi < 3; ++gi) {
    const uint g = rlane + gi * 8;
    float4 a0 = x_sh[g][0];
    float4 a1 = x_sh[g][1];
    float4 a2 = x_sh[g][2];
    float4 a3 = x_sh[g][3];
    float4 a4 = x_sh[g][4];
    float4 a5 = x_sh[g][5];
    float4 a6 = x_sh[g][6];
    float4 a7 = x_sh[g][7];

    #pragma unroll
    for (uint r = 0; r < R_PER_LG; ++r) {
        const size_t idx = (exp_row_base + r) * 24 + g;
        const uint4 w = w4[idx];
        const float scale = e8m0_to_float(uint(scales[idx]));
        const float dot = dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
        acc[r] = fma(dot * 16384.0f, scale, acc[r]);
    }
}

const float lim = limit[0];
const float inv_lim = 1.0f / lim;
const size_t out_base = size_t(slot) * 4096 + row_base;

#pragma unroll
for (uint r = 0; r < R_PER_LG; ++r) {
    float v = acc[r];
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    if (rlane == 0) {
        // Both the projection and tanh clamp round to bfloat before the square.
        float z = float(bfloat(v));
        if (z > 0.0f) {
            z = float(bfloat(lim * tanh(z * inv_lim)));
            out[out_base + r] = bfloat(z * z);
        } else {
            out[out_base + r] = bfloat(0.0f);
        }
    }
}
