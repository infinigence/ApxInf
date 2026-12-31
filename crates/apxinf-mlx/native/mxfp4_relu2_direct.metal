// Direct BF16-load MXFP4 g32 routed up-projection (768 -> 4096) with clamped ReLU2
// for a single decode token shared across 10 routed expert slots.
// Each 8-lane team visits groups rlane, rlane+8, rlane+16 and computes 2 output rows.
// Grid: ((4096 / 32) * 128, 10, 1), threadgroup: (128, 1, 1).
// Adapted from EngineTailor (MIT) and jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
const uint tid = thread_position_in_threadgroup.x;
const uint rlane = tid & 7;
const uint slot = threadgroup_position_in_grid.y;
const uint row_base = threadgroup_position_in_grid.x * 32 + (tid >> 3) * 2;
const size_t exp_row_base = size_t(indices[slot]) * 4096 + row_base;
const device uint4* w4 = (const device uint4*)weight;
const device bfloat4* x4 = (const device bfloat4*)x;

constexpr uint R_PER_LG = 2;
float acc[R_PER_LG] = {0.0f, 0.0f};
#pragma unroll
for (uint gi = 0; gi < 3; ++gi) {
    const uint g = rlane + gi * 8;
    const device bfloat4* xg = x4 + g * 8;
    float4 a0 = float4(xg[0]);
    float4 a1 = float4(xg[1]);
    float4 a2 = float4(xg[2]);
    float4 a3 = float4(xg[3]);
    float4 a4 = float4(xg[4]);
    float4 a5 = float4(xg[5]);
    float4 a6 = float4(xg[6]);
    float4 a7 = float4(xg[7]);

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
