// Single-row affine 8-bit g64 projection with BF16 scales/biases and FP32 accumulation.
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
constexpr uint R = 2;
constexpr uint P_END = K / 16;
constexpr uint N_GRP = K / 64;
const uint tid = thread_position_in_grid.x;
const uint lane = tid & 31u;
const uint base = (tid >> 5) * R;
const uint vocab = uint(weight_shape[0]);
if (base >= vocab) return;

const device uint4 *packed4 = (const device uint4 *)weight;
const device float4 *x4 = (const device float4 *)x;

float acc[R] = {};

for (uint p = lane; p < P_END; p += 32) {
    const uint g = p >> 2;
    uint xm = p * 4;
    float4 a0 = x4[xm + 0];
    float4 a1 = x4[xm + 1];
    float4 a2 = x4[xm + 2];
    float4 a3 = x4[xm + 3];
    float4 s = (a0 + a1) + (a2 + a3);
    float sx = (s.x + s.y) + (s.z + s.w);

    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        size_t row = size_t(base + r);
        uint4 u = packed4[row * P_END + p];
        float4 d0 = float4(as_type<uchar4>(u.x));
        float4 d1 = float4(as_type<uchar4>(u.y));
        float4 d2 = float4(as_type<uchar4>(u.z));
        float4 d3 = float4(as_type<uchar4>(u.w));
        float dp = (dot(a0, d0) + dot(a1, d1)) + (dot(a2, d2) + dot(a3, d3));
        size_t sb = row * N_GRP + g;
        acc[r] = fma(float(scales[sb]), dp, fma(float(biases[sb]), sx, acc[r]));
    }
}

#pragma unroll
for (uint r = 0; r < R; ++r) {
    float val = simd_sum(acc[r]);
    if (lane == 0) out[base + r] = val;
}
