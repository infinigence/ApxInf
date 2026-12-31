// Multi-row (2..10) affine 8-bit g64 projection with BF16 scales/biases and FP32 accumulation.
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
constexpr uint R = 2;
constexpr uint P_END = K / 8;
constexpr uint N_GRP = K / 64;
constexpr uint X_F4 = K / 4;
const uint tid = thread_position_in_grid.x;
const uint lane = tid & 31u;
const uint base = (tid >> 5) * R;
const uint vocab = uint(weight_shape[0]);
if (base >= vocab) return;

const device uint2 *packed = (const device uint2 *)weight;
const device float4 *x4 = (const device float4 *)x;

float acc[R][M] = {};

for (uint p = lane; p < P_END; p += 32) {
    const uint g = p >> 3;
    float4 d0[R], d1[R];
    float sc[R], bi[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        size_t row = size_t(base + r);
        uint2 u = packed[row * P_END + p];
        d0[r] = float4(as_type<uchar4>(u.x));
        d1[r] = float4(as_type<uchar4>(u.y));
        size_t sb = row * N_GRP + g;
        sc[r] = float(scales[sb]);
        bi[r] = float(biases[sb]);
    }
    #pragma unroll
    for (uint m = 0; m < M; ++m) {
        uint xm = m * X_F4 + p * 2;
        float4 a0 = x4[xm];
        float4 a1 = x4[xm + 1];
        float4 s = a0 + a1;
        float sx = (s.x + s.y) + (s.z + s.w);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            float dp = dot(a0, d0[r]) + dot(a1, d1[r]);
            acc[r][m] = fma(sc[r], dp, fma(bi[r], sx, acc[r][m]));
        }
    }
}

#pragma unroll
for (uint r = 0; r < R; ++r) {
    #pragma unroll
    for (uint m = 0; m < M; ++m) {
        float val = simd_sum(acc[r][m]);
        if (lane == 0) out[size_t(m) * vocab + base + r] = val;
    }
}
