// Shared E8M0 scale decode, MXFP4 32-element dot product, and BF16 unpack helpers.
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
#include <metal_stdlib>
using namespace metal;

inline float e8m0_to_float(uint e) {
    // E8M0: 0 -> 2^-127, 255 -> qNaN, else 2^(e - 127).
    return as_type<float>(e == 0u ? 0x00400000u : (e == 255u ? 0x7fc00000u : (e << 23)));
}

inline void acc8_fp4_f4(uint word, float4 lo, float4 hi, thread float4 &s) {
    uint u0 = word;
    ushort4 h0 = ushort4(
        ushort(((u0 & 0x0007u) << 9) | ((u0 & 0x0008u) << 12)),
        ushort(((u0 & 0x0070u) << 5) | ((u0 & 0x0080u) <<  8)),
        ushort(((u0 & 0x0700u) << 1) | ((u0 & 0x0800u) <<  4)),
        ushort(((u0 & 0x7000u) >> 3) |  (u0 & 0x8000u))
    );
    uint u1 = word >> 16;
    ushort4 h1 = ushort4(
        ushort(((u1 & 0x0007u) << 9) | ((u1 & 0x0008u) << 12)),
        ushort(((u1 & 0x0070u) << 5) | ((u1 & 0x0080u) <<  8)),
        ushort(((u1 & 0x0700u) << 1) | ((u1 & 0x0800u) <<  4)),
        ushort(((u1 & 0x7000u) >> 3) |  (u1 & 0x8000u))
    );
    s = fma(lo, float4(as_type<half4>(h0)), s);
    s = fma(hi, float4(as_type<half4>(h1)), s);
}

inline float dot32_fp4_f4(
    uint4 w,
    float4 a0, float4 a1, float4 a2, float4 a3,
    float4 a4, float4 a5, float4 a6, float4 a7
) {
    float4 s = float4(0.0f);
    acc8_fp4_f4(w.x, a0, a1, s);
    acc8_fp4_f4(w.y, a2, a3, s);
    acc8_fp4_f4(w.z, a4, a5, s);
    acc8_fp4_f4(w.w, a6, a7, s);
    return (s.x + s.y) + (s.z + s.w);
}

inline void unpack_bf16x8(uint4 u, thread float4 &lo, thread float4 &hi) {
    lo = float4(
        as_type<float>(u.x << 16),
        as_type<float>(u.x & 0xFFFF0000u),
        as_type<float>(u.y << 16),
        as_type<float>(u.y & 0xFFFF0000u)
    );
    hi = float4(
        as_type<float>(u.z << 16),
        as_type<float>(u.z & 0xFFFF0000u),
        as_type<float>(u.w << 16),
        as_type<float>(u.w & 0xFFFF0000u)
    );
}
