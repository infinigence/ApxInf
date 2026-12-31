// Helpers for row-paired 8-lane Gated DeltaProduct recurrence.
// Adapted from EngineTailor (MIT), jundot/omlx 0.8.8 (Apache-2.0),
// qhy991/metalinfer (Apache-2.0), and MLX-VLM 0.7.4 (MIT); see NOTICE.
template <typename T>
inline T gdp_sum8(T x) {
    x += simd_shuffle_xor(x, 4);
    x += simd_shuffle_xor(x, 2);
    x += simd_shuffle_xor(x, 1);
    return x;
}

inline uint gdp_column(uint lane, uint i) {
    return 4 * lane + 32 * (i / 4) + i % 4;
}

inline float gdp_inv_norm(const thread float* x) {
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 16; i += 4) {
        const float a = x[i], b = x[i + 1], c = x[i + 2], d = x[i + 3];
        sq = fma(a, a, fma(b, b, fma(c, c, fma(d, d, sq))));
    }
    return rsqrt(gdp_sum8(sq) + 1e-6f);
}
