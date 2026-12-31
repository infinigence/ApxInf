// Row-paired 3-rank cached Gated DeltaProduct recurrence (B=1, T=1, DK=128, DV=64).
// Each 8-lane team holds two adjacent value rows in float2 and shares Q/K normalization.
// Grid: (32, 8, HV), threadgroup: (32, 1, 1).
// Adapted from EngineTailor (MIT), jundot/omlx 0.8.8 (Apache-2.0),
// qhy991/metalinfer (Apache-2.0), and MLX-VLM 0.7.4 (MIT); see NOTICE.
const uint tid = thread_position_in_threadgroup.x;
const uint lane = tid & 7;
const uint head = threadgroup_position_in_grid.z;
const uint row = 8 * threadgroup_position_in_grid.y + 2 * (tid >> 3);
const uint y_base = head * 64 + row;
const uint state_base = y_base * 128;

float2 s[16];
const float decay = g[head];
#pragma unroll
for (uint i = 0; i < 16; ++i) {
    const uint off = state_base + gdp_column(lane, i);
    s[i] = float2(state_in[off], state_in[off + 128]) * decay;
}

for (uint m = 0; m < 3; ++m) {
    const uint rank = head * 3 + m;
    float key[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        key[i] = float(k[rank * 128 + gdp_column(lane, i)]);
    }
    const float inv = gdp_inv_norm(key);
    float2 pred = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        key[i] *= inv;
        pred = fma(s[i], float2(key[i]), pred);
    }
    pred = gdp_sum8(pred);
    const uint off = rank * 64 + row;
    const float2 value = float2(float(v[off]), float(v[off + 1]));
    const float2 delta = beta[rank] * (value - pred);
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        s[i] = fma(delta, float2(key[i]), s[i]);
    }
}

float query[16];
#pragma unroll
for (uint i = 0; i < 16; ++i) {
    query[i] = float(q[head * 128 + gdp_column(lane, i)]);
}
const float q_inv = gdp_inv_norm(query) * rsqrt(float(128));
float2 acc = 0.0f;
#pragma unroll
for (uint i = 0; i < 16; ++i) {
    acc = fma(s[i], float2(query[i] * q_inv), acc);
}
acc = gdp_sum8(acc);
if (lane == 0) {
    y[y_base] = T_IO(acc.x);
    y[y_base + 1] = T_IO(acc.y);
}
#pragma unroll
for (uint i = 0; i < 16; ++i) {
    const uint off = state_base + gdp_column(lane, i);
    state_out[off] = s[i].x;
    state_out[off + 128] = s[i].y;
}
