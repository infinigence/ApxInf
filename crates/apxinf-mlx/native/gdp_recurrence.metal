// 8-lane-per-row unmasked Gated DeltaProduct recurrence.
// 4 value rows per simdgroup (32 threads/tg); grid: (32, Dv/4, B*Hv).
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
uint lane = thread_position_in_threadgroup.x;
uint row_in_sg = lane >> 3;
uint rlane = lane & 7;
uint v_row = threadgroup_position_in_grid.y * 4 + row_in_sg;
uint bh = threadgroup_position_in_grid.z;

const uint T = q_shape[1];
const uint HV = q_shape[2];
const uint B_HV = q_shape[0] * HV;
if (bh >= B_HV) return;

uint b = bh / HV;
uint h = bh % HV;

const uint state_row_off = (bh * DV + v_row) * DK;
float s[K_PER_LANE];
for (uint c = 0; c < K_CHUNKS; ++c) {
    const uint base = state_row_off + c * 32 + rlane * 4;
    s[c * 4 + 0] = state_in[base + 0];
    s[c * 4 + 1] = state_in[base + 1];
    s[c * 4 + 2] = state_in[base + 2];
    s[c * 4 + 3] = state_in[base + 3];
}

const float q_scale = rsqrt(float(DK));
const float eps = 1e-6f;

for (uint t = 0; t < T; ++t) {
    const uint bth = (b * T + t) * HV + h;

    float g_val = g[bth];
    for (uint ki = 0; ki < K_PER_LANE; ++ki) {
        s[ki] *= g_val;
    }

    for (uint m = 0; m < H_STEPS; ++m) {
        const uint bthm = bth * H_STEPS + m;
        const uint k_base = bthm * DK;
        float kv[K_PER_LANE];
        float k_sq = 0.0f;
        for (uint c = 0; c < K_CHUNKS; ++c) {
            const uint off = k_base + c * 32 + rlane * 4;
            float k0 = float(k[off + 0]);
            float k1 = float(k[off + 1]);
            float k2 = float(k[off + 2]);
            float k3 = float(k[off + 3]);
            kv[c * 4 + 0] = k0;
            kv[c * 4 + 1] = k1;
            kv[c * 4 + 2] = k2;
            kv[c * 4 + 3] = k3;
            k_sq = fma(k0, k0, fma(k1, k1, fma(k2, k2, fma(k3, k3, k_sq))));
        }
        k_sq += simd_shuffle_xor(k_sq, 4);
        k_sq += simd_shuffle_xor(k_sq, 2);
        k_sq += simd_shuffle_xor(k_sq, 1);
        float k_inv = rsqrt(k_sq + eps);

        float pred = 0.0f;
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            kv[ki] *= k_inv;
            pred = fma(s[ki], kv[ki], pred);
        }
        pred += simd_shuffle_xor(pred, 4);
        pred += simd_shuffle_xor(pred, 2);
        pred += simd_shuffle_xor(pred, 1);

        float delta = beta[bthm] * (float(v[bthm * DV + v_row]) - pred);
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            s[ki] = fma(delta, kv[ki], s[ki]);
        }
    }

    const uint q_base = bth * DK;
    float qv[K_PER_LANE];
    float q_sq = 0.0f;
    for (uint c = 0; c < K_CHUNKS; ++c) {
        const uint off = q_base + c * 32 + rlane * 4;
        float q0 = float(q[off + 0]);
        float q1 = float(q[off + 1]);
        float q2 = float(q[off + 2]);
        float q3 = float(q[off + 3]);
        qv[c * 4 + 0] = q0;
        qv[c * 4 + 1] = q1;
        qv[c * 4 + 2] = q2;
        qv[c * 4 + 3] = q3;
        q_sq = fma(q0, q0, fma(q1, q1, fma(q2, q2, fma(q3, q3, q_sq))));
    }
    q_sq += simd_shuffle_xor(q_sq, 4);
    q_sq += simd_shuffle_xor(q_sq, 2);
    q_sq += simd_shuffle_xor(q_sq, 1);
    float q_inv = rsqrt(q_sq + eps) * q_scale;

    float acc = 0.0f;
    for (uint ki = 0; ki < K_PER_LANE; ++ki) {
        acc = fma(s[ki], qv[ki] * q_inv, acc);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (rlane == 0) {
        y[bth * DV + v_row] = T_IO(acc);
    }
}

for (uint c = 0; c < K_CHUNKS; ++c) {
    const uint base = state_row_off + c * 32 + rlane * 4;
    state_out[base + 0] = s[c * 4 + 0];
    state_out[base + 1] = s[c * 4 + 1];
    state_out[base + 2] = s[c * 4 + 2];
    state_out[base + 3] = s[c * 4 + 3];
}
