// Single-pass dual wide-residual readout and RMSNorm for D <= 4096.
// Reads streams once to produce two independent normalized outputs.
// Grid: (256, N, 1), threadgroup: (256, 1, 1).
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
const uint tid = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const uint N = streams_shape[0];
const uint S = streams_shape[1];
const uint D = streams_shape[2];
if (row >= N) return;

float f1[8];
float f2[8];
for (uint s = 0; s < S; ++s) {
    f1[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit1[s]))));
    f2[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit2[s]))));
}

const uint base = row * S * D;
float m1_buf[16];
float m2_buf[16];
float sum_sq1 = 0.0f;
float sum_sq2 = 0.0f;
uint k = 0;
for (uint col = tid; col < D; col += 256, ++k) {
    float m1 = 0.0f;
    float m2 = 0.0f;
    for (uint s = 0; s < S; ++s) {
        float xv = float(streams[base + s * D + col]);
        m1 = fma(f1[s], xv, m1);
        m2 = fma(f2[s], xv, m2);
    }
    float c1 = float(T_IO(m1));
    float c2 = float(T_IO(m2));
    m1_buf[k] = c1;
    m2_buf[k] = c2;
    sum_sq1 = fma(c1, c1, sum_sq1);
    sum_sq2 = fma(c2, c2, sum_sq2);
}

threadgroup float sg1[8];
threadgroup float sg2[8];
float s1 = simd_sum(sum_sq1);
float s2 = simd_sum(sum_sq2);
if ((tid & 31) == 0) {
    sg1[tid >> 5] = s1;
    sg2[tid >> 5] = s2;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot1 = (tid < 8) ? sg1[tid] : 0.0f;
float tot2 = (tid < 8) ? sg2[tid] : 0.0f;
tot1 = simd_sum(tot1);
tot2 = simd_sum(tot2);
if (tid == 0) {
    sg1[0] = rsqrt(tot1 / float(D) + eps[0]);
    sg2[0] = rsqrt(tot2 / float(D) + eps[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv1 = sg1[0];
float inv2 = sg2[0];

const uint out_base = row * D;
k = 0;
for (uint col = tid; col < D; col += 256, ++k) {
    out1[out_base + col] = T_IO(m1_buf[k] * inv1 * float(weight1[col]));
    out2[out_base + col] = T_IO(m2_buf[k] * inv2 * float(weight2[col]));
}
