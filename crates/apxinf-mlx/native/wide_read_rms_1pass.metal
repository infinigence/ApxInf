// Single-pass register-cached wide-residual stream readout and RMSNorm for D <= 4096.
// Grid: (256, N, 1), threadgroup: (256, 1, 1).
// streams: [N, S, D], read_logit: [S], weight: [D], eps: [1] -> out: [N, D].
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
const uint tid = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const uint N = streams_shape[0];
const uint S = streams_shape[1];
const uint D = streams_shape[2];
if (row >= N) return;

float factors[8];
for (uint s = 0; s < S; ++s) {
    float rl = read_logit[s];
    factors[s] = float(T_IO(1.0f / (1.0f + exp(-rl))));
}

const uint base = row * S * D;
float m_buf[16];
float sum_sq = 0.0f;
uint k = 0;
for (uint col = tid; col < D; col += 256, ++k) {
    float mix = 0.0f;
    for (uint s = 0; s < S; ++s) {
        mix = fma(factors[s], float(streams[base + s * D + col]), mix);
    }
    float m_cast = float(T_IO(mix));
    m_buf[k] = m_cast;
    sum_sq = fma(m_cast, m_cast, sum_sq);
}

threadgroup float sg_sums[8];
float sg_sum = simd_sum(sum_sq);
if ((tid & 31) == 0) {
    sg_sums[tid >> 5] = sg_sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float total = (tid < 8) ? sg_sums[tid] : 0.0f;
total = simd_sum(total);
if (tid == 0) {
    sg_sums[0] = rsqrt(total / float(D) + eps[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv_rms = sg_sums[0];

const uint out_base = row * D;
k = 0;
for (uint col = tid; col < D; col += 256, ++k) {
    out[out_base + col] = T_IO(m_buf[k] * inv_rms * float(weight[col]));
}
