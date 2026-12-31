// Specialized single-row 3-stream wide readout and RMSNorm for width 3072.
// Each of 256 threads owns 12 columns and holds the mixed value rounded to T_IO.
// Grid: (256, 1, 1), threadgroup: (256, 1, 1).
// Adapted from EngineTailor (MIT) and jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
const uint tid = thread_position_in_threadgroup.x;
float factors[3];
#pragma unroll
for (uint s = 0; s < 3; ++s) {
    float rl = read_logit[s];
    factors[s] = float(T_IO(1.0f / (1.0f + exp(-rl))));
}

T_IO row[12];
float sum_sq = 0.0f;
#pragma unroll
for (uint k = 0; k < 12; ++k) {
    const uint col = tid + k * 256;
    float mix = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 3; ++s) {
        mix = fma(factors[s], float(streams[s * 3072 + col]), mix);
    }
    row[k] = T_IO(mix);
    float rounded = float(row[k]);
    sum_sq = fma(rounded, rounded, sum_sq);
}

threadgroup float sg_sums[8];
float sg_sum = simd_sum(sum_sq);
if ((tid & 31) == 0) {
    sg_sums[tid >> 5] = sg_sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float total = simd_sum((tid < 8) ? sg_sums[tid] : 0.0f);
if (tid == 0) {
    sg_sums[0] = rsqrt(total / float(streams_shape[2]) + eps[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float inv_rms = sg_sums[0];
#pragma unroll
for (uint k = 0; k < 12; ++k) {
    const uint col = tid + k * 256;
    out[col] = T_IO(float(row[k]) * inv_rms * float(weight[col]));
}
