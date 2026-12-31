// Specialized single-row dual 3-stream wide readout and RMSNorm for width 3072.
// Each of 256 threads owns 12 columns and retains both rounded mixtures in T_IO.
// Grid: (256, 1, 1), threadgroup: (256, 1, 1).
// Adapted from EngineTailor (MIT) and jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
const uint tid = thread_position_in_threadgroup.x;
float f1[3], f2[3];
#pragma unroll
for (uint s = 0; s < 3; ++s) {
    f1[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit1[s]))));
    f2[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit2[s]))));
}

T_IO row1[12], row2[12];
float sum_sq1 = 0.0f, sum_sq2 = 0.0f;
#pragma unroll
for (uint k = 0; k < 12; ++k) {
    const uint col = tid + k * 256;
    float m1 = 0.0f, m2 = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 3; ++s) {
        float xv = float(streams[s * 3072 + col]);
        m1 = fma(f1[s], xv, m1);
        m2 = fma(f2[s], xv, m2);
    }
    row1[k] = T_IO(m1);
    row2[k] = T_IO(m2);
    float c1 = float(row1[k]), c2 = float(row2[k]);
    sum_sq1 = fma(c1, c1, sum_sq1);
    sum_sq2 = fma(c2, c2, sum_sq2);
}

threadgroup float sg1[8], sg2[8];
float s1 = simd_sum(sum_sq1);
float s2 = simd_sum(sum_sq2);
if ((tid & 31) == 0) {
    sg1[tid >> 5] = s1;
    sg2[tid >> 5] = s2;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot1 = simd_sum((tid < 8) ? sg1[tid] : 0.0f);
float tot2 = simd_sum((tid < 8) ? sg2[tid] : 0.0f);
if (tid == 0) {
    sg1[0] = rsqrt(tot1 / float(streams_shape[2]) + eps[0]);
    sg2[0] = rsqrt(tot2 / float(streams_shape[2]) + eps[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float inv1 = sg1[0], inv2 = sg2[0];
#pragma unroll
for (uint k = 0; k < 12; ++k) {
    const uint col = tid + k * 256;
    out1[col] = T_IO(float(row1[k]) * inv1 * float(weight1[col]));
    out2[col] = T_IO(float(row2[k]) * inv2 * float(weight2[col]));
}
