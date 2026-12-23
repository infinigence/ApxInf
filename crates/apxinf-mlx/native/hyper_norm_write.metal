// Fused deferred hyper-connection residual write + grouped RMSNorm, one
// threadgroup per stream.
//
// Exact transcription of:
//   let written = hyper + (branch.reshape([1, 1, 1, width])
//                        * gate.reshape([1, 1, groups, 1])).reshape([1, 1, groups * width]);
//   let normed  = (rms_norm(written.cast(F32).reshape([1, 1, groups, width]), eps)
//                  * scale.reshape([groups, width])).reshape([1, 1, groups * width]).cast(BF16);
//
// Both BF16 roundings of `written` (product first, then sum, no FMA contraction)
// are preserved verbatim via `apxinf_hc_exact_write_bf16`, while the FP32 RMSNorm
// reduction transcribes MLX `rms_single_row<float, 4>` (NT=512, 16 simdgroups,
// 4 consecutive elements/thread, default FP contraction).
//
// template args: T (dtype). inputs: x, branch, gate, scale. outputs: written, normed.
    constexpr int SIMD_SIZE = 32;
    constexpr int N_READS = 4;
    constexpr int STREAM = 2048;
    const uint stream = threadgroup_position_in_grid.x;
    const uint b_row = threadgroup_position_in_grid.y;
    const uint lid = thread_index_in_threadgroup;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    threadgroup float local_inv_rms[1];
    threadgroup float local_sums[SIMD_SIZE];
    const size_t sbase = size_t(stream) * STREAM + size_t(lid) * N_READS;
    const size_t base = size_t(b_row) * (4u * STREAM) + sbase;
    const size_t bbase = size_t(b_row) * STREAM + size_t(lid) * N_READS;
    const float gt = float(gate[size_t(b_row) * 4u + stream]);
    float values[N_READS];
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
        const bfloat16_t wr = apxinf_hc_exact_write_bf16(
            float(x[base + i]),
            float(branch[bbase + i]),
            gt
        );
        written[base + i] = wr;
        values[i] = float(wr);
        acc += values[i] * values[i];
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0u) local_sums[simd_lane_id] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0u) local_sums[simd_group_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0u) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0u) {
            local_inv_rms[0] = metal::precise::rsqrt(acc / uint(STREAM) + EPSILON);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = local_inv_rms[0];
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
        const float r = 1.0f * (values[i] * inv);
        normed[base + i] = static_cast<T>(r * scale[sbase + i]);
    }
