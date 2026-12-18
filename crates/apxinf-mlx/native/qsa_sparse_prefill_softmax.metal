// Portions adapted from EngineTailor (MIT), Copyright 2026 Haiyan Qin; see NOTICE.
    // MLX `softmax_single_row<float, float, 4>` fused with the BF16 cast, for
    // 1 <= axis_size <= 4096 with threadgroup size ceil(ceil(axis_size / 4) / 32) * 32.
    const int axis_size = params[0];
    const uint gid = threadgroup_position_in_grid.x;
    const int lid = int(thread_position_in_threadgroup.x);
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;

    threadgroup float local_max[32];
    threadgroup float local_normalizer[32];

    float ld[4];
    const device float* inp = scores_in + size_t(gid) * size_t(axis_size) + lid * 4;
    if (lid * 4 + 4 <= axis_size) {
        for (int i = 0; i < 4; i++) {
            ld[i] = inp[i];
        }
    } else {
        for (int i = 0; i < 4; i++) {
            ld[i] = ((lid * 4 + i) < axis_size) ? inp[i] : (-INFINITY);
        }
    }
    if (simd_group_id == 0) {
        local_max[simd_lane_id] = -INFINITY;
        local_normalizer[simd_lane_id] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maxval = -FLT_MAX;
    for (int i = 0; i < 4; i++) {
        maxval = (maxval < ld[i]) ? ld[i] : maxval;
    }
    maxval = simd_max(maxval);
    if (simd_lane_id == 0) {
        local_max[simd_group_id] = maxval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        maxval = simd_max(local_max[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_max[0] = maxval;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = local_max[0];

    float normalizer = 0.0f;
    for (int i = 0; i < 4; i++) {
        float exp_x = fast::exp(ld[i] - maxval);
        ld[i] = exp_x;
        normalizer += exp_x;
    }
    normalizer = simd_sum(normalizer);
    if (simd_lane_id == 0) {
        local_normalizer[simd_group_id] = normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        normalizer = simd_sum(local_normalizer[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_normalizer[0] = normalizer;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = 1.0f / local_normalizer[0];

    device bfloat* outp = probs_out + size_t(gid) * size_t(axis_size) + lid * 4;
    if (lid * 4 + 4 <= axis_size) {
        for (int i = 0; i < 4; i++) {
            outp[i] = bfloat(ld[i] * normalizer);
        }
    } else {
        for (int i = 0; i < 4; i++) {
            if ((lid * 4 + i) < axis_size) {
                outp[i] = bfloat(ld[i] * normalizer);
            }
        }
    }
