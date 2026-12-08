    constexpr int BD = 32;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = V / BD;
    typedef float U;

    thread U q[qk_per_thread];
    thread U o[v_per_thread] = {0};

    const int kv_head_idx = threadgroup_position_in_grid.x;
    const int block_idx = threadgroup_position_in_grid.z;
    const int gqa_factor = threads_per_threadgroup.y;
    const int q_head_idx = gqa_factor * kv_head_idx + thread_position_in_threadgroup.y;
    const uint simd_lid = thread_index_in_simdgroup;
    const int N = int(keys_shape[2]);
    const int k_seq_stride = int(keys_strides[2]);
    const int v_seq_stride = int(values_strides[2]);
    const int mask_stride = int(mask_strides[3]);
    const int k_step = BLOCKS * k_seq_stride;
    const int v_step = BLOCKS * v_seq_stride;

    const device T* qp = queries + q_head_idx * queries_strides[1] + simd_lid * qk_per_thread;
    const device T* kp = keys + kv_head_idx * keys_strides[1]
        + block_idx * k_seq_stride + simd_lid * qk_per_thread;
    const device T* vp = values + kv_head_idx * values_strides[1]
        + block_idx * v_seq_stride + simd_lid * v_per_thread;

    const float sc = scale[0];
    #pragma unroll
    for (int i = 0; i < qk_per_thread; i++) {
        q[i] = static_cast<U>(sc) * qp[i];
    }

    U max_score = Limits<U>::finite_min;
    U sum_exp_score = 0;

    const int count = N > block_idx ? (N - block_idx + BLOCKS - 1) / BLOCKS : 0;
    for (int base = 0; base < count; base += 32) {
        const int t = base + int(simd_lid);
        const bool use = t < count && mask[(block_idx + t * BLOCKS) * mask_stride];
        uint64_t selected = uint64_t(simd_ballot(use));
        while (selected != 0) {
            const int step = base + int(ctz(selected));
            selected &= selected - 1;
            const device T* ki = kp + step * k_step;
            const device T* vi = vp + step * v_step;

            U score = 0;
            #pragma unroll
            for (int i = 0; i < qk_per_thread; i++) {
                score += q[i] * ki[i];
            }
            score = simd_sum(score);

            U new_max = max(max_score, score);
            U factor = fast::exp(max_score - new_max);
            U exp_score = fast::exp(score - new_max);

            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            #pragma unroll
            for (int i = 0; i < v_per_thread; i++) {
                o[i] = o[i] * factor + exp_score * vi[i];
            }
        }
    }

    const int o_offset = q_head_idx;
    if (simd_lid == 0) {
        sums[o_offset * BLOCKS + block_idx] = sum_exp_score;
        maxs[o_offset * BLOCKS + block_idx] = max_score;
    }
    device T* dst = partials + o_offset * BLOCKS * V + block_idx * V + simd_lid * v_per_thread;
    #pragma unroll
    for (int i = 0; i < v_per_thread; i++) {
        dst[i] = static_cast<T>(o[i]);
    }
