    constexpr int PT = D / 32;
    constexpr int HPT = 1;
    constexpr int STRIDE = BLOCKS;
    typedef float U;
    const uint lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.x;
    const int block = int(threadgroup_position_in_grid.z) % BLOCKS;
    const int row = int(threadgroup_position_in_grid.z) / BLOCKS;
    const int rows = int(threadgroups_per_grid.z) / BLOCKS;
    const int H = GQA * int(threadgroups_per_grid.x);
    const int head = GQA * kv + int(thread_position_in_threadgroup.y);
    const int N = int(n_keys[0]) - rows + row + 1;
    const float sc = scale[0];

    U q[HPT][PT];
    U o[HPT][PT];
    U max_score[HPT];
    U sum_exp_score[HPT];
    const device T* qp = queries + ((size_t)head * rows + row) * D + lane * PT;
    for (int e = 0; e < PT; e++) {
        q[0][e] = static_cast<U>(sc) * qp[e];
        o[0][e] = 0;
    }
    max_score[0] = Limits<U>::finite_min;
    sum_exp_score[0] = 0;
    const int first = block;
    const int k_inner = STRIDE * int(keys_strides[2]);
    const int v_inner = STRIDE * int(values_strides[2]);
    const device T* kp = keys + kv * keys_strides[1] + first * keys_strides[2] + lane * PT;
    const device T* vp = values + kv * values_strides[1] + first * values_strides[2] + lane * PT;
    CHAIN(first)

    const size_t c = (size_t)(row * H + head) * BLOCKS + block;
    if (lane == 0) {
        sums[c] = sum_exp_score[0];
        maxs[c] = max_score[0];
    }
    for (int e = 0; e < PT; e++) {
        partials[c * D + lane * PT + e] = static_cast<T>(o[0][e]);
    }
