    constexpr int SIMD_SIZE = 32;
    constexpr int VALUES_PER_THREAD = 8;
    constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
    constexpr int SCALE_STEP_PER_THREAD = 32 / VALUES_PER_THREAD;
    constexpr int ROWS_PER_TG = NSG * RPS;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint slot = threadgroup_position_in_grid.z;
    const int out_row = int(threadgroup_position_in_grid.y) * ROWS_PER_TG
        + int(simd_gid) * RPS;

    const size_t expert = size_t(rhs[slot]);
    // Two 4-bit weights per byte: one row of K weights is K / 2 bytes.
    const size_t in_vec_size_w = size_t(K) / 2;
    const size_t in_vec_size_g = size_t(K / 32);

    const size_t expert_w_off = expert * (size_t(NI) * in_vec_size_w);
    const size_t expert_s_off = expert * (size_t(NI) * in_vec_size_g);

    const device uint8_t* wg = (const device uint8_t*)w_gate
        + expert_w_off + size_t(out_row) * in_vec_size_w + simd_lid * 4;
    const device uint8_t* wu = (const device uint8_t*)w_up
        + expert_w_off + size_t(out_row) * in_vec_size_w + simd_lid * 4;

    const device uint8_t* sg = s_gate
        + expert_s_off + size_t(out_row) * in_vec_size_g + (simd_lid / SCALE_STEP_PER_THREAD);
    const device uint8_t* su = s_up
        + expert_s_off + size_t(out_row) * in_vec_size_g + (simd_lid / SCALE_STEP_PER_THREAD);

    const device bfloat16_t* xp = x + simd_lid * VALUES_PER_THREAD;

    thread float x_thread[VALUES_PER_THREAD];
    thread float res_g[RPS] = {0};
    thread float res_u[RPS] = {0};

    for (int k = 0; k < K; k += BLOCK_SIZE) {
      #pragma unroll
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = xp[i];
      }
      for (int row = 0; row < RPS; row++) {
        const device uint8_t* wlg = wg + size_t(row) * in_vec_size_w;
        float scg = dequantize_e8m0(sg[size_t(row) * in_vec_size_g]);
        res_g[row] += mxfp4_qdot8(wlg, x_thread, scg);

        const device uint8_t* wlu = wu + size_t(row) * in_vec_size_w;
        float scu = dequantize_e8m0(su[size_t(row) * in_vec_size_g]);
        res_u[row] += mxfp4_qdot8(wlu, x_thread, scu);
      }
      wg += BLOCK_SIZE / 2;
      wu += BLOCK_SIZE / 2;
      sg += BLOCK_SIZE / 32;
      su += BLOCK_SIZE / 32;
      xp += BLOCK_SIZE;
    }

    device bfloat16_t* yp = y + size_t(slot) * size_t(NI) + out_row;
    for (int row = 0; row < RPS; row++) {
      float vg = simd_sum(res_g[row]);
      float vu = simd_sum(res_u[row]);
      if (simd_lid == 0) {
        yp[row] = mxfp8_exact_swiglu_bf16(
            static_cast<bfloat16_t>(vg), static_cast<bfloat16_t>(vu));
      }
    }
