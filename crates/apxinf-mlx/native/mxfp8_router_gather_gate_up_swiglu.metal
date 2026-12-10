// Fused router FP32 softmax + descending top-k + MXFP8 routed gate+up gather
// with exact BF16 SwiGLU epilogue — eliminates the 1-simdgroup `router_softmax_topk`
// launch and global barrier before `gather_gate_up_swiglu` (-40 launches/step).
//
// Preserves bit-exact outputs (`y`, `indices`, `scores`) matching the unfused
// `router_softmax_topk` + `mxfp8_gather_gate_up_swiglu` sequence.
//
// template args: K, NI, NSG, RPS, NE, TOPK.
// inputs: x, w_gate, s_gate, w_up, s_up, logits.
// outputs: y, indices, scores.
    constexpr int SIMD_SIZE = 32;
    constexpr int VALUES_PER_THREAD = 8;
    constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
    constexpr int SCALE_STEP_PER_THREAD = 32 / VALUES_PER_THREAD;
    constexpr int ROWS_PER_TG = NSG * RPS;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint tg_y = threadgroup_position_in_grid.y;
    const uint slot = threadgroup_position_in_grid.z;
    const int out_row = int(tg_y) * ROWS_PER_TG + int(simd_gid) * RPS;

    threadgroup uint tg_rhs[TOPK];
    if (simd_gid == 0u) {
      const bool write_out = (tg_y == 0u && slot == 0u);
      apxinf_router_topk<bfloat16_t, NE>::template write_fused<TOPK>(
          logits, simd_lid, tg_rhs, indices, scores, write_out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t expert = size_t(tg_rhs[slot]);
    const size_t in_vec_size_w = size_t(K);
    const size_t in_vec_size_g = size_t(K / 32);

    const size_t expert_w_off = expert * (size_t(NI) * in_vec_size_w);
    const size_t expert_s_off = expert * (size_t(NI) * in_vec_size_g);

    const device uint8_t* wg = (const device uint8_t*)w_gate
        + expert_w_off + size_t(out_row) * in_vec_size_w + simd_lid * 8;
    const device uint8_t* wu = (const device uint8_t*)w_up
        + expert_w_off + size_t(out_row) * in_vec_size_w + simd_lid * 8;

    const device uint8_t* sg = s_gate
        + expert_s_off + size_t(out_row) * in_vec_size_g + (simd_lid / SCALE_STEP_PER_THREAD);
    const device uint8_t* su = s_up
        + expert_s_off + size_t(out_row) * in_vec_size_g + (simd_lid / SCALE_STEP_PER_THREAD);

    const device bfloat16_t* xp = x + simd_lid * VALUES_PER_THREAD;

    thread float x_thread[VALUES_PER_THREAD];
    thread float res_g[RPS] = {0};
    thread float res_u[RPS] = {0};

    for (int k = 0; k < K; k += BLOCK_SIZE) {
      const bfloat4 x0 = *reinterpret_cast<const device bfloat4*>(xp);
      const bfloat4 x1 = *reinterpret_cast<const device bfloat4*>(xp + 4);
      x_thread[0] = float(x0[0]); x_thread[1] = float(x0[1]);
      x_thread[2] = float(x0[2]); x_thread[3] = float(x0[3]);
      x_thread[4] = float(x1[0]); x_thread[5] = float(x1[1]);
      x_thread[6] = float(x1[2]); x_thread[7] = float(x1[3]);
      #pragma unroll
      for (int row = 0; row < RPS; row++) {
        const device uint8_t* wlg = wg + size_t(row) * in_vec_size_w;
        float scg = dequantize_e8m0(sg[size_t(row) * in_vec_size_g]) * 256.0f;
        res_g[row] += mxfp8_qdot8_fast(wlg, x_thread, scg);

        const device uint8_t* wlu = wu + size_t(row) * in_vec_size_w;
        float scu = dequantize_e8m0(su[size_t(row) * in_vec_size_g]) * 256.0f;
        res_u[row] += mxfp8_qdot8_fast(wlu, x_thread, scu);
      }
      wg += BLOCK_SIZE;
      wu += BLOCK_SIZE;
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
