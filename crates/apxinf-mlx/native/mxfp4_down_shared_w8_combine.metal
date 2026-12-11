    constexpr int SIMD_SIZE = 32;
    constexpr int VALUES_PER_THREAD = 8;
    constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
    constexpr int SCALE_STEP_PER_THREAD = 32 / VALUES_PER_THREAD;
    constexpr int NPART = TOPK + 1;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int out_row = int(threadgroup_position_in_grid.y) * RPS;
    const int slot = int(simd_gid);

    threadgroup bfloat16_t part[NPART * RPS];

    if (slot == TOPK) {
      // Affine W8 quantized shared_down: w_sq is uint32 [N, KS/4] viewed as uint8 [N, KS],
      // w_ss/w_sb are bfloat16 [N, KS/GS]. 32 lanes * 4 elems * (KS / 128) iters = KS.
      const device bfloat16_t* sg = sgu_buf + SG_OFF;
      const device bfloat16_t* su = sgu_buf + SU_OFF;
      const device uint8_t* wq = (const device uint8_t*)w_sq + size_t(out_row) * size_t(KS);
      const size_t n_groups = size_t(KS / GS);
      const device bfloat16_t* wss = w_ss + size_t(out_row) * n_groups;
      const device bfloat16_t* wsb = w_sb + size_t(out_row) * n_groups;
      thread float result[RPS] = {0.0f};
      thread float v_coeff[4];

      for (int iter = 0; iter < KS / 128; ++iter) {
        const int bn = int(simd_lid) * 4 + iter * 128;
        const int g = bn / GS;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          v_coeff[tn] = float(mxfp8_exact_swiglu_bf16(sg[bn + tn], su[bn + tn]));
        }
        #pragma unroll
        for (int row = 0; row < RPS; ++row) {
          const device uint8_t* wrow = wq + size_t(row) * size_t(KS) + bn;
          const float sc = float(wss[size_t(row) * n_groups + g]);
          const float bi = float(wsb[size_t(row) * n_groups + g]);
          float dot_q = 0.0f;
          float sum_x = 0.0f;
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            dot_q += float(wrow[tn]) * v_coeff[tn];
            sum_x += v_coeff[tn];
          }
          result[row] += sc * dot_q + bi * sum_x;
        }
      }
      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        float v = simd_sum(result[row]);
        if (simd_lid == 0) {
          part[TOPK * RPS + row] = static_cast<bfloat16_t>(v);
        }
      }
    } else {
      const size_t expert = size_t(rhs[slot]);
      // Two 4-bit weights per byte: one row of K weights is K / 2 bytes.
      const size_t in_vec_size_w = size_t(K) / 2;
      const size_t in_vec_size_g = size_t(K / 32);

      const device uint8_t* ws = (const device uint8_t*)w
          + expert * (size_t(N) * in_vec_size_w)
          + size_t(out_row) * in_vec_size_w
          + simd_lid * 4;
      const device uint8_t* sc = scales
          + expert * (size_t(N) * in_vec_size_g)
          + size_t(out_row) * in_vec_size_g
          + (simd_lid / SCALE_STEP_PER_THREAD);
      const device bfloat16_t* xp = x_act + size_t(slot) * size_t(K) + simd_lid * VALUES_PER_THREAD;

      thread float x_thread[VALUES_PER_THREAD];
      thread float res[RPS] = {0};

      for (int k = 0; k < K; k += BLOCK_SIZE) {
        #pragma unroll
        for (int i = 0; i < VALUES_PER_THREAD; i++) {
          x_thread[i] = xp[i];
        }
        for (int row = 0; row < RPS; row++) {
          const device uint8_t* wl = ws + size_t(row) * in_vec_size_w;
          float s = dequantize_e8m0(sc[size_t(row) * in_vec_size_g]);
          res[row] += mxfp4_qdot8(wl, x_thread, s);
        }
        ws += BLOCK_SIZE / 2;
        sc += BLOCK_SIZE / 32;
        xp += BLOCK_SIZE;
      }

      for (int row = 0; row < RPS; row++) {
        float v = simd_sum(res[row]);
        if (simd_lid == 0) {
          part[slot * RPS + row] = static_cast<bfloat16_t>(v);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0 && int(simd_lid) < RPS) {
      const int r = int(simd_lid);
      const int h = out_row + r;
      out[h] = moe_exact_combine_row_bf16(
          part, r, RPS, TOPK, scores, part[TOPK * RPS + r], gate_buf[GATE_OFF]);
    }
