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
      const device bfloat16_t* sg = proj + S1;
      const device bfloat16_t* su = proj + S2;
      const device bfloat16_t* mp = w_sdown + size_t(out_row) * size_t(KS);
      thread float result[RPS] = {0.0f};
      thread float v_coeff[4];
      thread bfloat16_t inter[4];

      for (int iter = 0; iter < KS / 128; ++iter) {
        const int bn = int(simd_lid) * 4 + iter * 128;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          v_coeff[tn] = float(mxfp8_exact_swiglu_bf16(sg[bn + tn], su[bn + tn]));
        }
        int mat_offset = 0;
        #pragma unroll
        for (int row = 0; row < RPS; ++row) {
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            inter[tn] = mp[mat_offset + bn + tn];
          }
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            result[row] += float(inter[tn]) * v_coeff[tn];
          }
          mat_offset += KS;
        }
      }
      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        #pragma unroll
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
          result[row] += simd_shuffle_down(result[row], sn);
        }
        if (simd_lid == 0) {
          part[TOPK * RPS + row] = static_cast<bfloat16_t>(result[row]);
        }
      }
    } else {
      const size_t expert = size_t(rhs[slot]);
      const size_t in_vec_size_w = size_t(K);
      const size_t in_vec_size_g = size_t(K / 32);

      const device uint8_t* ws = (const device uint8_t*)w
          + expert * (size_t(N) * in_vec_size_w)
          + size_t(out_row) * in_vec_size_w
          + simd_lid * 8;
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
          res[row] += mxfp8_qdot8(wl, x_thread, s);
        }
        ws += BLOCK_SIZE;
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
          part, r, RPS, TOPK, scores, part[TOPK * RPS + r], gate[0]);
    }
