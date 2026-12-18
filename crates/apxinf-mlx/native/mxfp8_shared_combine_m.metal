// Multi-row shared-expert BF16 down_proj + exact routed/shared combine.
//
// Reads `w_sdown` ONCE across up to `M_TILE` rows per threadgroup and runs the
// exact same left-to-right BF16 combine order as M=1 `mxfp8_down_shared_combine`.
//
// template args: N, KS, TOPK, NSG, RPS, M_TOTAL, M_TILE, S1, S2, GATE_OFF, PROJ_STRIDE.
// inputs: part, scores, proj, w_sdown.
// outputs: out.
    constexpr int ROWS_PER_TG = NSG * RPS;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int out_row = int(threadgroup_position_in_grid.y) * ROWS_PER_TG + int(simd_gid) * RPS;
    const int row0 = int(threadgroup_position_in_grid.z) * M_TILE;

    const device bfloat16_t* mp = w_sdown + size_t(out_row) * size_t(KS);
    thread float result[M_TILE][RPS];
    for (int m = 0; m < M_TILE; ++m) {
      for (int r = 0; r < RPS; ++r) result[m][r] = 0.0f;
    }
    thread float v_coeff[M_TILE][4];
    thread bfloat16_t inter[4];

    for (int iter = 0; iter < KS / 128; ++iter) {
      const int bn = int(simd_lid) * 4 + iter * 128;
      #pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        const int mr = min(row0 + m, M_TOTAL - 1);
        const device bfloat16_t* pr = proj + size_t(mr) * size_t(PROJ_STRIDE);
        const device bfloat16_t* sg = pr + S1;
        const device bfloat16_t* su = pr + S2;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          v_coeff[m][tn] = float(mxfp8_exact_swiglu_bf16(sg[bn + tn], su[bn + tn]));
        }
      }
      int mat_offset = 0;
      #pragma unroll
      for (int r = 0; r < RPS; ++r) {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) inter[tn] = mp[mat_offset + bn + tn];
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) result[m][r] += float(inter[tn]) * v_coeff[m][tn];
        }
        mat_offset += KS;
      }
    }

    for (int m = 0; m < M_TILE; ++m) {
      const int mr = row0 + m;
      if (mr >= M_TOTAL) continue;
      #pragma unroll
      for (int r = 0; r < RPS; ++r) {
        #pragma unroll
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
          result[m][r] += simd_shuffle_down(result[m][r], sn);
        }
        if (simd_lid == 0u) {
          const int h = out_row + r;
          const bfloat16_t shared_val = static_cast<bfloat16_t>(result[m][r]);
          const device bfloat16_t* sc_row = scores + size_t(mr) * size_t(TOPK);
          const bfloat16_t gate_val = proj[size_t(mr) * size_t(PROJ_STRIDE) + size_t(GATE_OFF)];
          out[size_t(mr) * size_t(N) + size_t(h)] = moe_exact_combine_m_bf16(
              part + size_t(mr) * size_t(TOPK) * size_t(N) + size_t(h),
              N, TOPK, sc_row, shared_val, gate_val);
        }
      }
    }
