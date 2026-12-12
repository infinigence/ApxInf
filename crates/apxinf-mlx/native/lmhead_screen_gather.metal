    constexpr int threadsM = BM * SM;
    constexpr int threadsN = BN * SN;
    constexpr int blockM = threadsM * TM;
    constexpr int blockN = threadsN * TN;
    constexpr int tgp_mem_size = BN > 1 ? BN * (blockM + TM) : 1;
    constexpr bool needs_tgp_reduction = BN > 1;
    threadgroup float tgp_memory[R][tgp_mem_size];

    const int in_vec_size = IN;
    const int out_vec_size = OUT;
    const int matrix_ld = IN;
    uint3 tid = threadgroup_position_in_grid;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    thread float result[R][TM];
    for (int r = 0; r < R; r++) for (int tm = 0; tm < TM; tm++) result[r][tm] = 0;
    thread T inter[TN];
    thread float v_coeff[R][TN];

    const int thrM = SN != 32 ? simd_lid / SN : 0;
    const int thrN = SN != 32 ? simd_lid % SN : int(simd_lid);
    const int sgN = BN != 1 ? (simd_gid % BN) : 0;
    const int simdM = BN != 1 ? SM * (simd_gid / BN) : int(SM * simd_gid);
    const int simdN = BN != 1 ? SN * (simd_gid % BN) : 0;
    int bm = (simdM + thrM) * TM;
    int bn = (simdN + thrN) * TN;
    int out_row = tid.x * blockM + bm;
    const uint n_cand = min(count[0], uint(out_vec_size));
    if (out_row >= int(n_cand)) return;
    const device T* rowp[TM];
    for (int tm = 0; tm < TM; tm++) {
      const int slot = min(out_row + tm, int(n_cand) - 1);
      rowp[tm] = mat + size_t(cand[slot]) * matrix_ld;
    }

    const int n_iter = in_vec_size / blockN;
    const int last_iter = blockN * n_iter;
    const int leftover = in_vec_size - last_iter;

    for (int i = 0; i < n_iter; ++i) {
      for (int r = 0; r < R; r++) {
        for (int tn = 0; tn < TN; tn++) {
          v_coeff[r][tn] = static_cast<float>(vec[r * in_vec_size + bn + tn]);
        }
      }
      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = rowp[tm][bn + tn];
        }
        for (int r = 0; r < R; r++) {
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
      }
      bn += blockN;
    }
    if (leftover > 0) {
      for (int r = 0; r < R; r++) {
        for (int tn = 0; tn < TN; tn++) {
          v_coeff[r][tn] = bn + tn < in_vec_size
              ? static_cast<float>(vec[r * in_vec_size + bn + tn]) : 0.0f;
        }
      }
      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = bn + tn < in_vec_size ? rowp[tm][bn + tn] : T(0);
        }
        for (int r = 0; r < R; r++) {
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
      }
    }
    for (int r = 0; r < R; r++) {
      for (int tm = 0; tm < TM; tm++) {
        for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
          result[r][tm] += simd_shuffle_down(result[r][tm], sn);
        }
      }
    }
    if (needs_tgp_reduction) {
      if (thrN == 0) {
        for (int r = 0; r < R; r++) {
          for (int tm = 0; tm < TM; tm++) {
            tgp_memory[r][sgN * (blockM + TM) + bm + tm] = result[r][tm];
          }
        }
        threadgroup_barrier(mem_flags::mem_none);
        if (sgN == 0) {
          for (int sgn = 1; sgn < BN; sgn++) {
            for (int r = 0; r < R; r++) {
              for (int tm = 0; tm < TM; tm++) {
                result[r][tm] += tgp_memory[r][sgn * (blockM + TM) + bm + tm];
              }
            }
          }
        }
      }
    }
    if (simdN == 0 && thrN == 0) {
      for (int r = 0; r < R; r++) {
        for (int tm = 0; tm < TM; tm++) {
          out[r * out_vec_size + out_row + tm] = static_cast<T>(result[r][tm]);
        }
      }
    }
