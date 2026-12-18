// Precompute per-(row, group) activation sum (`xgsum`), group L2 norm (`xgl2`),
// and full-row L1 norm (`xl1`) once before the 248K-row Q6 screen scan.
//
// template args: R, H, GS. inputs: x. outputs: xgsum, xgl2, xl1.
    constexpr int G = H / GS;
    constexpr int LPG = GS / 8;
    const uint j = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int k0 = int(sg) * 256 + int(lane) * 8;
    threadgroup float sl1[32];
    float l1_loc = 0.0f;
    if (k0 < H) {
      const bfloat4 b0 = *reinterpret_cast<const device bfloat4*>(x + size_t(j) * H + k0);
      const bfloat4 b1 = *reinterpret_cast<const device bfloat4*>(x + size_t(j) * H + k0 + 4);
      float v[8] = {
        float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]),
        float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3])
      };
      float s_loc = 0.0f;
      float q2 = 0.0f;
      #pragma unroll
      for (int t = 0; t < 8; t++) {
        s_loc += v[t];
        l1_loc += metal::abs(v[t]);
        q2 += v[t] * v[t];
      }
      if constexpr (LPG >= 2) { s_loc += simd_shuffle_xor(s_loc, 1); q2 += simd_shuffle_xor(q2, 1); }
      if constexpr (LPG >= 4) { s_loc += simd_shuffle_xor(s_loc, 2); q2 += simd_shuffle_xor(q2, 2); }
      if constexpr (LPG >= 8) { s_loc += simd_shuffle_xor(s_loc, 4); q2 += simd_shuffle_xor(q2, 4); }
      if constexpr (LPG >= 16) { s_loc += simd_shuffle_xor(s_loc, 8); q2 += simd_shuffle_xor(q2, 8); }
      if ((lane & uint(LPG - 1)) == 0u) {
        const int g = k0 / GS;
        xgsum[size_t(j) * G + g] = s_loc;
        xgl2[size_t(j) * G + g] = metal::sqrt(q2);
      }
    }
    const float sg_l1 = simd_sum(l1_loc);
    if (lane == 0u) sl1[sg] = sg_l1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      constexpr int NSG = H / 256;
      const float tot = simd_sum(lane < uint(NSG) ? sl1[lane] : 0.0f);
      if (lane == 0u) xl1[j] = tot;
    }
