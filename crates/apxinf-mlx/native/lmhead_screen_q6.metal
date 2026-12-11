// Certified Q6 (g64 or g32) Cauchy-Schwarz L2 screen for exact BF16 lm_head argmax.
//
// Each simdgroup lane processes 8 contiguous 6-bit weights = 48 bits = 3 uint16_t
// words (always 2-byte aligned at `lane * 3` shorts), reading 429 MB (g64) or
// 477 MB (g32) vs 556 MB for Q8 g64.
//
// template args: R, H, V, VU, TM, BM, NTG, GS.
// inputs: wq, sc, bi, err, x, ca. outputs: upper, tgmax.
    constexpr int G = H / GS;
    constexpr int NIT = H / 256;
    constexpr int LPG = GS / 8;
    const uint tg = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int base = (int(tg) * BM + int(sg)) * TM;
    const bool is_grp_leader = ((lane & uint(LPG - 1)) == 0u);
    const device ushort* wq16 = reinterpret_cast<const device ushort*>(wq);
    constexpr size_t ROW_U16 = size_t(H / 8) * 3;
    threadgroup float tmax[BM][R];
    float acc[R][TM];
    float bnd[R][TM];
    float l1[R];
    for (int j = 0; j < R; j++) { l1[j] = 0; for (int m = 0; m < TM; m++) { acc[j][m] = 0; bnd[j][m] = 0; } }
    for (int it = 0; it < NIT; it++) {
      const int k0 = it * 256 + int(lane) * 8;
      const int g = k0 / GS;
      const size_t col_u16 = size_t(k0 / 8) * 3;
      float xv[R][8];
      float xs[R];
      float xgl2[R];
      for (int j = 0; j < R; j++) {
        const bfloat4 b0 = *reinterpret_cast<const device bfloat4*>(x + j * H + k0);
        const bfloat4 b1 = *reinterpret_cast<const device bfloat4*>(x + j * H + k0 + 4);
        xv[j][0] = float(b0[0]); xv[j][1] = float(b0[1]);
        xv[j][2] = float(b0[2]); xv[j][3] = float(b0[3]);
        xv[j][4] = float(b1[0]); xv[j][5] = float(b1[1]);
        xv[j][6] = float(b1[2]); xv[j][7] = float(b1[3]);
        float s_loc = 0.0f;
        float a_loc = 0.0f;
        float q2 = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
          const float v = xv[j][t];
          s_loc += v;
          a_loc += metal::abs(v);
          q2 += v * v;
        }
        xs[j] = s_loc;
        l1[j] += a_loc;
        if constexpr (LPG >= 2) q2 += simd_shuffle_xor(q2, 1);
        if constexpr (LPG >= 4) q2 += simd_shuffle_xor(q2, 2);
        if constexpr (LPG >= 8) q2 += simd_shuffle_xor(q2, 4);
        if constexpr (LPG >= 16) q2 += simd_shuffle_xor(q2, 8);
        xgl2[j] = metal::sqrt(q2);
      }
      for (int m = 0; m < TM; m++) {
        const int row = min(base + m, V - 1);
        const device ushort* wp = wq16 + size_t(row) * ROW_U16 + col_u16;
        const uint u0 = uint(wp[0]);
        const uint u1 = uint(wp[1]);
        const uint u2 = uint(wp[2]);
        const size_t goff = size_t(row) * size_t(G) + size_t(g);
        const float s = static_cast<float>(sc[goff]);
        const float b = static_cast<float>(bi[goff]);
        const float e = is_grp_leader ? static_cast<float>(err[goff]) : 0.0f;
        for (int j = 0; j < R; j++) {
          float d = float(u0 & 0x3fu) * xv[j][0];
          d += float((u0 >> 6) & 0x3fu) * xv[j][1];
          d += float(((u0 >> 12) | ((u1 & 0x3u) << 4)) & 0x3fu) * xv[j][2];
          d += float((u1 >> 2) & 0x3fu) * xv[j][3];
          d += float((u1 >> 8) & 0x3fu) * xv[j][4];
          d += float(((u1 >> 14) | ((u2 & 0xfu) << 2)) & 0x3fu) * xv[j][5];
          d += float((u2 >> 4) & 0x3fu) * xv[j][6];
          d += float((u2 >> 10) & 0x3fu) * xv[j][7];
          acc[j][m] += s * d + b * xs[j];
          if (is_grp_leader) {
            bnd[j][m] += e * xgl2[j];
          }
        }
      }
    }
    float lmax[R];
    for (int j = 0; j < R; j++) {
      const float tl1 = simd_sum(l1[j]);
      lmax[j] = -INFINITY;
      for (int m = 0; m < TM; m++) {
        const float a = simd_sum(acc[j][m]);
        const float B = simd_sum(bnd[j][m]) * (1.0f + 0x1p-14f) + ca[0] * tl1;
        const int row = base + m;
        const bool ok = row < VU;
        const float up = ok ? a + B : -INFINITY;
        const float lo = ok ? a - B : -INFINITY;
        if (lane == 0 && row < V) { upper[j * V + row] = up; }
        lmax[j] = metal::max(lmax[j], lo);
      }
    }
    if (lane == 0) { for (int j = 0; j < R; j++) tmax[sg][j] = lmax[j]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      for (int jb = 0; jb < R; jb += 32) {
        const int jj = jb + int(lane);
        if (jj < R) {
          float mx_ = -INFINITY;
          for (int s2 = 0; s2 < BM; s2++) mx_ = metal::max(mx_, tmax[s2][jj]);
          tgmax[jj * NTG + tg] = mx_;
        }
      }
    }
