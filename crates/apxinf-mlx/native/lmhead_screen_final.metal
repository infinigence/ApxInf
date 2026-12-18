    const uint j = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    const uint n = count[0];
    bool cert = n >= 1u && n <= CAP;
    for (int jj = 0; jj < R; jj++) cert = cert && !metal::isnan(thr[jj]);
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    if (cert) {
      for (uint s = t; s < n; s += TG) {
        const uint i = cand[s];
        const float v = static_cast<float>(rech[j * CAP + s]);
        if (apxinf_argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
      }
    }
    for (ushort off = 16; off >= 1; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      uint oi = simd_shuffle_down(bi, off);
      if (apxinf_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0xffffffffu;
      for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        uint oi = simd_shuffle_down(bi, off);
        if (apxinf_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) { out[j] = (cert && bi != 0xffffffffu) ? int(bi) : -1; }
    }
