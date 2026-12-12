    const uint j = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    float m = -INFINITY;
    for (uint i = t; i < NTG; i += TG) m = metal::max(m, tgmax[j * NTG + i]);
    m = simd_max(m);
    if (lane == 0) sv[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      m = lane < TG / 32 ? sv[lane] : -INFINITY;
      m = simd_max(m);
      if (lane == 0) {
        float th = NAN;
        if (metal::isfinite(m)) {
          uint u = as_type<uint>(m);
          uint hi = u >> 16;
          if ((u & 0xffffu) != 0u && (u >> 31) != 0u) hi += 1u;
          th = ptab[hi & 0xffffu];
        }
        thr[j] = th;
      }
    }
