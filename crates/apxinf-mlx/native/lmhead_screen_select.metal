    const uint r = thread_position_in_grid.x;
    if (r >= V) return;
    bool keep = false;
    for (int j = 0; j < R; j++) keep = keep || (upper[j * V + r] > thr[j]);
    if (keep) {
      uint slot = atomic_fetch_add_explicit(&count[0], 1u, memory_order_relaxed);
      if (slot < CAP) atomic_store_explicit(&cand[slot], r, memory_order_relaxed);
    }
