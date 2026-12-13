// Multi-row bit-exact router softmax + top-k + unique-expert slot_m4 bucket planner.
//
// Single 256-thread threadgroup (8 simdgroups):
//   Phase 1: simdgroup `sg < M` computes bit-exact `indices[sg, TOPK]` and
//            `scores[sg, TOPK]` matching M=1 `apxinf_router_topk`.
//   Phase 2: thread `e = tid` (`0..255`) scans all `M * TOPK` routed pairs in
//            threadgroup memory, groups hits for expert `e` into 1..2 buckets of
//            <= 4 rows each, and compacts buckets via hardware SIMD prefix sum.
//
// template args: M, NE, TOPK, PROJ_STRIDE.
// inputs: proj.
// outputs: indices, scores, b_expert, b_count, b_rows, b_slots, num_buckets.
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint TOTAL_SLOTS = uint(M * TOPK);

    threadgroup uint tg_idx[64];
    threadgroup uint sg_totals[8];
    threadgroup uint sg_base[8];
    threadgroup uint tg_total_buckets;

    if (int(sg) < M) {
      apxinf_router_topk<bfloat16_t, NE>::template write_fused<TOPK>(
          proj + size_t(sg) * size_t(PROJ_STRIDE),
          lane,
          tg_idx + sg * uint(TOPK),
          indices + size_t(sg) * size_t(TOPK),
          scores + size_t(sg) * size_t(TOPK),
          true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hit_r[8];
    uint hit_s[8];
    uint cnt = 0u;
    if (int(tid) < NE) {
      for (uint p = 0u; p < TOTAL_SLOTS; ++p) {
        if (tg_idx[p] == tid) {
          if (cnt < 8u) {
            hit_r[cnt] = p / uint(TOPK);
            hit_s[cnt] = p % uint(TOPK);
          }
          cnt++;
        }
      }
    }
    const uint nb = (cnt + 3u) >> 2;
    const uint sg_off = simd_prefix_exclusive_sum(nb);
    const uint sg_sum = simd_sum(nb);
    if (lane == 0u) sg_totals[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint v = (lane < 8u) ? sg_totals[lane] : 0u;
      const uint b0 = simd_prefix_exclusive_sum(v);
      if (lane < 8u) {
        sg_base[lane] = b0;
        if (lane == 7u) tg_total_buckets = b0 + v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (nb > 0u) {
      const uint base = sg_base[sg] + sg_off;
      for (uint bi = 0u; bi < nb; ++bi) {
        const uint b = base + bi;
        const uint start = bi * 4u;
        const uint bc = min(4u, cnt - start);
        b_expert[b] = tid;
        b_count[b] = bc;
        for (uint c = 0u; c < 4u; ++c) {
          const uint idx = start + min(c, bc - 1u);
          b_rows[b * 4u + c] = hit_r[idx];
          b_slots[b * 4u + c] = hit_s[idx];
        }
      }
    }
    if (tid == 0u) {
      num_buckets[0] = tg_total_buckets;
    }
