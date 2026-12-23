// Exact Stage-2 top-K merge over `BLOCKS * TOPK` candidates per row.
//
// template args: N_CAND, TOPK.
// inputs: part_vals ([N_PRED, N_CAND] F32), part_ids ([N_PRED, N_CAND] I32).
// outputs: out_ids ([N_PRED, TOPK] I32), out_vals ([N_PRED, TOPK] F32).
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y;

    const device float* rv = part_vals + size_t(row) * size_t(N_CAND);
    const device int* ri = part_ids + size_t(row) * size_t(N_CAND);

    threadgroup uint sg_ord[8];
    threadgroup uint sg_inv[8];
    threadgroup uint tg_best_ord;
    threadgroup uint tg_best_inv;

    uint ceil_ord = 0xFFFFFFFFu;
    uint ceil_inv = 0xFFFFFFFFu;

    const size_t out_base = size_t(row) * size_t(TOPK);

    for (int k = 0; k < TOPK; ++k) {
        uint best_ord = 0u;
        uint best_inv = 0u;
        for (uint p = tid; p < uint(N_CAND); p += 256u) {
            const uint ord = dflash_float_to_ord(rv[p]);
            const uint inv = 0xFFFFFFFFu - uint(ri[p]);
            const bool below = (ord < ceil_ord) || (ord == ceil_ord && inv < ceil_inv);
            if (below && ((ord > best_ord) || (ord == best_ord && inv > best_inv))) {
                best_ord = ord;
                best_inv = inv;
            }
        }
        const uint m_ord = simd_max(best_ord);
        const uint cand_inv = (best_ord == m_ord) ? best_inv : 0u;
        const uint m_inv = simd_max(cand_inv);
        if (lane == 0u) {
            sg_ord[sg] = m_ord;
            sg_inv[sg] = m_inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint vo = (lane < 8u) ? sg_ord[lane] : 0u;
            const uint vi = (lane < 8u) ? sg_inv[lane] : 0u;
            const uint g_ord = simd_max(vo);
            const uint g_inv = simd_max((vo == g_ord) ? vi : 0u);
            if (lane == 0u) {
                tg_best_ord = g_ord;
                tg_best_inv = g_inv;
                out_vals[out_base + uint(k)] = dflash_ord_to_float(g_ord);
                out_ids[out_base + uint(k)] = int(0xFFFFFFFFu - g_inv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_ord = tg_best_ord;
        ceil_inv = tg_best_inv;
    }
