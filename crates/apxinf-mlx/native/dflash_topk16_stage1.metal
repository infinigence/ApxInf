// Exact Stage-1 top-K over BF16 vocab logits (zero dynamic-index register spill).
//
// Each 256-thread TG handles one chunk of `VOCAB / BLOCKS` elements for one row,
// extracting the exact descending top-K `(val, idx)` using monotonic IEEE-754
// float order + tie-break `~idx` via 32-bit `simd_max`.
//
// template args: VOCAB, BLOCKS, TOPK.
// inputs: logits ([N_PRED, VOCAB] BF16).
// outputs: part_vals ([N_PRED, BLOCKS * TOPK] F32), part_ids ([N_PRED, BLOCKS * TOPK] I32).
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;

    const uint per_blk = (uint(VOCAB) + uint(BLOCKS) - 1u) / uint(BLOCKS);
    const uint blk_start = blk * per_blk;
    const uint blk_end = min(uint(VOCAB), blk_start + per_blk);

    const device bfloat16_t* row_logits = logits + size_t(row) * size_t(VOCAB);

    threadgroup uint sg_ord[8];
    threadgroup uint sg_inv[8];
    threadgroup uint tg_best_ord;
    threadgroup uint tg_best_inv;

    uint ceil_ord = 0xFFFFFFFFu;
    uint ceil_inv = 0xFFFFFFFFu;

    const size_t out_base = (size_t(row) * size_t(BLOCKS) + size_t(blk)) * size_t(TOPK);

    for (int k = 0; k < TOPK; ++k) {
        uint best_ord = 0u;
        uint best_inv = 0u;
        for (uint p = blk_start + tid; p < blk_end; p += 256u) {
            const uint ord = dflash_float_to_ord(float(row_logits[p]));
            const uint inv = 0xFFFFFFFFu - p;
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
                part_vals[out_base + uint(k)] = dflash_ord_to_float(g_ord);
                part_ids[out_base + uint(k)] = int(0xFFFFFFFFu - g_inv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_ord = tg_best_ord;
        ceil_inv = tg_best_inv;
    }
