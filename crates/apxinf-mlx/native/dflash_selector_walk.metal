// Single-launch DFlash2 CandidateSelector greedy walk (N_PRED steps, TOPK=16, RANK=256).
//
// Replaces ~70 tiny eager ops with one 256-thread (8 simdgroup) threadgroup launch.
// Each simdgroup scores 2 of the 16 candidates per position over RANK=256 (8 dims/lane).
//
// template args: N_PRED, TOPK, RANK.
// inputs: cand_ids ([N_PRED, TOPK] I32), unary ([N_PRED, TOPK] F32),
//         h_proj ([N_PRED, RANK] BF16), pred_codebook ([V, RANK] BF16),
//         succ_codebook ([V, RANK] BF16), anchor_id ([1] I32).
// outputs: out_ids ([N_PRED] U32).
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint PER_LANE = uint(RANK) / 32u;

    threadgroup float tg_scores[TOPK];
    threadgroup int tg_prev;

    if (sg == 0u && lane == 0u) {
        tg_prev = anchor_id[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pos = 0; pos < N_PRED; ++pos) {
        const size_t prev_off = size_t(tg_prev) * size_t(RANK) + lane * PER_LANE;
        const size_t hp_off = size_t(pos) * size_t(RANK) + lane * PER_LANE;
        float wp[PER_LANE];
        #pragma unroll
        for (uint i = 0u; i < PER_LANE; ++i) {
            const bfloat16_t pv = pred_codebook[prev_off + i];
            const bfloat16_t hv = h_proj[hp_off + i];
            wp[i] = float(bfloat16_t(float(pv) * float(hv)));
        }

        for (uint c = sg; c < uint(TOPK); c += 8u) {
            const int cid = cand_ids[pos * TOPK + int(c)];
            const size_t s_off = size_t(cid) * size_t(RANK) + lane * PER_LANE;
            float acc = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < PER_LANE; ++i) {
                acc += wp[i] * float(succ_codebook[s_off + i]);
            }
            const float edge = float(bfloat16_t(simd_sum(acc)));
            if (lane == 0u) {
                tg_scores[c] = unary[pos * TOPK + int(c)] + edge;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u && lane == 0u) {
            int best_c = 0;
            float best_s = tg_scores[0];
            for (int c = 1; c < TOPK; ++c) {
                if (tg_scores[c] > best_s) {
                    best_s = tg_scores[c];
                    best_c = c;
                }
            }
            const int chosen = cand_ids[pos * TOPK + best_c];
            tg_prev = chosen;
            out_ids[pos] = uint(chosen);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
