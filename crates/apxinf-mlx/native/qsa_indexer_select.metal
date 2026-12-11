// Portions adapted from EngineTailor (MIT), Copyright 2026 Haiyan Qin; see NOTICE.
    constexpr uint TG = 1024;
    constexpr uint SGS = TG / 32;
    const uint n = uint(params[0]);
    const uint ratio = uint(params[1]);
    const uint q_offset = uint(params[2]);
    const uint topk = uint(K);
    const uint per = uint(PER);
    const uint nwords = uint(NW);
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup atomic_uint hist[4][256];
    threadgroup uint flat_hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[PER][SGS];
    threadgroup atomic_uint bitmap[NW];
    threadgroup uint ids[K];
    threadgroup uint word_counts[TG];
    threadgroup uint sg_bases[SGS];

    const device float* row_scores = scores + size_t(row) * size_t(n);

    uint keys[PER];
    for (uint j = 0; j < per; ++j) {
        const uint e = j * TG + tid;
        keys[j] = (e < n) ? apxinf_qsa_select_order_key(row_scores[e]) : 0u;
    }

    uint prefix = 0;
    uint remaining = topk;
    const uint bank = sg & 3u;
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        atomic_store_explicit(&hist[tid >> 8][tid & 255u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < per; ++j) {
            const uint e = j * TG + tid;
            const bool active = e < n && (pass == 0 || (keys[j] >> (shift + 8)) == prefix);
            const uint digit = active ? ((keys[j] >> shift) & 255u) : 256u;
            const uint d0 = simd_broadcast_first(digit);
            if (simd_all(digit == d0)) {
                if (lane == 0 && d0 < 256u) {
                    atomic_fetch_add_explicit(&hist[bank][d0], 32u, memory_order_relaxed);
                }
            } else if (active) {
                atomic_fetch_add_explicit(&hist[bank][digit], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            flat_hist[tid] = atomic_load_explicit(&hist[0][tid], memory_order_relaxed)
                           + atomic_load_explicit(&hist[1][tid], memory_order_relaxed)
                           + atomic_load_explicit(&hist[2][tid], memory_order_relaxed)
                           + atomic_load_explicit(&hist[3][tid], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            uint counts[8];
            uint owned = 0;
            for (uint j = 0; j < 8; ++j) {
                counts[j] = flat_hist[8 * lane + j];
                owned += counts[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + counts[j] >= remaining) {
                        decided[0] = (prefix << 8) | (8 * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    if (tid < nwords) {
        atomic_store_explicit(&bitmap[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint threshold = prefix;
    const uint skip = flat_hist[threshold & 255u] - remaining;

    uint hits = 0;
    if (skip == 0) {
        for (uint j = 0; j < per; ++j) {
            hits |= uint(j * TG + tid < n && keys[j] >= threshold) << j;
        }
    } else {
        uint ties = 0;
        for (uint j = 0; j < per; ++j) {
            const uint tie = uint(j * TG + tid < n && keys[j] == threshold);
            ties |= tie << j;
            const uint simd_ties = simd_sum(tie);
            if (lane == 0) {
                sg_counts[j][sg] = simd_ties;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint carry = 0;
        for (uint j = 0; j < per; ++j) {
            const uint v = sg_counts[j][lane];
            const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
            const uint tie = (ties >> j) & 1u;
            const uint rank = carry + before + simd_prefix_exclusive_sum(tie);
            hits |= uint(j * TG + tid < n && (keys[j] > threshold || (tie && rank >= skip))) << j;
            carry += simd_sum(v);
        }
    }

    for (uint j = 0; j < per; ++j) {
        const uint e = j * TG + tid;
        if (((hits >> j) & 1u) != 0u) {
            atomic_fetch_or_explicit(&bitmap[e >> 5], 1u << (e & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint wcnt = (tid < nwords)
        ? popcount(atomic_load_explicit(&bitmap[tid], memory_order_relaxed))
        : 0u;
    word_counts[tid] = wcnt;
    const uint sg_total = simd_sum(wcnt);
    if (lane == 0) {
        sg_bases[sg] = sg_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint v = sg_bases[lane];
        sg_bases[lane] = simd_prefix_exclusive_sum(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nwords) {
        uint bits = atomic_load_explicit(&bitmap[tid], memory_order_relaxed);
        uint rank = sg_bases[sg] + simd_prefix_exclusive_sum(wcnt);
        while (bits != 0u) {
            const uint b = uint(ctz(bits));
            ids[rank] = tid * 32u + b;
            rank += 1u;
            bits &= bits - 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q_end = q_offset + row + 1u;
    const uint complete = q_end / ratio;
    const uint sel_count = min(complete, topk);
    const bool under_budget = complete <= topk;
    const uint slots = topk * ratio + ratio - 1u;
    for (uint s = tid; s < slots; s += TG) {
        uint idx = 0u;
        bool valid = false;
        if (s < topk * ratio) {
            const uint j = s / ratio;
            const uint off = s - j * ratio;
            valid = j < sel_count;
            const uint id = under_budget ? j : ids[j];
            idx = id * ratio + off;
        } else {
            const uint tok = complete * ratio + (s - topk * ratio);
            valid = tok < q_end;
            idx = tok;
        }
        safe_indices[size_t(row) * size_t(slots) + s] = valid ? int(idx) : 0;
        sel_valid[size_t(row) * size_t(slots) + s] = valid;
    }
