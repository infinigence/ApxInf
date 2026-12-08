    constexpr uint TG = 1024;
    const uint n = uint(order_keys_shape[0]);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup atomic_uint hist[4][256];
    threadgroup uint flat_hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[PER][TG / 32];

    uint keys[PER];
    for (uint j = 0; j < PER; ++j) {
        const uint e = j * TG + tid;
        keys[j] = e < n ? order_keys[e] : 0u;
    }

    uint prefix = 0;
    uint remaining = K;
    const uint bank = sg & 3u;
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        atomic_store_explicit(&hist[tid >> 8][tid & 255u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < PER; ++j) {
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

    const uint threshold = prefix;
    const uint skip = flat_hist[threshold & 255u] - remaining;

    uint hits = 0;
    if (skip == 0) {
        for (uint j = 0; j < PER; ++j) {
            hits |= uint(j * TG + tid < n && keys[j] >= threshold) << j;
        }
    } else {
        uint ties = 0;
        for (uint j = 0; j < PER; ++j) {
            const uint tie = uint(j * TG + tid < n && keys[j] == threshold);
            ties |= tie << j;
            const uint simd_ties = simd_sum(tie);
            if (lane == 0) {
                sg_counts[j][sg] = simd_ties;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint carry = 0;
        for (uint j = 0; j < PER; ++j) {
            const uint v = sg_counts[j][lane];
            const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
            const uint tie = (ties >> j) & 1u;
            const uint rank = carry + before + simd_prefix_exclusive_sum(tie);
            hits |= uint(j * TG + tid < n && (keys[j] > threshold || (tie && rank >= skip))) << j;
            carry += simd_sum(v);
        }
    }

    for (uint j = 0; j < PER; ++j) {
        const uint e = j * TG + tid;
        if (e < n) {
            const bool hit = (hits >> j) & 1u;
            for (uint r = 0; r < R; ++r) {
                mask[e * R + r] = hit;
            }
        }
    }
    const uint tail = uint(tail_arr[0]);
    if (tid < tail) {
        mask[n * R + tid] = true;
    }
