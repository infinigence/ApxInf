// Portions adapted from EngineTailor (MIT), Copyright 2026 Haiyan Qin; see NOTICE.
    // Shared-key tiled variant of the FP32 QSA block-indexer scorer.
    //
    // One 128-thread threadgroup (4 simdgroups) owns ROWS query rows x 32 key
    // columns. The staged 32 x 128 BF16 key tile is shared by all four
    // simdgroups, and each simdgroup accumulates ROWS / 2 row pairs against its
    // own 8-column strip. The MMA sequence per accumulator is identical to the
    // untiled kernel: sixteen `simdgroup_bfloat8x8 -> simdgroup_float8x8`
    // multiply-accumulates over D in 8-wide steps, then the same four-head
    // ReLU sum in the same order and the same `sqrt(128.0f)` division.
    constexpr uint ROWS = uint(ROWS_T);
    constexpr uint COLS = 32;
    constexpr uint SGS = 4;
    const uint M = uint(params[0]);
    const uint N = uint(params[1]);
    const uint ratio = uint(params[2]);
    const uint q_offset = uint(params[3]);
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint tg_y = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup bfloat sq[ROWS * 4 * 128];
    threadgroup bfloat sk[COLS * 128];
    threadgroup float so[SGS][8 * 8];

    const uint row0 = tg_y * ROWS;
    const uint col0 = tg_x * COLS;

    for (uint idx = tid; idx < ROWS * 4 * 128; idx += SGS * 32) {
        const uint r = idx / 128;
        const uint d = idx % 128;
        const uint q_row = row0 + (r / 4);
        const uint q_h = r % 4;
        sq[idx] = (q_row < M) ? q[(q_h * M + q_row) * 128 + d] : bfloat(0.0f);
    }
    for (uint idx = tid; idx < COLS * 128; idx += SGS * 32) {
        const uint r = idx / 128;
        const uint d = idx % 128;
        const uint c = col0 + r;
        sk[idx] = (c < N) ? k[c * 128 + d] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint a = 0; a < ROWS / 2; ++a) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0; d0 < 128; d0 += 8) {
            simdgroup_bfloat8x8 ma, mb;
            simdgroup_load(ma, sq + (a * 8) * 128 + d0, 128);
            simdgroup_load(mb, sk + (sg * 8) * 128 + d0, 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        simdgroup_store(acc, so[sg], 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16) {
            const uint dr = lane / 8;
            const uint dc = lane % 8;
            const uint r = row0 + a * 2 + dr;
            const uint c = col0 + sg * 8 + dc;
            if (r < M && c < N) {
                const uint valid_blocks = (q_offset + r + 1) / ratio;
                if (c < valid_blocks) {
                    const float s = max(so[sg][(dr * 4 + 0) * 8 + dc], 0.0f)
                                  + max(so[sg][(dr * 4 + 1) * 8 + dc], 0.0f)
                                  + max(so[sg][(dr * 4 + 2) * 8 + dc], 0.0f)
                                  + max(so[sg][(dr * 4 + 3) * 8 + dc], 0.0f);
                    out[r * N + c] = s / sqrt(128.0f);
                } else {
                    out[r * N + c] = -FLT_MAX;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
