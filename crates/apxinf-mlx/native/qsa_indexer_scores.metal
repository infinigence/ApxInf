    uint M = uint(params[0]);
    uint N = uint(params[1]);
    uint ratio = uint(params[2]);
    uint q_offset = uint(params[3]);
    uint sg_x = threadgroup_position_in_grid.x;
    uint sg_y = threadgroup_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;

    threadgroup bfloat sq[8 * 128];
    threadgroup bfloat sk[8 * 128];
    threadgroup float so[8 * 8];

    uint row0 = sg_y * 2;
    uint col0 = sg_x * 8;

    for (uint idx = lane; idx < 8 * 128; idx += 32) {
        uint r = idx / 128;
        uint d = idx % 128;
        uint q_row = row0 + (r / 4);
        uint q_h = r % 4;
        sq[idx] = (q_row < M) ? q[(q_h * M + q_row) * 128 + d] : bfloat(0.0f);
        uint c = col0 + r;
        sk[idx] = (c < N) ? k[c * 128 + d] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint d0 = 0; d0 < 128; d0 += 8) {
        simdgroup_bfloat8x8 ma, mb;
        simdgroup_load(ma, sq + d0, 128);
        simdgroup_load(mb, sk + d0, 128, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }
    simdgroup_store(acc, so, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 16) {
        uint dr = lane / 8;
        uint dc = lane % 8;
        uint r = row0 + dr;
        uint c = col0 + dc;
        if (r < M && c < N) {
            uint valid_blocks = (q_offset + r + 1) / ratio;
            if (c < valid_blocks) {
                float s = max(so[(dr * 4 + 0) * 8 + dc], 0.0f)
                        + max(so[(dr * 4 + 1) * 8 + dc], 0.0f)
                        + max(so[(dr * 4 + 2) * 8 + dc], 0.0f)
                        + max(so[(dr * 4 + 3) * 8 + dc], 0.0f);
                out[r * N + c] = s / sqrt(128.0f);
            } else {
                out[r * N + c] = -FLT_MAX;
            }
        }
    }
