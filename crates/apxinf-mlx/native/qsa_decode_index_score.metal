    constexpr int N_READS = 4;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg = threadgroup_position_in_grid.x;
    const uint n_blocks = uint(pooled_keys_shape[0]);

    threadgroup bfloat16_t q_norm[4][128];
    threadgroup float q_rot[4][128];

    // Exact MLX rms_single_row<float, 4> for D=128 (1 simdgroup per query head).
    {
        const device bfloat16_t* x = qk_raw + sg * 128 + lane * N_READS;
        const device float* w = q_scale + lane * N_READS;
        float acc = 0.0f;
        float tx[N_READS];
        #pragma unroll
        for (int i = 0; i < N_READS; ++i) {
            tx[i] = float(x[i]);
            acc += tx[i] * tx[i];
        }
        acc = simd_sum(acc);
        const float inv = metal::precise::rsqrt(acc / 128.0f + eps[0]);
        #pragma unroll
        for (int i = 0; i < N_READS; ++i) {
            q_norm[sg][lane * N_READS + i] = bfloat16_t(w[i] * (tx[i] * inv));
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
        const float pos = float(pos_id[0]);
        const float angle = pos * float(inv_freq[lane]);
        const float c = metal::cos(angle);
        const float s = metal::sin(angle);
        const float xv = float(q_norm[sg][lane]);
        const float xp = float(q_norm[sg][lane + 32]);
        q_rot[sg][lane] = float(bfloat16_t(xv * c - xp * s));
        q_rot[sg][lane + 32] = float(bfloat16_t(xp * c + xv * s));
        q_rot[sg][64 + lane] = float(q_norm[sg][64 + lane]);
        q_rot[sg][96 + lane] = float(q_norm[sg][96 + lane]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = tg * 4 + sg;
    if (b >= n_blocks) return;

    const device bfloat16_t* pk = pooled_keys + (size_t)b * 128 + lane * N_READS;
    float kv[N_READS];
    #pragma unroll
    for (int i = 0; i < N_READS; ++i) {
        kv[i] = float(pk[i]);
    }

    float hs[4];
    const uint k0 = lane * N_READS;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float dot = q_rot[h][k0] * kv[0]
                  + q_rot[h][k0 + 1] * kv[1]
                  + q_rot[h][k0 + 2] * kv[2]
                  + q_rot[h][k0 + 3] * kv[3];
        hs[h] = simd_sum(dot);
    }

    if (lane == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float v = hs[h];
            total = (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f)) + total;
        }
        const float sc = metal::precise::divide(total, divisor[0]);
        order_keys[b] = apxinf_qsa_order_key(sc);
    }
