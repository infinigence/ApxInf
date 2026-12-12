    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / uint(HV / HK);

    threadgroup T tq[DK];
    threadgroup T tk[DK];
    threadgroup T tv[DV];
    threadgroup T ty[DV];
    threadgroup float tg_g[1];
    threadgroup T tg_beta[1];

    // Stage 1: conv1d + SiLU + L2 Q/K norm + q_scale + conv state shift + beta + g.
    if (sg < 3) {
        const bool is_q = sg == 0;
        const bool is_k = sg == 1;
        const uint head = (is_q || is_k) ? hk : hv;
        const uint channel_base = is_q ? head * uint(DK)
                           : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
                                   : 2 * uint(HK) * uint(DK) + head * uint(DV));
        const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;

        T activated[4];
        T l2acc = T(0);
        for (uint i = 0; i < 4; ++i) {
            uint channel = channel_base + lane * 4 + i;
            float acc = 0.0f;
            for (uint tap = 0; tap < 3; ++tap) {
                acc += float(conv_state[tap * uint(C) + channel])
                     * float(conv_w[channel * 4 + tap]);
            }
            acc += float(qkv[channel]) * float(conv_w[channel * 4 + 3]);
            const T conv = T(acc);
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
            const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
            activated[i] = act;
            const T sqv = T(float(act) * float(act));
            l2acc = T(float(l2acc) + float(sqv));
            if (write_conv) {
                conv_out[channel] = conv_state[uint(C) + channel];
                conv_out[uint(C) + channel] = conv_state[2 * uint(C) + channel];
                conv_out[2 * uint(C) + channel] = qkv[channel];
            }
        }

        if (is_q || is_k) {
            float tv_sum = apxinf_gdn_l2_row_sum(l2acc);
            const T eps_l2 = T(float(T(tv_sum)) + float(T(1e-6f)));
            const T inv = T(metal::precise::rsqrt(float(eps_l2)));
            for (uint i = 0; i < 4; ++i) {
                const T l2 = T(float(activated[i]) * float(inv));
                if (is_q) {
                    tq[lane * 4 + i] = T(float(l2) * float(q_scale));
                } else {
                    tk[lane * 4 + i] = l2;
                }
            }
        } else {
            for (uint i = 0; i < 4; ++i) {
                tv[lane * 4 + i] = activated[i];
            }
        }
    } else if (sg == 3 && lane == 0) {
        const uint head = hv;
        const T bv = b_in[head];
        const auto by = 1 / (1 + metal::precise::exp(metal::abs(bv)));
        tg_beta[0] = T((bv < T(0)) ? by : 1 - by);

        const T apd = T(float(a_in[head]) + float(dt_bias[head]));
        const T sp = apxinf_gdn_softplus(apd);
        float ea = metal::precise::exp(float(A_log[head]));
        tg_g[0] = metal::precise::exp(-(ea * float(sp)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: Exact FourValues recurrence (two 4-row float4 groups per simdgroup,
    // 16 simdgroups * 8 = 128 value rows per head, 32-lane simd_sum over Dk=128).
    {
        const float decay = tg_g[0];
        const float beta_v = float(tg_beta[0]);
        float k_lane[4];
        float q_lane[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint dk = 4 * lane + i;
            k_lane[i] = float(tk[dk]);
            q_lane[i] = float(tq[dk]);
        }

        for (uint grp = 0; grp < 2; ++grp) {
            const uint dv = sg * 8 + grp * 4;
            float4 s[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                uint dk = 4 * lane + i;
                s[i] = float4(
                    state_in[(hv * uint(DV) + dv) * uint(DK) + dk],
                    state_in[(hv * uint(DV) + dv + 1) * uint(DK) + dk],
                    state_in[(hv * uint(DV) + dv + 2) * uint(DK) + dk],
                    state_in[(hv * uint(DV) + dv + 3) * uint(DK) + dk]
                );
            }
            float4 kv = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                s[i] = s[i] * decay;
                kv += s[i] * k_lane[i];
            }
            kv = simd_sum(kv);
            float4 value = float4(tv[dv], tv[dv + 1], tv[dv + 2], tv[dv + 3]);
            float4 delta = (value - kv) * beta_v;
            float4 out_v = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                s[i] = s[i] + k_lane[i] * delta;
                out_v += s[i] * q_lane[i];
            }
            out_v = simd_sum(out_v);
            if (lane == 0) {
                ty[dv]     = T(out_v.x);
                ty[dv + 1] = T(out_v.y);
                ty[dv + 2] = T(out_v.z);
                ty[dv + 3] = T(out_v.w);
            }
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                uint dk = 4 * lane + i;
                state_out[(hv * uint(DV) + dv) * uint(DK) + dk]     = s[i].x;
                state_out[(hv * uint(DV) + dv + 1) * uint(DK) + dk] = s[i].y;
                state_out[(hv * uint(DV) + dv + 2) * uint(DK) + dk] = s[i].z;
                state_out[(hv * uint(DV) + dv + 3) * uint(DK) + dk] = s[i].w;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: RMSNorm + FP32 sigmoid(z) gate.
    if (sg == 0) {
        uint base = hv * uint(DV) + lane * 4;
        float xs[4];
        float sumsq = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            xs[i] = float(ty[lane * 4 + i]);
            sumsq += xs[i] * xs[i];
        }
        sumsq = simd_sum(sumsq);
        float inv = metal::precise::rsqrt(sumsq / float(DV) + float(eps));
        for (uint i = 0; i < 4; ++i) {
            const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
            float zv = float(z[base + i]);
            float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zv)));
            float sig = zv < 0.0f ? sy : 1.0f - sy;
            out[base + i] = T(float(normed) * sig);
        }
    }
