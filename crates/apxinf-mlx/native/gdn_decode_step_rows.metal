// Single-launch multi-row bit-exact Gated DeltaNet verify step (M in 1..=16).
//
// Loads `state_in[hv, DV, DK]` ONCE from DRAM into registers (`float4 s0[4], s1[4]`),
// then loops `r = 0..M` running exact M=1 Stage 1 (conv1d + SiLU + L2 Q/K norm +
// q_scale + beta/g), Stage 2 (FourValues recurrence in registers + write `row_states[r]`),
// and Stage 3 (RMSNorm + FP32 sigmoid(z) gate). Also emits `conv_input` and `conv_out`
// for O(1) speculative rollback without an extra concat kernel.
//
// template args: T, HK, HV, DK, DV, C, M, QKV_Z_STRIDE.
// inputs: qkv_z, b_in, a_in, conv_state, conv_w, q_scale, A_log, dt_bias, state_in, norm_w, eps.
// outputs: conv_out, conv_input, state_out, row_states, out.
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

    // Preload conv weights for sg < 3 and materialize conv_input + conv_out once.
    const bool is_q = sg == 0;
    const bool is_k = sg == 1;
    const uint head_c = (is_q || is_k) ? hk : hv;
    const uint channel_base = is_q ? head_c * uint(DK)
                       : (is_k ? uint(HK) * uint(DK) + head_c * uint(DK)
                               : 2 * uint(HK) * uint(DK) + head_c * uint(DV));
    const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;

    float cw[4][4];
    if (sg < 3) {
        for (uint i = 0; i < 4; ++i) {
            const uint channel = channel_base + lane * 4 + i;
            for (uint tap = 0; tap < 4; ++tap) {
                cw[i][tap] = float(conv_w[channel * 4 + tap]);
            }
            if (write_conv) {
                for (uint t = 0; t < 3; ++t) {
                    conv_input[size_t(t) * size_t(C) + channel] =
                        conv_state[size_t(t) * size_t(C) + channel];
                }
                for (int r = 0; r < M; ++r) {
                    conv_input[size_t(3 + r) * size_t(C) + channel] =
                        qkv_z[size_t(r) * size_t(QKV_Z_STRIDE) + channel];
                }
                for (uint t = 0; t < 3; ++t) {
                    const int src = M - 3 + int(t);
                    conv_out[size_t(t) * size_t(C) + channel] = (src < 0)
                        ? conv_state[size_t(3 + src) * size_t(C) + channel]
                        : qkv_z[size_t(src) * size_t(QKV_Z_STRIDE) + channel];
                }
            }
        }
    }

    // Load recurrent state ONCE into registers for both 4-row groups (dv0 = sg*8, dv1 = sg*8+4).
    const uint dv0 = sg * 8;
    const uint dv1 = sg * 8 + 4;
    float4 s0[4];
    float4 s1[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint dk = 4 * lane + i;
        s0[i] = float4(
            state_in[(hv * uint(DV) + dv0) * uint(DK) + dk],
            state_in[(hv * uint(DV) + dv0 + 1) * uint(DK) + dk],
            state_in[(hv * uint(DV) + dv0 + 2) * uint(DK) + dk],
            state_in[(hv * uint(DV) + dv0 + 3) * uint(DK) + dk]
        );
        s1[i] = float4(
            state_in[(hv * uint(DV) + dv1) * uint(DK) + dk],
            state_in[(hv * uint(DV) + dv1 + 1) * uint(DK) + dk],
            state_in[(hv * uint(DV) + dv1 + 2) * uint(DK) + dk],
            state_in[(hv * uint(DV) + dv1 + 3) * uint(DK) + dk]
        );
    }

    const float ea = metal::precise::exp(float(A_log[hv]));
    const T dt_b = dt_bias[hv];
    const T q_sc = q_scale;
    const float eps_v = float(eps);

    for (int r = 0; r < M; ++r) {
        // Stage 1: conv1d + SiLU + L2 Q/K norm + q_scale + beta + g.
        if (sg < 3) {
            T activated[4];
            T l2acc = T(0);
            for (uint i = 0; i < 4; ++i) {
                const uint channel = channel_base + lane * 4 + i;
                float acc = 0.0f;
                for (int tap = 0; tap < 4; ++tap) {
                    const int src = r - (3 - tap);
                    const T val = (src < 0)
                        ? conv_state[size_t(3 + src) * size_t(C) + channel]
                        : qkv_z[size_t(src) * size_t(QKV_Z_STRIDE) + channel];
                    acc += float(val) * cw[i][tap];
                }
                const T conv = T(acc);
                const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
                const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
                activated[i] = act;
                const T sqv = T(float(act) * float(act));
                l2acc = T(float(l2acc) + float(sqv));
            }

            if (is_q || is_k) {
                float tv_sum = apxinf_gdn_l2_row_sum(l2acc);
                const T eps_l2 = T(float(T(tv_sum)) + float(T(1e-6f)));
                const T inv = T(metal::precise::rsqrt(float(eps_l2)));
                for (uint i = 0; i < 4; ++i) {
                    const T l2 = T(float(activated[i]) * float(inv));
                    if (is_q) {
                        tq[lane * 4 + i] = T(float(l2) * float(q_sc));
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
            const T bv = b_in[size_t(r) * size_t(HV) + hv];
            const auto by = 1 / (1 + metal::precise::exp(metal::abs(bv)));
            tg_beta[0] = T((bv < T(0)) ? by : 1 - by);

            const T apd = T(float(a_in[size_t(r) * size_t(HV) + hv]) + float(dt_b));
            const T sp = apxinf_gdn_softplus(apd);
            tg_g[0] = metal::precise::exp(-(ea * float(sp)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2: Exact FourValues recurrence in registers.
        {
            const float decay = tg_g[0];
            const float beta_v = float(tg_beta[0]);
            float k_lane[4];
            float q_lane[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const uint dk = 4 * lane + i;
                k_lane[i] = float(tk[dk]);
                q_lane[i] = float(tq[dk]);
            }

            const size_t row_hv_base = (size_t(r) * size_t(HV) + hv) * size_t(DV);

            // Group 0: dv0..dv0+3
            {
                float4 kv = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    s0[i] = s0[i] * decay;
                    kv += s0[i] * k_lane[i];
                }
                kv = simd_sum(kv);
                const float4 value = float4(tv[dv0], tv[dv0 + 1], tv[dv0 + 2], tv[dv0 + 3]);
                const float4 delta = (value - kv) * beta_v;
                float4 out_v = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    s0[i] = s0[i] + k_lane[i] * delta;
                    out_v += s0[i] * q_lane[i];
                }
                out_v = simd_sum(out_v);
                if (lane == 0) {
                    ty[dv0]     = T(out_v.x);
                    ty[dv0 + 1] = T(out_v.y);
                    ty[dv0 + 2] = T(out_v.z);
                    ty[dv0 + 3] = T(out_v.w);
                }
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    const uint dk = 4 * lane + i;
                    row_states[(row_hv_base + dv0) * uint(DK) + dk]     = s0[i].x;
                    row_states[(row_hv_base + dv0 + 1) * uint(DK) + dk] = s0[i].y;
                    row_states[(row_hv_base + dv0 + 2) * uint(DK) + dk] = s0[i].z;
                    row_states[(row_hv_base + dv0 + 3) * uint(DK) + dk] = s0[i].w;
                    if (r == M - 1) {
                        state_out[(hv * uint(DV) + dv0) * uint(DK) + dk]     = s0[i].x;
                        state_out[(hv * uint(DV) + dv0 + 1) * uint(DK) + dk] = s0[i].y;
                        state_out[(hv * uint(DV) + dv0 + 2) * uint(DK) + dk] = s0[i].z;
                        state_out[(hv * uint(DV) + dv0 + 3) * uint(DK) + dk] = s0[i].w;
                    }
                }
            }

            // Group 1: dv1..dv1+3
            {
                float4 kv = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    s1[i] = s1[i] * decay;
                    kv += s1[i] * k_lane[i];
                }
                kv = simd_sum(kv);
                const float4 value = float4(tv[dv1], tv[dv1 + 1], tv[dv1 + 2], tv[dv1 + 3]);
                const float4 delta = (value - kv) * beta_v;
                float4 out_v = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    s1[i] = s1[i] + k_lane[i] * delta;
                    out_v += s1[i] * q_lane[i];
                }
                out_v = simd_sum(out_v);
                if (lane == 0) {
                    ty[dv1]     = T(out_v.x);
                    ty[dv1 + 1] = T(out_v.y);
                    ty[dv1 + 2] = T(out_v.z);
                    ty[dv1 + 3] = T(out_v.w);
                }
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    const uint dk = 4 * lane + i;
                    row_states[(row_hv_base + dv1) * uint(DK) + dk]     = s1[i].x;
                    row_states[(row_hv_base + dv1 + 1) * uint(DK) + dk] = s1[i].y;
                    row_states[(row_hv_base + dv1 + 2) * uint(DK) + dk] = s1[i].z;
                    row_states[(row_hv_base + dv1 + 3) * uint(DK) + dk] = s1[i].w;
                    if (r == M - 1) {
                        state_out[(hv * uint(DV) + dv1) * uint(DK) + dk]     = s1[i].x;
                        state_out[(hv * uint(DV) + dv1 + 1) * uint(DK) + dk] = s1[i].y;
                        state_out[(hv * uint(DV) + dv1 + 2) * uint(DK) + dk] = s1[i].z;
                        state_out[(hv * uint(DV) + dv1 + 3) * uint(DK) + dk] = s1[i].w;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 3: RMSNorm + FP32 sigmoid(z) gate.
        if (sg == 0) {
            const size_t out_base = size_t(r) * size_t(HV * DV) + hv * uint(DV) + lane * 4;
            const size_t z_base = size_t(r) * size_t(QKV_Z_STRIDE) + size_t(C) + hv * uint(DV) + lane * 4;
            float xs[4];
            float sumsq = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                xs[i] = float(ty[lane * 4 + i]);
                sumsq += xs[i] * xs[i];
            }
            sumsq = simd_sum(sumsq);
            const float inv = metal::precise::rsqrt(sumsq / float(DV) + eps_v);
            for (uint i = 0; i < 4; ++i) {
                const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
                const float zv = float(qkv_z[z_base + i]);
                const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zv)));
                const float sig = zv < 0.0f ? sy : 1.0f - sy;
                out[out_base + i] = T(float(normed) * sig);
            }
        }
        if (r + 1 < M) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
