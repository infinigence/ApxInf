// Portions adapted from EngineTailor (MIT), Copyright 2026 Haiyan Qin; see NOTICE.
    // Fused sparse-GQA prefill QK^T: on-the-fly gather of the selected key rows
    // into a 16x32x16 matmul2d operand tile, FP32 accumulation, /sqrt(256) and
    // the validity mask. No [1, kv_heads, chunk_len, S, head_dim] buffer is
    // materialized.
    //
    // The per-element reduction order is the one MLX 0.32.4 runs for this shape
    // (`steel_gemm_fused_nax_nt_float32_float32_bm128_bn64_bk512_wm4_wn2`):
    // each output element accumulates over K = 256 in sixteen 16-wide
    // `matmul2d(16, 32, 16, false, true, relaxed)` steps in increasing k, with
    // the M rows past G zero-padded exactly as `NAXTile::load_safe` pads them.
    const uint S = uint(params[0]);
    const uint key_len = uint(params[1]);
    const uint chunk_len = uint(params[2]);
    const uint q0 = uint(params[3]);

    const uint tg_s0 = threadgroup_position_in_grid.x * 128;
    const uint bh = threadgroup_position_in_grid.y;
    const uint t = bh / 2;
    const uint h = bh % 2;
    if (tg_s0 >= S || t >= chunk_len) return;

    const uint lid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup bfloat tg_q[8 * 256];
    threadgroup int tg_idx[128];
    threadgroup uchar tg_val[128];

    const size_t q_head_stride = size_t(q_in_strides[1]);
    const size_t q_tok_stride = size_t(q_in_strides[2]);
    const size_t q_d_stride = size_t(q_in_strides[3]);
    const size_t idx_row_stride = size_t(safe_indices_strides[1]);
    const size_t idx_s_stride = size_t(safe_indices_strides[2]);
    const size_t val_row_stride = size_t(sel_valid_strides[1]);
    const size_t val_s_stride = size_t(sel_valid_strides[2]);

    // Stage Q[t, h, 0..8, 0..256] once per 128 selected columns.
    for (uint v = lid; v < 8 * 64; v += 128) {
        const uint g = v / 64;
        const uint d4 = (v % 64) * 4;
        const device bfloat* qsrc =
            q_in + size_t(h * 8 + g) * q_head_stride + size_t(q0 + t) * q_tok_stride;
        if (q_d_stride == 1) {
            *(threadgroup bfloat4*)(tg_q + g * 256 + d4) = *(const device bfloat4*)(qsrc + d4);
        } else {
            for (uint ic = 0; ic < 4; ++ic) {
                tg_q[g * 256 + d4 + ic] = qsrc[(d4 + ic) * q_d_stride];
            }
        }
    }

    // Load the 128 gathered key indices and validity flags once per threadgroup.
    {
        const uint s = tg_s0 + lid;
        if (s < S) {
            tg_idx[lid] = safe_indices[size_t(t) * idx_row_stride + size_t(s) * idx_s_stride];
            tg_val[lid] = sel_valid[size_t(t) * val_row_stride + size_t(s) * val_s_stride];
        } else {
            tg_idx[lid] = 0;
            tg_val[lid] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint s0 = tg_s0 + sg * 32;
    if (s0 >= S) return;

    // BaseNAXFrag::get_coord() layout for a 16x16 fragment (2 rows x 4 cols per lane).
    const ushort qid = lane >> 2;
    const ushort fm = ((qid & 4) | ((lane >> 1) & 3));
    const ushort fn = ((qid & 2) | (lane & 1)) * 4;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<float, float, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<float, float, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    for (short i = 0; i < 16; ++i) {
        ct_c[i] = 0.0f;
    }

    const size_t k_head_stride = size_t(live_keys_strides[1]);
    const size_t k_tok_stride = size_t(live_keys_strides[2]);
    const size_t k_d_stride = size_t(live_keys_strides[3]);
    const device bfloat* k_head = live_keys + size_t(h) * k_head_stride;
    const uint sg_base = sg * 32;

    for (uint k0 = 0; k0 < 256; k0 += 16) {
        // A: 16x16 of the staged queries (rows 0..8, rows 8..15 zero-padded).
        for (short ir = 0; ir < 2; ++ir) {
            const uint g = fm + ir * 8;
            if (g < 8) {
                const bfloat4 qv = *(const threadgroup bfloat4*)(tg_q + g * 256 + k0 + fn);
                ct_a[ir * 4 + 0] = float(qv.x);
                ct_a[ir * 4 + 1] = float(qv.y);
                ct_a[ir * 4 + 2] = float(qv.z);
                ct_a[ir * 4 + 3] = float(qv.w);
            } else {
                for (short ic = 0; ic < 4; ++ic) {
                    ct_a[ir * 4 + ic] = 0.0f;
                }
            }
        }

        // B (transpose_b = true): two 16x16 key tiles gathered on the fly.
        for (short nb = 0; nb < 2; ++nb) {
            for (short ir = 0; ir < 2; ++ir) {
                const uint sr = nb * 16 + fm + ir * 8;
                if (s0 + sr < S) {
                    const uint tok = uint(tg_idx[sg_base + sr]);
                    const device bfloat* krow = k_head + size_t(tok) * k_tok_stride;
                    if (k_d_stride == 1) {
                        const bfloat4 kv = *(const device bfloat4*)(krow + k0 + fn);
                        ct_b[nb * 8 + ir * 4 + 0] = float(kv.x);
                        ct_b[nb * 8 + ir * 4 + 1] = float(kv.y);
                        ct_b[nb * 8 + ir * 4 + 2] = float(kv.z);
                        ct_b[nb * 8 + ir * 4 + 3] = float(kv.w);
                    } else {
                        for (short ic = 0; ic < 4; ++ic) {
                            ct_b[nb * 8 + ir * 4 + ic] = float(krow[(k0 + fn + ic) * k_d_stride]);
                        }
                    }
                } else {
                    for (short ic = 0; ic < 4; ++ic) {
                        ct_b[nb * 8 + ir * 4 + ic] = 0.0f;
                    }
                }
            }
        }

        gemm_op.run(ct_a, ct_b, ct_c);
    }

    // Epilogue: /sqrt(256) = 16.0f, then the validity mask to f32::MIN.
    device float* out_base = scores_out + size_t(bh) * 8 * S;
    {
        #pragma clang fp contract(off)
        for (short nb = 0; nb < 2; ++nb) {
            for (short ir = 0; ir < 2; ++ir) {
                const uint g = fm + ir * 8;
                if (g < 8) {
                    for (short ic = 0; ic < 4; ++ic) {
                        const uint sr = nb * 16 + fn + ic;
                        if (s0 + sr < S) {
                            const float val = ct_c[nb * 8 + ir * 4 + ic] / 16.0f;
                            out_base[size_t(g) * S + s0 + sr] =
                                tg_val[sg_base + sr] ? val : (-FLT_MAX);
                        }
                    }
                }
            }
        }
    }
