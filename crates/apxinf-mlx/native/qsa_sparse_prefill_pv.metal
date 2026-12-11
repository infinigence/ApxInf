// Portions adapted from EngineTailor (MIT), Copyright 2026 Haiyan Qin; see NOTICE.
    // Fused sparse-GQA prefill PV: on-the-fly gather of the selected value rows
    // into a 16x32x16 matmul2d operand tile, FP32 accumulation and a single
    // BF16 rounding, written straight into [1, heads, chunk_len, head_dim].
    //
    // The reduction order is the one MLX 0.32.4 runs for this shape
    // (`steel_gemm_fused_nax_nn_bfloat16_bfloat16_bm128_bn64_bk512_wm4_wn2`):
    // sixteen-wide `matmul2d(16, 32, 16, false, false, relaxed)` steps in
    // increasing k, the M rows past G zero-padded, and the k tail past S
    // zero-padded as `NAXTile::load_safe` pads it.
    const uint S = uint(params[0]);
    const uint key_len = uint(params[1]);
    const uint chunk_len = uint(params[2]);

    const uint tg_d0 = threadgroup_position_in_grid.x * 128;
    const uint bh = threadgroup_position_in_grid.y;
    const uint t = bh / 2;
    const uint h = bh % 2;
    if (tg_d0 >= 256 || t >= chunk_len) return;

    const uint lid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint d0 = tg_d0 + sg * 32;

    const ushort qid = lane >> 2;
    const ushort fm = ((qid & 4) | ((lane >> 1) & 3));
    const ushort fn = ((qid & 2) | (lane & 1)) * 4;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    for (short i = 0; i < 16; ++i) {
        ct_c[i] = 0.0f;
    }

    const device bfloat* p_base = probs_in + size_t(bh) * 8 * S;
    const size_t v_head_stride = size_t(live_values_strides[1]);
    const size_t v_tok_stride = size_t(live_values_strides[2]);
    const size_t v_d_stride = size_t(live_values_strides[3]);
    const device bfloat* v_head = live_values + size_t(h) * v_head_stride;
    const size_t idx_row_stride = size_t(safe_indices_strides[1]);
    const size_t idx_s_stride = size_t(safe_indices_strides[2]);
    const device int* idx_row = safe_indices + size_t(t) * idx_row_stride;

    threadgroup int tg_idx[64];
    threadgroup bfloat tg_probs[8 * 64];

    for (uint s_blk = 0; s_blk < S; s_blk += 64) {
        if (lid < 64) {
            const uint s = s_blk + lid;
            tg_idx[lid] = (s < S) ? idx_row[size_t(s) * idx_s_stride] : 0;
        }
        for (uint idx = lid; idx < 8 * 64; idx += 128) {
            const uint g = idx / 64;
            const uint ds = idx % 64;
            const uint s = s_blk + ds;
            tg_probs[idx] = (s < S) ? p_base[size_t(g) * S + s] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sub = 0; sub < 64; sub += 16) {
            const uint s0 = s_blk + sub;
            if (s0 >= S) break;

            // A: 16x16 BF16 probability tile (rows 0..8, rows 8..15 zero-padded).
            for (short ir = 0; ir < 2; ++ir) {
                const uint g = fm + ir * 8;
                if (g < 8) {
                    const bfloat4 pv = *(const threadgroup bfloat4*)(tg_probs + g * 64 + sub + fn);
                    ct_a[ir * 4 + 0] = pv.x;
                    ct_a[ir * 4 + 1] = pv.y;
                    ct_a[ir * 4 + 2] = pv.z;
                    ct_a[ir * 4 + 3] = pv.w;
                } else {
                    for (short ic = 0; ic < 4; ++ic) {
                        ct_a[ir * 4 + ic] = bfloat(0.0f);
                    }
                }
            }

            // B (transpose_b = false): two 16x16 value tiles gathered on the fly.
            for (short ir = 0; ir < 2; ++ir) {
                const uint sr = fm + ir * 8;
                if (s0 + sr < S) {
                    const uint tok = uint(tg_idx[sub + sr]);
                    const device bfloat* vrow = v_head + size_t(tok) * v_tok_stride;
                    if (v_d_stride == 1) {
                        const bfloat4 v0 = *(const device bfloat4*)(vrow + d0 + fn);
                        const bfloat4 v1 = *(const device bfloat4*)(vrow + d0 + 16 + fn);
                        ct_b[ir * 4 + 0] = v0.x;
                        ct_b[ir * 4 + 1] = v0.y;
                        ct_b[ir * 4 + 2] = v0.z;
                        ct_b[ir * 4 + 3] = v0.w;
                        ct_b[8 + ir * 4 + 0] = v1.x;
                        ct_b[8 + ir * 4 + 1] = v1.y;
                        ct_b[8 + ir * 4 + 2] = v1.z;
                        ct_b[8 + ir * 4 + 3] = v1.w;
                    } else {
                        for (short ic = 0; ic < 4; ++ic) {
                            ct_b[ir * 4 + ic] = vrow[(d0 + fn + ic) * v_d_stride];
                            ct_b[8 + ir * 4 + ic] = vrow[(d0 + 16 + fn + ic) * v_d_stride];
                        }
                    }
                } else {
                    for (short ic = 0; ic < 4; ++ic) {
                        ct_b[ir * 4 + ic] = bfloat(0.0f);
                        ct_b[8 + ir * 4 + ic] = bfloat(0.0f);
                    }
                }
            }

            gemm_op.run(ct_a, ct_b, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write directly to [1, heads, chunk_len, head_dim] (fusing the final
    // reshape and transpose, which move data only).
    for (short nb = 0; nb < 2; ++nb) {
        for (short ir = 0; ir < 2; ++ir) {
            const uint g = fm + ir * 8;
            if (g < 8) {
                device bfloat* orow =
                    out_arr + (size_t(h * 8 + g) * size_t(chunk_len) + t) * 256 + d0 + nb * 16 + fn;
                const bfloat4 ov = bfloat4(
                    bfloat(ct_c[nb * 8 + ir * 4 + 0]),
                    bfloat(ct_c[nb * 8 + ir * 4 + 1]),
                    bfloat(ct_c[nb * 8 + ir * 4 + 2]),
                    bfloat(ct_c[nb * 8 + ir * 4 + 3]));
                *(device bfloat4*)orow = ov;
            }
        }
    }
