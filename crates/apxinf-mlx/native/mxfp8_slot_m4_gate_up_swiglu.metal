// Multi-row deduplicated MXFP8 gate+up+SwiGLU (slot_m4, zero dynamic-index spill):
// loads each unique expert's MXFP8 gate and up weights ONCE from DRAM and
// accumulates up to 4 resident token activations in scalar registers with exact
// M=1 reduction and BF16 SwiGLU epilogue.
//
// template args: K, NI, NSG, RPS, TOPK.
// inputs: x, w_gate, s_gate, w_up, s_up, b_expert, b_count, b_rows, b_slots, num_buckets.
// outputs: y.
    constexpr int SIMD_SIZE = 32;
    constexpr int VALUES_PER_THREAD = 8;
    constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
    constexpr int SCALE_STEP_PER_THREAD = 32 / VALUES_PER_THREAD;
    constexpr int ROWS_PER_TG = NSG * RPS;

    const uint b = threadgroup_position_in_grid.z;
    if (b >= num_buckets[0]) return;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint tg_y = threadgroup_position_in_grid.y;
    const int out_row = int(tg_y) * ROWS_PER_TG + int(simd_gid) * RPS;

    const uint cnt = b_count[b];
    const size_t expert = size_t(b_expert[b]);
    const uint r0 = b_rows[b * 4u + 0u];
    const uint r1 = b_rows[b * 4u + 1u];
    const uint r2 = b_rows[b * 4u + 2u];
    const uint r3 = b_rows[b * 4u + 3u];
    const uint s0 = b_slots[b * 4u + 0u];
    const uint s1 = b_slots[b * 4u + 1u];
    const uint s2 = b_slots[b * 4u + 2u];
    const uint s3 = b_slots[b * 4u + 3u];

    const size_t in_vec_size_w = size_t(K);
    const size_t in_vec_size_g = size_t(K / 32);
    const size_t expert_w_off = expert * (size_t(NI) * in_vec_size_w);
    const size_t expert_s_off = expert * (size_t(NI) * in_vec_size_g);

    const device uint8_t* wg = (const device uint8_t*)w_gate
        + expert_w_off + size_t(out_row) * in_vec_size_w + simd_lid * 8;
    const device uint8_t* wu = (const device uint8_t*)w_up
        + expert_w_off + size_t(out_row) * in_vec_size_w + simd_lid * 8;
    const device uint8_t* sg = s_gate
        + expert_s_off + size_t(out_row) * in_vec_size_g + (simd_lid / SCALE_STEP_PER_THREAD);
    const device uint8_t* su = s_up
        + expert_s_off + size_t(out_row) * in_vec_size_g + (simd_lid / SCALE_STEP_PER_THREAD);

    const device bfloat16_t* xp0 = x + size_t(r0) * size_t(K) + simd_lid * VALUES_PER_THREAD;
    const device bfloat16_t* xp1 = x + size_t(r1) * size_t(K) + simd_lid * VALUES_PER_THREAD;
    const device bfloat16_t* xp2 = x + size_t(r2) * size_t(K) + simd_lid * VALUES_PER_THREAD;
    const device bfloat16_t* xp3 = x + size_t(r3) * size_t(K) + simd_lid * VALUES_PER_THREAD;

    float res0_g[RPS]; float res0_u[RPS];
    float res1_g[RPS]; float res1_u[RPS];
    float res2_g[RPS]; float res2_u[RPS];
    float res3_g[RPS]; float res3_u[RPS];
    #pragma unroll
    for (int row = 0; row < RPS; ++row) {
      res0_g[row] = 0.0f; res0_u[row] = 0.0f;
      res1_g[row] = 0.0f; res1_u[row] = 0.0f;
      res2_g[row] = 0.0f; res2_u[row] = 0.0f;
      res3_g[row] = 0.0f; res3_u[row] = 0.0f;
    }

    for (int k = 0; k < K; k += BLOCK_SIZE) {
      const bfloat4 x0a = *reinterpret_cast<const device bfloat4*>(xp0);
      const bfloat4 x0b = *reinterpret_cast<const device bfloat4*>(xp0 + 4);
      bfloat4 x1a = bfloat4(0), x1b = bfloat4(0);
      bfloat4 x2a = bfloat4(0), x2b = bfloat4(0);
      bfloat4 x3a = bfloat4(0), x3b = bfloat4(0);
      if (cnt > 1u) {
        x1a = *reinterpret_cast<const device bfloat4*>(xp1);
        x1b = *reinterpret_cast<const device bfloat4*>(xp1 + 4);
      }
      if (cnt > 2u) {
        x2a = *reinterpret_cast<const device bfloat4*>(xp2);
        x2b = *reinterpret_cast<const device bfloat4*>(xp2 + 4);
      }
      if (cnt > 3u) {
        x3a = *reinterpret_cast<const device bfloat4*>(xp3);
        x3b = *reinterpret_cast<const device bfloat4*>(xp3 + 4);
      }

      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        const uint2 wg2 = *reinterpret_cast<const device uint2*>(wg + size_t(row) * in_vec_size_w);
        const float scg = dequantize_e8m0(sg[size_t(row) * in_vec_size_g]) * 256.0f;
        const float4 wga = float4(
            dequantize_e4m3_raw(uint8_t(wg2.x)),
            dequantize_e4m3_raw(uint8_t(wg2.x >> 8)),
            dequantize_e4m3_raw(uint8_t(wg2.x >> 16)),
            dequantize_e4m3_raw(uint8_t(wg2.x >> 24)));
        const float4 wgb = float4(
            dequantize_e4m3_raw(uint8_t(wg2.y)),
            dequantize_e4m3_raw(uint8_t(wg2.y >> 8)),
            dequantize_e4m3_raw(uint8_t(wg2.y >> 16)),
            dequantize_e4m3_raw(uint8_t(wg2.y >> 24)));
        res0_g[row] += scg * (dot(float4(x0a), wga) + dot(float4(x0b), wgb));
        if (cnt > 1u) res1_g[row] += scg * (dot(float4(x1a), wga) + dot(float4(x1b), wgb));
        if (cnt > 2u) res2_g[row] += scg * (dot(float4(x2a), wga) + dot(float4(x2b), wgb));
        if (cnt > 3u) res3_g[row] += scg * (dot(float4(x3a), wga) + dot(float4(x3b), wgb));

        const uint2 wu2 = *reinterpret_cast<const device uint2*>(wu + size_t(row) * in_vec_size_w);
        const float scu = dequantize_e8m0(su[size_t(row) * in_vec_size_g]) * 256.0f;
        const float4 wua = float4(
            dequantize_e4m3_raw(uint8_t(wu2.x)),
            dequantize_e4m3_raw(uint8_t(wu2.x >> 8)),
            dequantize_e4m3_raw(uint8_t(wu2.x >> 16)),
            dequantize_e4m3_raw(uint8_t(wu2.x >> 24)));
        const float4 wub = float4(
            dequantize_e4m3_raw(uint8_t(wu2.y)),
            dequantize_e4m3_raw(uint8_t(wu2.y >> 8)),
            dequantize_e4m3_raw(uint8_t(wu2.y >> 16)),
            dequantize_e4m3_raw(uint8_t(wu2.y >> 24)));
        res0_u[row] += scu * (dot(float4(x0a), wua) + dot(float4(x0b), wub));
        if (cnt > 1u) res1_u[row] += scu * (dot(float4(x1a), wua) + dot(float4(x1b), wub));
        if (cnt > 2u) res2_u[row] += scu * (dot(float4(x2a), wua) + dot(float4(x2b), wub));
        if (cnt > 3u) res3_u[row] += scu * (dot(float4(x3a), wua) + dot(float4(x3b), wub));
      }
      wg += BLOCK_SIZE;
      wu += BLOCK_SIZE;
      sg += BLOCK_SIZE / 32;
      su += BLOCK_SIZE / 32;
      xp0 += BLOCK_SIZE;
      xp1 += BLOCK_SIZE;
      xp2 += BLOCK_SIZE;
      xp3 += BLOCK_SIZE;
    }

    device bfloat16_t* yp0 = y + (size_t(r0) * size_t(TOPK) + size_t(s0)) * size_t(NI) + out_row;
    #pragma unroll
    for (int row = 0; row < RPS; ++row) {
      const float vg = simd_sum(res0_g[row]);
      const float vu = simd_sum(res0_u[row]);
      if (simd_lid == 0u) yp0[row] = mxfp8_exact_swiglu_bf16(static_cast<bfloat16_t>(vg), static_cast<bfloat16_t>(vu));
    }
    if (cnt > 1u) {
      device bfloat16_t* yp1 = y + (size_t(r1) * size_t(TOPK) + size_t(s1)) * size_t(NI) + out_row;
      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        const float vg = simd_sum(res1_g[row]);
        const float vu = simd_sum(res1_u[row]);
        if (simd_lid == 0u) yp1[row] = mxfp8_exact_swiglu_bf16(static_cast<bfloat16_t>(vg), static_cast<bfloat16_t>(vu));
      }
    }
    if (cnt > 2u) {
      device bfloat16_t* yp2 = y + (size_t(r2) * size_t(TOPK) + size_t(s2)) * size_t(NI) + out_row;
      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        const float vg = simd_sum(res2_g[row]);
        const float vu = simd_sum(res2_u[row]);
        if (simd_lid == 0u) yp2[row] = mxfp8_exact_swiglu_bf16(static_cast<bfloat16_t>(vg), static_cast<bfloat16_t>(vu));
      }
    }
    if (cnt > 3u) {
      device bfloat16_t* yp3 = y + (size_t(r3) * size_t(TOPK) + size_t(s3)) * size_t(NI) + out_row;
      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        const float vg = simd_sum(res3_g[row]);
        const float vu = simd_sum(res3_u[row]);
        if (simd_lid == 0u) yp3[row] = mxfp8_exact_swiglu_bf16(static_cast<bfloat16_t>(vg), static_cast<bfloat16_t>(vu));
      }
    }
