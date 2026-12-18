// Multi-row deduplicated MXFP8 down_proj (slot_m4, zero dynamic-index spill):
// loads each unique expert's MXFP8 down weights ONCE from DRAM and writes exact
// BF16 partials per (row, slot) using pure scalar registers.
//
// template args: K, N, NSG, RPS, TOPK.
// inputs: x_act, w, scales, b_expert, b_count, b_rows, b_slots, num_buckets.
// outputs: part.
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
    const device uint8_t* ws = (const device uint8_t*)w
        + expert * (size_t(N) * in_vec_size_w)
        + size_t(out_row) * in_vec_size_w
        + simd_lid * 8;
    const device uint8_t* sc = scales
        + expert * (size_t(N) * in_vec_size_g)
        + size_t(out_row) * in_vec_size_g
        + (simd_lid / SCALE_STEP_PER_THREAD);

    const device bfloat16_t* xp0 = x_act + (size_t(r0) * size_t(TOPK) + size_t(s0)) * size_t(K) + simd_lid * VALUES_PER_THREAD;
    const device bfloat16_t* xp1 = x_act + (size_t(r1) * size_t(TOPK) + size_t(s1)) * size_t(K) + simd_lid * VALUES_PER_THREAD;
    const device bfloat16_t* xp2 = x_act + (size_t(r2) * size_t(TOPK) + size_t(s2)) * size_t(K) + simd_lid * VALUES_PER_THREAD;
    const device bfloat16_t* xp3 = x_act + (size_t(r3) * size_t(TOPK) + size_t(s3)) * size_t(K) + simd_lid * VALUES_PER_THREAD;

    float res0[RPS];
    float res1[RPS];
    float res2[RPS];
    float res3[RPS];
    #pragma unroll
    for (int row = 0; row < RPS; ++row) {
      res0[row] = 0.0f;
      res1[row] = 0.0f;
      res2[row] = 0.0f;
      res3[row] = 0.0f;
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
        const uint2 w2 = *reinterpret_cast<const device uint2*>(ws + size_t(row) * in_vec_size_w);
        const float s = dequantize_e8m0(sc[size_t(row) * in_vec_size_g]) * 256.0f;
        const float4 wa = float4(
            dequantize_e4m3_raw(uint8_t(w2.x)),
            dequantize_e4m3_raw(uint8_t(w2.x >> 8)),
            dequantize_e4m3_raw(uint8_t(w2.x >> 16)),
            dequantize_e4m3_raw(uint8_t(w2.x >> 24)));
        const float4 wb = float4(
            dequantize_e4m3_raw(uint8_t(w2.y)),
            dequantize_e4m3_raw(uint8_t(w2.y >> 8)),
            dequantize_e4m3_raw(uint8_t(w2.y >> 16)),
            dequantize_e4m3_raw(uint8_t(w2.y >> 24)));
        res0[row] += s * (dot(float4(x0a), wa) + dot(float4(x0b), wb));
        if (cnt > 1u) res1[row] += s * (dot(float4(x1a), wa) + dot(float4(x1b), wb));
        if (cnt > 2u) res2[row] += s * (dot(float4(x2a), wa) + dot(float4(x2b), wb));
        if (cnt > 3u) res3[row] += s * (dot(float4(x3a), wa) + dot(float4(x3b), wb));
      }
      ws += BLOCK_SIZE;
      sc += BLOCK_SIZE / 32;
      xp0 += BLOCK_SIZE;
      xp1 += BLOCK_SIZE;
      xp2 += BLOCK_SIZE;
      xp3 += BLOCK_SIZE;
    }

    device bfloat16_t* pp0 = part + (size_t(r0) * size_t(TOPK) + size_t(s0)) * size_t(N) + out_row;
    #pragma unroll
    for (int row = 0; row < RPS; ++row) {
      const float v = simd_sum(res0[row]);
      if (simd_lid == 0u) pp0[row] = static_cast<bfloat16_t>(v);
    }
    if (cnt > 1u) {
      device bfloat16_t* pp1 = part + (size_t(r1) * size_t(TOPK) + size_t(s1)) * size_t(N) + out_row;
      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        const float v = simd_sum(res1[row]);
        if (simd_lid == 0u) pp1[row] = static_cast<bfloat16_t>(v);
      }
    }
    if (cnt > 2u) {
      device bfloat16_t* pp2 = part + (size_t(r2) * size_t(TOPK) + size_t(s2)) * size_t(N) + out_row;
      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        const float v = simd_sum(res2[row]);
        if (simd_lid == 0u) pp2[row] = static_cast<bfloat16_t>(v);
      }
    }
    if (cnt > 3u) {
      device bfloat16_t* pp3 = part + (size_t(r3) * size_t(TOPK) + size_t(s3)) * size_t(N) + out_row;
      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        const float v = simd_sum(res3[row]);
        if (simd_lid == 0u) pp3[row] = static_cast<bfloat16_t>(v);
      }
    }
