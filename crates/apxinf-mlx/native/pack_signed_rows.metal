    const uint row = threadgroup_position_in_grid.x;
    const uint lane = thread_position_in_threadgroup.x;
    const uint start = row * WIDTH;
    device const bfloat4 *vectors = reinterpret_cast<device const bfloat4 *>(values);
    float largest = 0.0f;
    for (uint col = lane; col < WIDTH; col += 256) {
        float4 magnitudes = abs(float4(vectors[start + col]));
        largest = max(largest, max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w)));
    }
    threadgroup float maxima[8];
    float local = simd_max(largest);
    if ((lane & 31u) == 0) maxima[lane / 32] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak = simd_max(maxima[lane & 7u]);
    float factor = peak > 0.0f ? 127.0f / peak : 127.0f;
    if (lane == 0) scales[row] = peak > 0.0f ? peak / 127.0f : 1.0f / 127.0f;
    for (uint col = lane; col < WIDTH; col += 256) {
        float4 rounded = rint(float4(vectors[start + col]) * factor);
        words[start + col] = as_type<uint>(char4(clamp(rounded, -127.0f, 127.0f)));
    }
