    const uint lane = thread_position_in_threadgroup.x;
    const uint start = threadgroup_position_in_grid.x * WIDTH;
    threadgroup float sums[256];
    float partial = 0.0f;
    for (uint col = lane; col < WIDTH; col += 256) {
        const float value = float(values[start + col]);
        partial = fma(value, value, partial);
    }
    sums[lane] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) sums[lane] += sums[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inverse = rsqrt(sums[0] / float(WIDTH) + EPSILON);
    for (uint col = lane; col < WIDTH; col += 256)
        normalized[start + col] = bfloat(float(values[start + col]) * inverse * float(gain[col]));
