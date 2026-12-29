    const uint start = threadgroup_position_in_grid.x * WIDTH;
    const uint lane = thread_position_in_threadgroup.x;
    threadgroup float partial[256];
    float mean = 0.0f;
    for (uint pass = CENTER ? 0 : 1; pass < 2; ++pass) {
        float sum = 0.0f;
        for (uint col = lane; col < WIDTH; col += 256) {
            float centered = values[start + col] - mean;
            sum = pass == 0 ? sum + centered : fma(centered, centered, sum);
        }
        partial[lane] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 128; step > 0; step >>= 1) {
            if (lane < step) partial[lane] += partial[lane + step];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (pass == 0) mean = partial[0] / float(WIDTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inverse = rsqrt(partial[0] / float(WIDTH) + 1.0e-5f);
    for (uint col = lane; col < WIDTH; col += 256) {
        const float value = (values[start + col] - mean) * inverse;
        normalized[start + col] = CENTER ? value * gain[col] + bias[col] : value * gain[col];
    }
