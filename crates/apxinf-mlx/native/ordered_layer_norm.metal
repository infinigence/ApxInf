    const uint lane = thread_position_in_threadgroup.x;
    const uint start = threadgroup_position_in_grid.x * WIDTH;
    threadgroup float partial[256];
    float average = 0.0f;
    for (uint pass = 0; pass < 2; ++pass) {
        float total = 0.0f;
        for (uint col = lane; col < WIDTH; col += 256) {
            const float centered = float(values[start + col]) - average;
            total = pass == 0 ? total + centered : fma(centered, centered, total);
        }
        partial[lane] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 128; step != 0; step >>= 1) {
            if (lane < step) partial[lane] += partial[lane + step];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (pass == 0) average = partial[0] / float(WIDTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inverse = rsqrt(partial[0] / float(WIDTH) + 1.0e-6f);
    for (uint col = lane; col < WIDTH; col += 256) {
        float adjusted = (float(values[start + col]) - average) * inverse;
        normalized[start + col] = bfloat(fma(adjusted, float(gain[col]), float(bias[col])));
    }
