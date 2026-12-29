    const uint group = threadgroup_position_in_grid.x;
    const uint lane = thread_position_in_threadgroup.x;
    constexpr uint span = CHANNELS / GROUPS;
    constexpr uint count = AREA * span;
    const uint start = (group / GROUPS) * AREA * CHANNELS + (group % GROUPS) * span;
    threadgroup float partial[256];
    float average = 0.0f;
    for (uint pass = 0; pass < 2; ++pass) {
        float sum = 0.0f;
        for (uint item = lane; item < count; item += 256) {
            uint offset = start + (item / span) * CHANNELS + item % span;
            float value = source[offset] - average;
            sum = pass == 0 ? sum + value : fma(value, value, sum);
        }
        partial[lane] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 128; step > 0; step >>= 1) {
            if (lane < step) partial[lane] += partial[lane + step];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (pass == 0) average = partial[0] / float(count);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(partial[0] / float(count) + 1.0e-6f);
    for (uint item = lane; item < count; item += 256) {
        uint offset = start + (item / span) * CHANNELS + item % span;
        uint channel = offset % CHANNELS;
        float value = (source[offset] - average) * inv * weight[channel] + bias[channel];
        output[offset] = value / (1.0f + exp(-value));
    }
