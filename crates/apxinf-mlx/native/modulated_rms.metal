    const uint row = threadgroup_position_in_grid.x;
    const uint lane = thread_position_in_threadgroup.x;
    const uint index = uint(indices[row]);
    const uint start = row * WIDTH;
    if (index >= ENTRIES) {
        for (uint col = lane; col < WIDTH; col += 256) output[start + col] = bfloat(NAN);
        return;
    }
    threadgroup float partial[256];
    float accumulator = 0.0f;
    for (uint col = lane; col < WIDTH; col += 256) {
        float element = float(source[start + col]);
        accumulator = fma(element, element, accumulator);
    }
    partial[lane] = accumulator;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride != 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inverse = rsqrt(partial[0] / float(WIDTH) + 1.0e-5f);
    const uint base = (index * SLOTS + SLOT) * WIDTH;
    for (uint col = lane; col < WIDTH; col += 256) {
        const float value = float(source[start + col]) * inverse * float(gain[col]);
        const float shift = float(parameters[base + col]);
        const float scale = float(parameters[base + WIDTH + col]);
        output[start + col] = bfloat(value * (1.0f + scale) + shift);
    }
