    const uint lane = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint head = threadgroup_position_in_grid.x;
    const uint start = (row * HEADS + head) * 384;
    const uint output_base = (row * HEADS + head) * 128;
    threadgroup float inverse[2];
    if (lane == 0) {
        float query_sum = 0.0f;
        float key_sum = 0.0f;
        for (uint dim = 0; dim < 128; dim++) {
            float query_value = float(qkv[start + dim]);
            float key_value = float(qkv[start + 128 + dim]);
            query_sum = fma(query_value, query_value, query_sum);
            key_sum = fma(key_value, key_value, key_sum);
        }
        inverse[0] = rsqrt(query_sum / 128.0f + 1.0e-5f);
        inverse[1] = rsqrt(key_sum / 128.0f + 1.0e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dim = lane; dim < 128; dim += 32) {
        float query_value = float(qkv[start + dim]) * inverse[0] * float(query_gain[dim]);
        float key_value = float(qkv[start + 128 + dim]) * inverse[1] * float(key_gain[dim]);
        if (dim < 2 * SPAN) {
            const uint paired = dim < SPAN ? dim + SPAN : dim - SPAN;
            const uint index = row * SPAN + (dim < SPAN ? dim : paired);
            const float real = float(cosine[index]);
            const float imag = float(sine[index]);
            const float query_pair = float(qkv[start + paired]) * inverse[0] * float(query_gain[paired]);
            const float key_pair = float(qkv[start + 128 + paired]) * inverse[1] * float(key_gain[paired]);
            query_value = dim < SPAN ? query_value * real - query_pair * imag : query_value * real + query_pair * imag;
            key_value = dim < SPAN ? key_value * real - key_pair * imag : key_value * real + key_pair * imag;
        }
        query[output_base + dim] = bfloat(query_value);
        key[output_base + dim] = bfloat(key_value);
        value[output_base + dim] = qkv[start + 256 + dim];
    }
