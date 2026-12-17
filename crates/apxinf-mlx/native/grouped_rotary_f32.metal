    const uint index = thread_position_in_grid.x;
    const uint base = index * WIDTH * 3;
    const uint table = (index / HEADS) * SPAN;
    float query_sum = 0.0f;
    float key_sum = 0.0f;
    for (uint dim = 0; dim < WIDTH; ++dim) {
        float query_element = qkv[base + dim];
        float key_element = qkv[base + WIDTH + dim];
        query_sum = fma(query_element, query_element, query_sum);
        key_sum = fma(key_element, key_element, key_sum);
    }
    const float query_inv = rsqrt(query_sum / float(WIDTH) + 1.0e-5f);
    const float key_inv = rsqrt(key_sum / float(WIDTH) + 1.0e-5f);
    for (uint dim = 0; dim < WIDTH; ++dim) {
        float query_value = qkv[base + dim] * query_inv;
        float key_value = qkv[base + WIDTH + dim] * key_inv;
        if (dim < 2 * SPAN) {
            uint partner = dim < SPAN ? dim + SPAN : dim - SPAN;
            uint offset = table + (dim < SPAN ? dim : partner);
            float paired_query = qkv[base + partner] * query_inv;
            float paired_key = qkv[base + WIDTH + partner] * key_inv;
            float real = cosines[offset];
            float imag = sines[offset];
            query_value = dim < SPAN ? query_value * real - paired_query * imag : query_value * real + paired_query * imag;
            key_value = dim < SPAN ? key_value * real - paired_key * imag : key_value * real + paired_key * imag;
        }
        query[index * WIDTH + dim] = query_value;
        key[index * WIDTH + dim] = key_value;
        value[index * WIDTH + dim] = qkv[base + 2 * WIDTH + dim];
    }
