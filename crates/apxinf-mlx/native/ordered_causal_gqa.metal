    const uint row = threadgroup_position_in_grid.x;
    const uint head = threadgroup_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    const uint query_base = (row * HEADS + head) * 128;
    const uint kv_head = head / (HEADS / KV_HEADS);
    threadgroup float query[128];
    threadgroup float reductions[128];
    threadgroup float scores[TOKENS];
    query[lane] = float(bfloat(float(queries[query_base + lane]) * 0.0883883461356163f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float largest = -INFINITY;
    for (uint token = lane; token <= row; token += 128) {
        const uint start = (token * KV_HEADS + kv_head) * 128;
        float dot = 0.0f;
        for (uint dim = 0; dim < 128; ++dim)
            dot = fma(query[dim], float(keys[start + dim]), dot);
        scores[token] = dot;
        largest = max(largest, dot);
    }
    reductions[lane] = largest;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (lane < stride) reductions[lane] = max(reductions[lane], reductions[lane + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float maximum = reductions[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mass = 0.0f;
    for (uint token = lane; token <= row; token += 128) {
        const float probability = exp(scores[token] - maximum);
        scores[token] = probability;
        mass += probability;
    }
    reductions[lane] = mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (lane < stride) reductions[lane] += reductions[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inverse = 1.0f / reductions[0];
    float result = 0.0f;
    for (uint token = 0; token <= row; ++token) {
        const uint offset = (token * KV_HEADS + kv_head) * 128 + lane;
        result = fma(scores[token] * inverse, float(values[offset]), result);
    }
    context[query_base + lane] = bfloat(result);
