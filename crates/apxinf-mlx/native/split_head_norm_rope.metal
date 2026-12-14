    const uint head = thread_position_in_grid.x;
    const uint start = head * 128;
    const uint table = (head / HEADS) * 64;
    float squares = 0.0f;
    for (uint dim = 0; dim < 128; ++dim) {
        const float value = float(values[start + dim]);
        squares = fma(value, value, squares);
    }
    const float inverse = rsqrt(squares / 128.0f + 1.0e-6f);
    for (uint dim = 0; dim < 64; ++dim) {
        const float first = float(bfloat(float(values[start + dim]) * inverse * float(gain[dim])));
        const float second = float(bfloat(float(values[start + 64 + dim]) * inverse * float(gain[64 + dim])));
        const float cosine = cosines[table + dim];
        const float sine = sines[table + dim];
        rotated[start + dim] = bfloat(first * cosine - second * sine);
        rotated[start + 64 + dim] = bfloat(second * cosine + first * sine);
    }
