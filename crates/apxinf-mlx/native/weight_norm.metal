    const uint row = thread_position_in_grid.x;
    const uint base = row * INNER;
    float squares = 0.0f;
    for (uint index = 0; index < INNER; ++index) {
        const float element = vectors[base + index];
        squares = fma(element, element, squares);
    }
    const float factor = magnitude[row] * rsqrt(squares);
    for (uint index = 0; index < INNER; ++index)
        weights[base + index] = vectors[base + index] * factor;
