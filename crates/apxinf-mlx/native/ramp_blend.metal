    const uint index = thread_position_in_grid.x;
    const float weight = weights[(index / INNER) % SPAN];
    mixed[index] = fma(earlier[index], 1.0f - weight, later[index] * weight);
