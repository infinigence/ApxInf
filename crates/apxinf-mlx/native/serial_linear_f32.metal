    const uint index = thread_position_in_grid.x;
    const uint channel = index % OUTPUTS;
    const uint row = index / OUTPUTS;
    float result = bias[channel];
    for (uint col = 0; col < WIDTH; ++col)
        result = fma(values[row * WIDTH + col], weights[channel * WIDTH + col], result);
    projected[index] = result;
