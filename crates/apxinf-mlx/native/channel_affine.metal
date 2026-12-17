    const uint index = thread_position_in_grid.x;
    const uint channel = index % CHANNELS;
    result[index] = fma(values[index], scale[channel], offset[channel]);
