    const uint index = thread_position_in_grid.x;
    combined[index] = fma(float(update[index]), scales[1], base[index] * scales[0]);
