    const uint index = thread_position_in_grid.x;
    combined[index] = residual[index] + branch[index] * scale[index % WIDTH];
