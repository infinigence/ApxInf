    const uint index = thread_position_in_grid.x;
    const float value = values[index];
    activated[index] = value / (1.0f + exp(-value));
