    const uint index = thread_position_in_grid.x;
    const uint offset = index + (index / WIDTH) * WIDTH;
    const float gate = pair[offset];
    activated[index] = gate / (1.0f + exp(-gate)) * pair[offset + WIDTH];
