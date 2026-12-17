    const uint column = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint local_col = thread_position_in_threadgroup.x;
    const uint local_row = thread_position_in_threadgroup.y;
    threadgroup float source_tile[16][16];
    threadgroup float weight_tile[16][16];
    float sum = column < COLUMNS ? float(bias[column]) : 0.0f;
    for (uint offset = 0; offset < WIDTH; offset += 16) {
        source_tile[local_row][local_col] = row < ROWS ?
            float(values[row * WIDTH + offset + local_col]) : 0.0f;
        weight_tile[local_row][local_col] = column < COLUMNS ?
            float(weights[column * WIDTH + offset + local_row]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint inner = 0; inner < 16; ++inner)
            sum = fma(source_tile[local_row][inner], weight_tile[inner][local_col], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < ROWS && column < COLUMNS)
        projected[row * COLUMNS + column] = bfloat(sum);
