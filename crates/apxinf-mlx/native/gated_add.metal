    const uint offset = thread_position_in_grid.x;
    const uint index = uint(indices[offset / WIDTH]);
    if (index >= ENTRIES) {
        output[offset] = bfloat(NAN);
        return;
    }
    const uint base = (index * SLOTS + SLOT) * WIDTH;
    const float gate = float(parameters[base + offset % WIDTH]);
    output[offset] = bfloat(float(source[offset]) + float(branch[offset]) * gate);
