    const uint index = thread_position_in_grid.x;
    const uint start = index * 4;
    float4 source = float4(values[start], values[start + 1], values[start + 2], values[start + 3]);
    words[index] = as_type<uint>(uchar4(rint(clamp(source * 255.0f, 0.0f, 255.0f))));
