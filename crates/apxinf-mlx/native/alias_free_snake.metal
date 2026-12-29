    const uint index = thread_position_in_grid.x;
    const uint channel = index % CHANNELS;
    const int time = int((index / CHANNELS) % LENGTH);
    const uint batch_start = (index / (CHANNELS * LENGTH)) * (CHANNELS * LENGTH);
    const float alpha = exp(alpha_log[channel]);
    const float beta = exp(beta_log[channel]);
    float sum = 0.0f;
    for (int tap = 0; tap < 12; ++tap) {
        const int expanded = clamp(time * 2 + tap - 5, 0, 2 * LENGTH - 1) + 15;
        float sample = 0.0f;
        for (int inner = expanded & 1; inner < 12; inner += 2) {
            const int position = clamp((expanded - inner) / 2 - 5, 0, LENGTH - 1);
            const float signal = values[batch_start + uint(position) * CHANNELS + channel];
            sample = fma(signal, 2.0f * up_filter[inner], sample);
        }
        const float wave = sin(alpha * sample);
        const float activated = sample + wave * wave / (beta + 1.0e-9f);
        sum = fma(activated, down_filter[tap], sum);
    }
    result[index] = sum;
