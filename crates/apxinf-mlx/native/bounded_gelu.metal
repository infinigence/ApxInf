    const uint index = thread_position_in_grid.x;
    const float input_value = float(values[index]);
    float result;
    if (USE_TANH) {
        float argument = 0.7978845608028654f * (input_value + 0.044715f * input_value * input_value * input_value);
        result = argument <= -10.0f ? 0.0f : argument >= 10.0f ? input_value :
            0.5f * input_value * (1.0f + tanh(argument));
    } else {
        float scaled = input_value * 0.7071067811865475f;
        float factor = 1.0f / (1.0f + 0.3275911f * abs(scaled));
        float polynomial = ((((1.061405429f * factor - 1.453152027f) * factor +
            1.421413741f) * factor - 0.284496736f) * factor + 0.254829592f) * factor;
        float erf_value = (scaled < 0.0f ? -1.0f : 1.0f) * (1.0f - polynomial * exp(-scaled * scaled));
        result = input_value <= -10.0f ? 0.0f : input_value >= 10.0f ? input_value :
            0.5f * input_value * (1.0f + erf_value);
    }
    activated[index] = bfloat(result);
