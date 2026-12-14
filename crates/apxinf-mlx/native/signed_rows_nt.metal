    using namespace mpp::tensor_ops;
    constexpr int tile = 128;
    const int row_base = int(threadgroup_position_in_grid.y) * tile;
    const int output_base = int(threadgroup_position_in_grid.x) * tile;
    using Matrix = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    Matrix left((device int8_t *)lhs, metal::dextents<int32_t, 2>(WIDTH, ROWS));
    Matrix right((device int8_t *)rhs, metal::dextents<int32_t, 2>(WIDTH, OUTPUTS));
    constexpr auto recipe = matmul2d_descriptor(tile, tile, tile, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<recipe, metal::execution_simdgroups<8>> multiply;
    auto left_tile = left.slice<tile, tile>(0, row_base);
    auto right_tile = right.slice<tile, tile>(0, output_base);
    auto sums = multiply.template get_destination_cooperative_tensor<
        decltype(left_tile), decltype(right_tile), int32_t>();
    constexpr int span = WIDTH / GROUPS;
    float totals[64];
    for (int group = 0; group < GROUPS; ++group) {
        for (ushort slot = 0; slot < sums.get_capacity(); ++slot)
            if (sums.is_valid_element(slot)) sums[slot] = 0;
        for (int offset = group * span; offset < (group + 1) * span; offset += tile) {
            auto source = left.slice<tile, tile>(offset, row_base);
            auto weights = right.slice<tile, tile>(offset, output_base);
            multiply.run(source, weights, sums);
        }
        for (ushort slot = 0; slot < sums.get_capacity(); ++slot) {
            if (!sums.is_valid_element(slot)) continue;
            auto position = sums.get_multidimensional_index(slot);
            uint row = row_base + position[1];
            uint col = output_base + position[0];
            float value = float(sums[slot]) * lhs_scale[row * GROUPS + group] * rhs_scale[col];
            totals[slot] = group == 0 ? value : totals[slot] + value;
        }
    }
    for (ushort slot = 0; slot < sums.get_capacity(); ++slot) {
        if (!sums.is_valid_element(slot)) continue;
        auto position = sums.get_multidimensional_index(slot);
        uint row = row_base + position[1];
        uint col = output_base + position[0];
        product[row * OUTPUTS + col] = OutputType(totals[slot]);
    }
