    using namespace mpp::tensor_ops;
    using Matrix = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    Matrix left((device bfloat*)source, metal::dextents<int32_t, 2>(WIDTH, ROWS));
    Matrix right((device bfloat*)weights, metal::dextents<int32_t, 2>(WIDTH, OUTPUTS));
    Matrix target((device bfloat*)projected, metal::dextents<int32_t, 2>(OUTPUTS, ROWS));
    const int row = int(threadgroup_position_in_grid.y) * 128;
    const int column = int(threadgroup_position_in_grid.x) * 64;
    auto lhs = left.slice(0, row);
    auto rhs = right.slice(0, column);
    auto destination = target.slice(column, row);
    matmul2d<matmul2d_descriptor(128, 64, metal::dynamic_extent, false, true, false),
        metal::execution_simdgroups<4>> multiply;
    multiply.run(lhs, rhs, destination);
