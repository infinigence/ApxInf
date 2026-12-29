#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#if CUDART_VERSION >= 13000
namespace {
__global__ void select_branch(cudaGraphConditionalHandle handle, const int32_t* selector,
                              int32_t first, int32_t last) {
    const int32_t value = *selector;
    cudaGraphSetConditional(handle, static_cast<uint32_t>(value > last ? last : value) -
                                       static_cast<uint32_t>(first));
}

__global__ void test_loop_condition(cudaGraphConditionalHandle handle, const int32_t* predicate) {
    cudaGraphSetConditional(handle, *predicate != 0);
}
}
#endif
