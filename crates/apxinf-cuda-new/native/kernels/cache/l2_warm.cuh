// Copyright 2026 ApxInf contributors.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kMaxRanges = 8;
constexpr int kThreads = 512;
constexpr int kUnroll = 8;

struct WarmRanges {
  const uint4* pointers[kMaxRanges];
  size_t vectors[kMaxRanges];
  int count;
};

__global__ void __launch_bounds__(kThreads)
    l2_warm_kernel(WarmRanges ranges, uint4* sink) {
  uint4 acc = make_uint4(0, 0, 0, 0);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (int range = 0; range < ranges.count; ++range) {
    const uint4* data = ranges.pointers[range];
    const size_t vectors = ranges.vectors[range];
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; index + (kUnroll - 1) * stride < vectors; index += kUnroll * stride) {
      uint4 values[kUnroll];
#pragma unroll
      for (int item = 0; item < kUnroll; ++item) {
        values[item] = data[index + item * stride];
      }
#pragma unroll
      for (int item = 0; item < kUnroll; ++item) {
        acc.x ^= values[item].x;
        acc.y ^= values[item].y;
      }
    }
    for (; index < vectors; index += stride) acc.x ^= data[index].x;
  }
  // Keeps the loads alive; the condition is practically never true and the
  // store target is a scratch word nobody reads.
  if (acc.x == 0x9e3779b9u && acc.y == 0x7f4a7c15u && sink != nullptr) {
    *sink = acc;
  }
}

}  // namespace
