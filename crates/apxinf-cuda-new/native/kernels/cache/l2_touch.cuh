// Copyright 2026 ApxInf contributors.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kMaxRegions = 8;
constexpr int kMaxDevices = 16;

// Interleaved (pointer, length) pairs so a graph inspector can read the
// prefetched byte ranges from the kernel parameters.
struct Region {
  const char* ptr;
  unsigned long long bytes;
};
struct Regions {
  Region region[kMaxRegions];
  int count;
};

// Prefetch hints (`cp.async.bulk.prefetch.L2`, `prefetch.global.L2`) are
// mostly dropped on Thor and leave little resident, and a load brings only its
// own 32-byte sector into L2, so the kernel loads one word of every sector.
// The loaded values are folded into a conditional store to a private sink so
// ptxas keeps the loads; the store practically never happens and touches no
// tensor.
constexpr int kSectorBytes = 32;
constexpr int kUnroll = 8;
constexpr unsigned int kSinkTag = 0x9e3779b9u;

__device__ unsigned int g_prefetch_sink;

__global__ void l2_prefetch_kernel(Regions regions) {
  const unsigned long long lane =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned long long lanes =
      static_cast<unsigned long long>(gridDim.x) * blockDim.x;
  unsigned int fold = 0;
  for (int r = 0; r < regions.count; ++r) {
    const char* base = regions.region[r].ptr;
    const unsigned long long sectors =
        regions.region[r].bytes / kSectorBytes;
    for (unsigned long long s = lane; s < sectors; s += lanes * kUnroll) {
      unsigned int value[kUnroll];
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const unsigned long long sector = s + u * lanes;
        value[u] = 0;
        if (sector < sectors) {
          value[u] = __ldcg(reinterpret_cast<const unsigned int*>(
              base + sector * kSectorBytes));
        }
      }
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) fold ^= value[u];
    }
  }
  if (fold == kSinkTag) g_prefetch_sink = fold;
}

}  // namespace
