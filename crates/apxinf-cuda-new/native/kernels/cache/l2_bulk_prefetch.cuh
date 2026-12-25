// Copyright 2026 ApxInf contributors.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace {

// L2 warm-up hint for a read-only weight that a later kernel will stream.
// Issued on a forked side stream inside the CUDA graph so it overlaps
// DRAM-light work on the main stream; it never changes any data.
__global__ void l2_bulk_prefetch_kernel(const char* base, uint64_t bytes, uint32_t chunk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // Consecutive chunks go to consecutive blocks, so a prefix of a few
  // chunks is issued from several SMs at once (one block: unchanged order).
  const uint64_t count = (bytes + chunk - 1) / chunk;
  for (uint64_t i = static_cast<uint64_t>(threadIdx.x) * gridDim.x + blockIdx.x;
       i < count; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
    const uint64_t offset = i * chunk;
    const uint32_t size = static_cast<uint32_t>(
        (bytes - offset) < chunk ? (bytes - offset) : chunk);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                 :: "l"(base + offset), "r"(size) : "memory");
  }
#endif
}

}  // namespace
