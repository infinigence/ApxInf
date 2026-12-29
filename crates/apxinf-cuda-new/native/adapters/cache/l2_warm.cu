// L2 warming: read device ranges so later kernels find them in L2.
//
// Launched on a side stream that forks from the compute stream, so it
// overlaps latency-bound kernels while DRAM would otherwise idle. It only
// reads, so it never changes any result. Bulk L2 prefetch
// (cp.async.bulk.prefetch.L2) did not make data resident on Thor in time;
// ordinary vector loads do.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../../kernels/cache/l2_warm.cuh"

extern "C" cudaError_t apxinf_cache_l2_warm(const void* const* pointers,
                                            const size_t* bytes, int count,
                                            void* sink, int blocks,
                                            cudaStream_t stream) {
  if (pointers == nullptr || bytes == nullptr || count <= 0 ||
      count > kMaxRanges || blocks <= 0) {
    return cudaErrorInvalidValue;
  }
  WarmRanges ranges{};
  ranges.count = count;
  for (int range = 0; range < count; ++range) {
    if (reinterpret_cast<uintptr_t>(pointers[range]) % alignof(uint4) != 0) {
      return cudaErrorInvalidValue;
    }
    ranges.pointers[range] = static_cast<const uint4*>(pointers[range]);
    ranges.vectors[range] = bytes[range] / sizeof(uint4);
  }
  l2_warm_kernel<<<blocks, kThreads, 0, stream>>>(ranges,
                                                  static_cast<uint4*>(sink));
  return cudaGetLastError();
}

#include "../../kernels/cache/l2_bulk_prefetch.cuh"


extern "C" cudaError_t apxinf_cache_bulk_prefetch(
    const void* base, uint64_t bytes, uint32_t chunk, uint32_t blocks,
    uint32_t threads, cudaStream_t stream) {
  if (!base || bytes == 0 || chunk == 0 || chunk % 16 != 0 || bytes % 16 != 0 ||
      reinterpret_cast<uintptr_t>(base) % 16 != 0 || blocks == 0 || threads == 0)
    return cudaErrorInvalidValue;
  l2_bulk_prefetch_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const char*>(base), bytes, chunk);
  return cudaGetLastError();
}
