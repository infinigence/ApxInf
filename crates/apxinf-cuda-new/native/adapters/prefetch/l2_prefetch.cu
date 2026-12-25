// Copyright 2026 ApxInf contributors.
// L2 prefetch side branch: reads weight ranges into L2 on a second stream
// while the main stream runs work that leaves DRAM idle. The prefetch never
// writes memory, so it cannot change results; it only moves DRAM traffic
// earlier. One fixed implementation with no persisted selection, so per
// `doc/adding-new-kernels.md` section 6 it is a direct C-ABI forwarder.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "../../kernels/cache/l2_touch.cuh"

namespace {

constexpr int kTickets = 64;

struct SideBranch {
  cudaStream_t stream = nullptr;
  cudaEvent_t fork = nullptr;
  cudaEvent_t join = nullptr;
  // done[t % kTickets] is recorded after the prefetch of fork ticket t.
  cudaEvent_t done[kTickets] = {};
  unsigned long long next_ticket = 0;
  bool pending = false;
};

std::mutex g_mutex;
SideBranch g_side[kMaxDevices];

int env_int(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return fallback;
  return std::atoi(value);
}

cudaError_t side_branch(SideBranch** out) {
  int device = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  if (device < 0 || device >= kMaxDevices) return cudaErrorInvalidDevice;
  SideBranch& side = g_side[device];
  if (side.stream == nullptr) {
    status = cudaStreamCreateWithFlags(&side.stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) return status;
    status = cudaEventCreateWithFlags(&side.fork, cudaEventDisableTiming);
    if (status != cudaSuccess) return status;
    status = cudaEventCreateWithFlags(&side.join, cudaEventDisableTiming);
    if (status != cudaSuccess) return status;
    for (cudaEvent_t& done : side.done) {
      status = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
      if (status != cudaSuccess) return status;
    }
  }
  *out = &side;
  return cudaSuccess;
}

}  // namespace

// Fork from `stream`: once the work enqueued so far on `stream` completes,
// prefetch the given ranges into L2 on the side stream. Side work stays in
// stream order among itself and never delays `stream` until the join.
static cudaError_t fork_impl(cudaStream_t stream,
                             const void* const* pointers,
                             const uint64_t* bytes,
                             int count,
                             uint64_t* ticket,
                             bool evict_last) {
  if (count <= 0) return cudaSuccess;
  if (count > kMaxRegions || pointers == nullptr || bytes == nullptr) {
    return cudaErrorInvalidValue;
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  SideBranch* side = nullptr;
  cudaError_t status = side_branch(&side);
  if (status != cudaSuccess) return status;
  Regions regions{};
  regions.count = count;
  for (int i = 0; i < count; ++i) {
    regions.region[i].ptr = static_cast<const char*>(pointers[i]);
    regions.region[i].bytes = bytes[i];
  }
  status = cudaEventRecord(side->fork, stream);
  if (status != cudaSuccess) return status;
  status = cudaStreamWaitEvent(side->stream, side->fork, 0);
  if (status != cudaSuccess) return status;
  static const int ctas = env_int("APXINF_L2PF_CTAS", 2);
  static const int threads = env_int("APXINF_L2PF_THREADS", 1024);
  if (evict_last) {
    l2_prefetch_kernel<true><<<ctas, threads, 0, side->stream>>>(regions);
  } else {
    l2_prefetch_kernel<false><<<ctas, threads, 0, side->stream>>>(regions);
  }
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  // A fork without a ticket records no completion event: the caller only
  // orders it with the final join, so the side stream carries one fewer event
  // node per issue (and graphs capture fewer of them).
  if (ticket != nullptr) {
    const unsigned long long issued = side->next_ticket++;
    status = cudaEventRecord(side->done[issued % kTickets], side->stream);
    if (status != cudaSuccess) return status;
    *ticket = issued;
  }
  side->pending = true;
  return cudaSuccess;
}

extern "C" cudaError_t apxinf_l2_prefetch_fork(cudaStream_t stream,
                                               const void* const* pointers,
                                               const uint64_t* bytes,
                                               int count,
                                               uint64_t* ticket) {
  return fork_impl(stream, pointers, bytes, count, ticket, false);
}

// Same fork with the touch loads tagged L2::evict_last, so the prefetched
// lines survive the streaming reads that follow them.
extern "C" cudaError_t apxinf_l2_prefetch_fork_hint(cudaStream_t stream,
                                                    const void* const* pointers,
                                                    const uint64_t* bytes,
                                                    int count,
                                                    uint64_t* ticket,
                                                    int evict_last) {
  return fork_impl(stream, pointers, bytes, count, ticket, evict_last != 0);
}

// Make `stream` wait for the prefetch of fork `ticket` (one of the last
// kTickets forks on this device).
extern "C" cudaError_t apxinf_l2_prefetch_wait(cudaStream_t stream,
                                               uint64_t ticket) {
  std::lock_guard<std::mutex> lock(g_mutex);
  SideBranch* side = nullptr;
  cudaError_t status = side_branch(&side);
  if (status != cudaSuccess) return status;
  if (ticket >= side->next_ticket || side->next_ticket - ticket > kTickets) {
    return cudaErrorInvalidValue;
  }
  return cudaStreamWaitEvent(stream, side->done[ticket % kTickets], 0);
}

// Make `stream` wait for every side prefetch forked so far. A capture must
// join before it ends; eager execution joins at the same point.
extern "C" cudaError_t apxinf_l2_prefetch_join(cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(g_mutex);
  SideBranch* side = nullptr;
  cudaError_t status = side_branch(&side);
  if (status != cudaSuccess) return status;
  if (!side->pending) return cudaSuccess;
  status = cudaEventRecord(side->join, side->stream);
  if (status != cudaSuccess) return status;
  status = cudaStreamWaitEvent(stream, side->join, 0);
  if (status != cudaSuccess) return status;
  side->pending = false;
  return cudaSuccess;
}
