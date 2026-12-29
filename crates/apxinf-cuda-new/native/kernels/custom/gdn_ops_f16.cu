// Copyright 2026 ApxInf contributors.
// Compile the shared arithmetic with an explicit storage contract.
#define APXINF_STORAGE_NAMESPACE gdn_ops_f16
#define APXINF_STORAGE_TYPE __half
#define APXINF_CONV_STORAGE_TYPE __half
#define APXINF_STORAGE_FP16 1
#include "gdn_ops_storage.cuh"

namespace {
__global__ void write_single_sequence_offsets(int* offsets, int tokens) {
  offsets[0] = 0;
  offsets[1] = tokens;
}
}  // namespace

extern "C" int apxinf_gdn_single_sequence_offsets(
    void* offsets, int tokens, cudaStream_t stream) {
  write_single_sequence_offsets<<<1, 1, 0, stream>>>(static_cast<int*>(offsets), tokens);
  return static_cast<int>(cudaGetLastError());
}
