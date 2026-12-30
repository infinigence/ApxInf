#include "mlp_ops.h"

namespace apxinf::cuda_new::mlp_ops {

int nvfp4_a16_blackwell_gemv(const void*, const void*, const void*,
                              const void*, void*, int, int, int, cudaStream_t) {
  return -1;
}

int nvfp4_a16_stage_all(const void*, const void*, const void*, const void*, void*, int, cudaStream_t) { return -1; }
int nvfp4_a16_wmma(const void*, const void*, const void*, const void*, void*, int, cudaStream_t) { return -1; }
}  // namespace apxinf::cuda_new::mlp_ops

namespace apxinf::cuda_new::mlp_ops_f16 {

int nvfp4_a16_blackwell_gemv(const void*, const void*, const void*,
                              const void*, void*, int, int, int, cudaStream_t) {
  return -1;
}

int nvfp4_a16_stage_all(const void*, const void*, const void*, const void*, void*, int, cudaStream_t) { return -1; }
int nvfp4_a16_wmma(const void*, const void*, const void*, const void*, void*, int, cudaStream_t) { return -1; }
}  // namespace apxinf::cuda_new::mlp_ops_f16
