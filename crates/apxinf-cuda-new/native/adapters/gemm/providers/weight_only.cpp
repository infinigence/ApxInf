#include "../internal.h"
#include "../../../kernels/custom/gemv.h"

namespace apxinf::gemm {
void prepare_weight_only(Execution& execution) {
  // No expanded weight matrix, persistent device scratch or lazy resources.
  execution.resource_bytes = 0;
}
void destroy_weight_only(Execution&) noexcept {}
cudaError_t launch_weight_only(Execution& e) {
  const auto& b = e.bindings;
  const auto& s = e.spec;
  // The SIMT tile handles up to 16 rows. Arbitrary positive M is a private
  // launch decomposition, not a shape-specific public API or activation cast.
  for (int64_t row = 0; row < s.m;) {
    const int64_t remaining = s.m - row;
    const int rows = remaining >= 16 ? 16 : remaining >= 8 ? 8 :
                     remaining >= 4 ? 4 : static_cast<int>(remaining);
    const auto* a = static_cast<const unsigned char*>(b.a) + row * s.k * 2;
    auto* out = static_cast<unsigned char*>(b.output) + row * s.n * 2;
    const int result = apxinf::cuda_new::gemm::nvfp4_a16_gemv(
        a, b.b, b.b_block_scales, b.b_scales, out,
        static_cast<int>(s.n), static_cast<int>(s.k), rows,
        b.alpha, b.output_scale, e.configuration, static_cast<cudaStream_t>(b.stream));
    if (result != 0) return cudaErrorLaunchFailure;
    row += rows;
  }
  return cudaSuccess;
}
}  // namespace apxinf::gemm
