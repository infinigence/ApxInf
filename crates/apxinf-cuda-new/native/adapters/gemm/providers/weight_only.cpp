#include "../internal.h"
#include "../../../kernels/custom/gemv.h"
#include "../../../kernels/custom/mlp_ops.h"
#include "../../../kernels/custom/mlp_ops_f16.h"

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
    const auto launch = s.a_dtype == APXINF_DTYPE_F16
        ? apxinf::cuda_new::gemm_f16::nvfp4_a16_gemv
        : apxinf::cuda_new::gemm::nvfp4_a16_gemv;
    const int result = launch(
        a, b.b, b.b_block_scales, b.b_scales, out,
        static_cast<int>(s.n), static_cast<int>(s.k), rows,
        b.alpha, b.output_scale, e.configuration, static_cast<cudaStream_t>(b.stream));
    if (result != 0) return cudaErrorLaunchFailure;
    row += rows;
  }
  return cudaSuccess;
}
cudaError_t launch_weight_only_tiled(Execution& e) {
  const auto& s = e.spec;
  const auto& b = e.bindings;
  if (e.implementation->implementation_id == 2 || e.implementation->implementation_id == 3) {
    const auto launch = e.implementation->implementation_id == 2
        ? (s.a_dtype == APXINF_DTYPE_F16 ? apxinf::cuda_new::mlp_ops_f16::nvfp4_a16_stage_all : apxinf::cuda_new::mlp_ops::nvfp4_a16_stage_all)
        : (s.a_dtype == APXINF_DTYPE_F16 ? apxinf::cuda_new::mlp_ops_f16::nvfp4_a16_wmma : apxinf::cuda_new::mlp_ops::nvfp4_a16_wmma);
    return launch(b.a, b.b, b.b_block_scales, b.b_scales, b.output,
                  static_cast<int>(s.n), static_cast<cudaStream_t>(b.stream)) == 0
        ? cudaSuccess : cudaErrorLaunchFailure;
  }
  for (int64_t row = 0; row < s.m;) {
    const int64_t remaining = s.m - row;
    const int rows = remaining >= 16 ? 16 : remaining >= 8 ? 8 :
                     remaining >= 4 ? 4 : static_cast<int>(remaining);
    const auto* a = static_cast<const unsigned char*>(b.a) + row * s.k * 2;
    auto* out = static_cast<unsigned char*>(b.output) + row * s.n * 2;
    // Final's L0 dispatcher retains Stage All (M1) and WMMA (M4) for the
    // qualified head geometry, and tiled SIMT for other supported row tiles.
    if ((s.a_dtype == APXINF_DTYPE_F16 ? apxinf::cuda_new::mlp_ops_f16::nvfp4_a16_blackwell_gemv : apxinf::cuda_new::mlp_ops::nvfp4_a16_blackwell_gemv)(
        a, b.b, b.b_block_scales, b.b_scales, out,
        static_cast<int>(s.n), static_cast<int>(s.k), rows,
        static_cast<cudaStream_t>(b.stream)) != 0) return cudaErrorLaunchFailure;
    row += rows;
  }
  return cudaSuccess;
}
}  // namespace apxinf::gemm
