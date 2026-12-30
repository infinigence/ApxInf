// ApxInf-owned FP16 FA2 instantiation for the SigLIP head dimension.

#include "flash_attn/namespace_config.h"
#include "flash_attn/flash_fwd_launch_template.h"

namespace FLASH_NAMESPACE {

template <>
void run_mha_fwd_<cutlass::half_t, 96, false>(
    Flash_fwd_params& params, cudaStream_t stream) {
  // Keep 64-key reductions and the original strides. The final eight
  // columns are masked by FA2, without padding the input or output.
  if (params.d == 72 && params.h == 16 && params.h_k == 16 &&
      params.b == 1 && params.seqlen_q == params.seqlen_k &&
      params.seqlen_q >= 1024 && params.seqlen_q <= 2500 &&
      get_compute_capability(get_current_device()) == std::make_tuple(11, 0)) {
    using Traits = Flash_fwd_kernel_traits<80, 128, 64, 4, false, false, cutlass::half_t>;
    run_flash_fwd<Traits, false, false>(params, stream);
    return;
  }
  run_mha_fwd_hdim96<cutlass::half_t, false>(params, stream);
}

}  // namespace FLASH_NAMESPACE
