// ApxInf-owned BF16 FA2 instantiation for head dimension 64 (SigLIP and the
// SmolVLM text/expert attention).
//
// It keeps the 128 x 64 tile and 4 warps of the hdim96/hdim128 kernels that
// served head dimension 64 before, so the online-softmax blocking and the MMA
// K order are unchanged; it only drops the zero-padded head-dimension columns.
// At most 64 query rows (the SmolVLA action expert's 50) take a 64 x 64 tile:
// a warp still owns 16 rows and the KV blocks are unchanged, so each row's
// arithmetic is the same, but half of the 128-row tile's MMAs are not wasted.

#include "flash_attn/namespace_config.h"
#include "flash_attn/flash_fwd_launch_template.h"

namespace FLASH_NAMESPACE {

template <>
void run_mha_fwd_<cutlass::bfloat16_t, 64, false>(
    Flash_fwd_params& params, cudaStream_t stream) {
  if (params.seqlen_q <= 64) {
    run_flash_fwd<Flash_fwd_kernel_traits<64, 64, 64, 4, false, false,
                                          cutlass::bfloat16_t>,
                  false, false>(params, stream);
    return;
  }
  run_flash_fwd<Flash_fwd_kernel_traits<64, 128, 64, 4, false, false,
                                        cutlass::bfloat16_t>,
                false, false>(params, stream);
}

template <>
void run_mha_fwd_<cutlass::bfloat16_t, 64, true>(
    Flash_fwd_params& params, cudaStream_t stream) {
  if (params.seqlen_q <= 64) {
    run_flash_fwd<Flash_fwd_kernel_traits<64, 64, 64, 4, false, false,
                                          cutlass::bfloat16_t>,
                  false, true>(params, stream);
    return;
  }
  run_flash_fwd<Flash_fwd_kernel_traits<64, 128, 64, 4, false, false,
                                        cutlass::bfloat16_t>,
                false, true>(params, stream);
}

}  // namespace FLASH_NAMESPACE
