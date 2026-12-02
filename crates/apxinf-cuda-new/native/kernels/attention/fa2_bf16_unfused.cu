#include <cuda_runtime.h>
#include <cutlass/numeric_types.h>

#undef FLASH_NAMESPACE
#define FLASH_NAMESPACE apxinf_cuda_new_fa2_unfused
#define UNFUSE_FMA
#include "flash_attn/flash_fwd_launch_template.h"

namespace apxinf::cuda_new::cutlass_ops {

int fa2_bf16_unfused(const void* query, const void* key, const void* value,
                     void* output, void* softmax_lse, int batch,
                     int query_tokens, int key_tokens, int query_heads,
                     int kv_heads, int head_dim, float scale, bool causal,
                     cudaStream_t stream) {
  if (query == nullptr || key == nullptr || value == nullptr || output == nullptr ||
      softmax_lse == nullptr || batch <= 0 || query_tokens <= 0 || key_tokens <= 0 ||
      query_heads <= 0 || kv_heads <= 0 || query_heads % kv_heads != 0 ||
      (head_dim != 72 && head_dim != 128) || (head_dim == 72 && causal) ||
      (causal && key_tokens < query_tokens)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  FLASH_NAMESPACE::Flash_fwd_params parameters{};
  parameters.is_bf16 = true;
  parameters.q_ptr = const_cast<void*>(query);
  parameters.k_ptr = const_cast<void*>(key);
  parameters.v_ptr = const_cast<void*>(value);
  parameters.o_ptr = output;
  parameters.softmax_lse_ptr = softmax_lse;
  parameters.q_row_stride = parameters.o_row_stride = static_cast<int64_t>(query_heads) * head_dim;
  parameters.k_row_stride = parameters.v_row_stride = static_cast<int64_t>(kv_heads) * head_dim;
  parameters.q_batch_stride = parameters.o_batch_stride = parameters.q_row_stride * query_tokens;
  parameters.k_batch_stride = parameters.v_batch_stride = parameters.k_row_stride * key_tokens;
  parameters.q_head_stride = parameters.k_head_stride = parameters.v_head_stride = parameters.o_head_stride = head_dim;
  parameters.b = batch;
  parameters.h = query_heads;
  parameters.h_k = kv_heads;
  parameters.h_h_k_ratio = query_heads / kv_heads;
  parameters.seqlen_q = query_tokens;
  parameters.seqlen_k = key_tokens;
  parameters.seqlen_q_rounded = (query_tokens + 127) / 128 * 128;
  parameters.seqlen_k_rounded = (key_tokens + 127) / 128 * 128;
  parameters.d = head_dim;
  parameters.d_rounded = (head_dim + 31) / 32 * 32;
  parameters.scale_softmax = scale;
  parameters.scale_softmax_log2 = static_cast<float>(scale * 1.4426950408889634074);
  parameters.scale_softmax_rp_dropout = scale;
  parameters.p_dropout = parameters.rp_dropout = 1.0f;
  parameters.p_dropout_in_uint8_t = 255;
  parameters.is_causal = causal;
  parameters.window_size_left = parameters.window_size_right = -1;
  if (causal) parameters.window_size_right = 0;
  parameters.is_seqlens_k_cumulative = true;
  parameters.num_splits = 1;
  if (head_dim == 72) {
    FLASH_NAMESPACE::run_mha_fwd_hdim96<cutlass::bfloat16_t, false>(parameters, stream);
  } else if (causal) {
    FLASH_NAMESPACE::run_mha_fwd_hdim128<cutlass::bfloat16_t, true>(parameters, stream);
  } else {
    FLASH_NAMESPACE::run_mha_fwd_hdim128<cutlass::bfloat16_t, false>(parameters, stream);
  }
  return static_cast<int>(cudaGetLastError());
}

}
