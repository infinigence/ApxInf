// OpenDAS pure HIP forward (revisions and build steps in doc/dcu-pi05.md).
// Keep uneven-K checks enabled: only 72 columns of the 96-wide tile are valid.
#include "common.h"
#include "src/flash_fwd_launch_template.h"

extern "C" int apxinf_dcu_das_attention(const void* q, const void* k, const void* v, void* out,
                                         int batch, int queries, int heads, int kv_heads, int dim,
                                         int keys, int64_t kv_batch_stride, void* lse, float scale,
                                         void* stream) {
  if (!q || !k || !v || !out || !lse || batch <= 0 || batch > 65535 ||
      queries <= 0 || keys <= 0 || keys > INT32_MAX - 127 ||
      !((dim == 72 && heads == 16 && kv_heads == 16) ||
        (dim == 256 && heads == 8 && kv_heads == 1)) ||
      queries > INT32_MAX / heads / batch || kv_batch_stride % 8 != 0 ||
      kv_batch_stride < int64_t(keys) * kv_heads * dim) {
    return apxinf_dcu::kInvalidArgument;
  }

  // The vector copies use 128-bit words. All rows are multiples of 8 BF16.
  if (((uintptr_t(q) | uintptr_t(k) | uintptr_t(v) | uintptr_t(out)) & 15) ||
      uintptr_t(lse) % alignof(float) != 0) {
    return apxinf_dcu::kInvalidArgument;
  }

  // Flash_fwd_params stores all strides in elements. K/V can have spare
  // capacity after the valid prefix, so their batch stride is independent.
  Flash_fwd_params p{};
  p.q_ptr = const_cast<void*>(q);
  p.k_ptr = const_cast<void*>(k);
  p.v_ptr = const_cast<void*>(v);
  p.o_ptr = out;
  p.softmax_lse_ptr = lse;
  p.b = batch;
  p.h = heads;
  p.h_k = kv_heads;
  p.h_h_k_ratio = heads / kv_heads;
  p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = dim;
  p.q_row_stride = p.o_row_stride = heads * dim;
  p.k_row_stride = p.v_row_stride = kv_heads * dim;
  p.q_batch_stride = p.o_batch_stride = queries * p.q_row_stride;
  p.k_batch_stride = p.v_batch_stride = kv_batch_stride;
  p.seqlen_q = queries;
  p.seqlen_k = keys;
  p.seqlen_q_rounded = (queries + 127) / 128 * 128;
  p.seqlen_k_rounded = (keys + 127) / 128 * 128;
  p.d = p.d_value = dim;
  p.d_rounded = p.d_value_rounded = (dim + 31) / 32 * 32;
  p.scale_softmax = p.scale_softmax_rp_dropout = scale;
  p.scale_softmax_log2 = scale * M_LOG2E;
  p.p_dropout = p.rp_dropout = 1.0f;  // probability of keeping an element
  p.p_dropout_in_uint8_t = 255;
  p.window_size_left = p.window_size_right = -1;
  p.is_bf16 = p.is_seqlens_k_cumulative = true;
  p.num_splits = 1;

  // OpenDAS's 64-query tile covers a whole action chunk in one block per
  // head and gives the long MQA prefix twice as many blocks as the 128 tile.
  using BF16 = cutlass::bfloat16_t;
  using Vision = Flash_fwd_kernel_16x64_prefetch_traits_dim96<96, 64, 64, 4, BF16, 3>;
  using Gemma = Flash_fwd_kernel_16x64_prefetch_traits_dim256<256, 64, 64, 4, BF16, 3>;
  try {
    if (dim == 72) {
      run_flash_fwd_16x64_prefetch<Vision, false, false>(p, apxinf_dcu::as_stream(stream));
    } else {
      run_flash_fwd_16x64_prefetch<Gemma, false, false>(p, apxinf_dcu::as_stream(stream));
    }
  } catch (...) {
    // The OpenDAS launch check throws on HIP errors. Never cross the C ABI.
    return hipErrorLaunchFailure;
  }
  return apxinf_dcu::last_launch_status();
}
