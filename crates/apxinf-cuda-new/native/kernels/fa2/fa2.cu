// Raw-pointer forward wrapper for the vendored FlashAttention-2 SM80
// kernels. The upstream kernel sources and their license live under fa2/.

#include <cuda_runtime.h>
#include <cutlass/numeric_types.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "flash_attn/flash.h"
#include "flash_attn/namespace_config.h"
#include "short_kv_bf16.cuh"
#include "short_self_rms_rope_bf16.cuh"
#include "cross_rms_bf16.cuh"
#if defined(APXINF_SEGMENTED_ATTENTION_SM110)
#include "packed_bf16_attention72.cuh"
#include "grouped_prefill_bf16.cuh"
#endif

namespace FLASH_NAMESPACE {

void run_decode_splitkv_bf16_hdim256(Flash_fwd_params& params, cudaStream_t stream);
void run_decode_splitkv_bf16_hdim128(Flash_fwd_params& params, cudaStream_t stream);

template <typename Element, int HeadDim, bool IsCausal>
void run_mha_fwd_(Flash_fwd_params& params, cudaStream_t stream);

}  // namespace FLASH_NAMESPACE

namespace {

constexpr float kLog2E = 1.4426950408889634074f;

void fill_params(FLASH_NAMESPACE::Flash_fwd_params& params, bool is_bf16,
                 const void* q, const void* k, const void* v, void* output,
                 void* softmax_lse, int batch, int query_tokens,
                 int key_tokens, int query_heads, int kv_heads, int head_dim,
                 float softmax_scale) {
  params = {};
  params.is_bf16 = is_bf16;
  params.q_ptr = const_cast<void*>(q);
  params.k_ptr = const_cast<void*>(k);
  params.v_ptr = const_cast<void*>(v);
  params.o_ptr = output;
  params.softmax_lse_ptr = softmax_lse;

  const int64_t q_row_stride = static_cast<int64_t>(query_heads) * head_dim;
  const int64_t kv_row_stride = static_cast<int64_t>(kv_heads) * head_dim;
  params.q_batch_stride = static_cast<int64_t>(query_tokens) * q_row_stride;
  params.k_batch_stride = static_cast<int64_t>(key_tokens) * kv_row_stride;
  params.v_batch_stride = params.k_batch_stride;
  params.o_batch_stride = params.q_batch_stride;
  params.q_row_stride = q_row_stride;
  params.k_row_stride = kv_row_stride;
  params.v_row_stride = kv_row_stride;
  params.o_row_stride = q_row_stride;
  params.q_head_stride = head_dim;
  params.k_head_stride = head_dim;
  params.v_head_stride = head_dim;
  params.o_head_stride = head_dim;

  params.b = batch;
  params.h = query_heads;
  params.h_k = kv_heads;
  params.h_h_k_ratio = query_heads / kv_heads;
  params.seqlen_q = query_tokens;
  params.seqlen_k = key_tokens;
  params.seqlen_q_rounded = ((query_tokens + 127) / 128) * 128;
  params.seqlen_k_rounded = ((key_tokens + 127) / 128) * 128;
  params.d = head_dim;
  params.d_rounded = (head_dim + 31) & ~31;

  params.scale_softmax = softmax_scale;
  params.scale_softmax_log2 = softmax_scale * kLog2E;
  params.scale_softmax_rp_dropout = softmax_scale;
  params.p_dropout = 1.0f;
  params.p_dropout_in_uint8_t = 255;
  params.rp_dropout = 1.0f;

  params.is_causal = false;
  params.window_size_left = -1;
  params.window_size_right = -1;
  params.is_seqlens_k_cumulative = true;
  params.num_splits = 1;
}

bool aligned(const void* p) { return p && (reinterpret_cast<std::uintptr_t>(p) & 15) == 0; }

}  // namespace

namespace apxinf::cuda_new::cutlass_ops::detail {

using ShortSelfTraits = ::Flash_fwd_kernel_traits<96, 16, 16, 1, false, false, cutlass::bfloat16_t>;

__global__ void self_rope96(__grid_constant__ const FLASH_NAMESPACE::Flash_fwd_params params,
                            const void* cos, const void* sin, float eps) {
    FLASH_NAMESPACE::short_self_rms_rope_body<ShortSelfTraits, false, false, false,
        false, false, true, false, false>(params, 0, blockIdx.z, 0, cos, sin, eps);
}

}  // namespace apxinf::cuda_new::cutlass_ops::detail

extern "C" cudaError_t apxinf_fa2_bf16_short_self_rms_rope(
    const void* q, const void* k, const void* v, const void* cos, const void* sin,
    void* output, void* lse, float scale, float eps, cudaStream_t stream) {
    if (!stream || !aligned(q) || !aligned(k) || !aligned(v) || !aligned(cos) ||
        !aligned(sin) || !aligned(output) || !aligned(lse)) {
        return cudaErrorInvalidValue;
    }
    namespace detail = apxinf::cuda_new::cutlass_ops::detail;
    using detail::ShortSelfTraits;
    static_assert(ShortSelfTraits::kSmemSize == 9216 && ShortSelfTraits::kNThreads == 32);
    FLASH_NAMESPACE::Flash_fwd_params p{};
    fill_params(p, true, q, k, v, output, lse, 1, 10, 10, 8, 8, 96, scale);
    detail::self_rope96<<<dim3(1, 1, 8), 320, ShortSelfTraits::kSmemSize, stream>>>(p, cos, sin, eps);
    return cudaGetLastError();
}

namespace apxinf::cuda_new::cutlass_ops::detail {

using CrossRmsTraits = ::Flash_fwd_kernel_traits<96, 16, 64, 1, false, false, cutlass::bfloat16_t>;
constexpr int kCrossRmsSharedBytes = CrossRmsTraits::kSmemSize + 2 * 64 * 96 * 2 + 2 * 16 * 64 * sizeof(float);
static_assert(CrossRmsTraits::kNThreads == 32 && kCrossRmsSharedBytes == 60416);

__global__ void cross_rms96(__grid_constant__ const FLASH_NAMESPACE::Flash_fwd_params params,
                            float eps, const void* unit) {
    FLASH_NAMESPACE::cross_rms_body<CrossRmsTraits, false, false, false,
        false, false, true, false, false>(params, 0, blockIdx.z, 0, eps, unit);
}

}  // namespace apxinf::cuda_new::cutlass_ops::detail

extern "C" cudaError_t apxinf_fa2_prepare_cross_rms(int device, int* supported) {
    namespace detail = apxinf::cuda_new::cutlass_ops::detail;
    *supported = 0;
    int limit = 0;
    auto status = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status != cudaSuccess || limit < detail::kCrossRmsSharedBytes) return status;
    status = cudaFuncSetAttribute(detail::cross_rms96, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  detail::kCrossRmsSharedBytes);
    if (status == cudaSuccess) *supported = 1;
    return status;
}

extern "C" cudaError_t apxinf_fa2_cross_rms(
    const void* q, const void* k, const void* v, const void* unit, void* output,
    void* lse, int key_rows, float scale, float eps, cudaStream_t stream) {
    if ((key_rows != 495 && key_rows != 487 && key_rows != 485) || !stream ||
        !aligned(q) || !aligned(k) || !aligned(v) || !aligned(unit) || !aligned(output) || !aligned(lse)) {
        return cudaErrorInvalidValue;
    }
    namespace detail = apxinf::cuda_new::cutlass_ops::detail;
    FLASH_NAMESPACE::Flash_fwd_params params{};
    fill_params(params, true, q, k, v, output, lse, 1, 10, key_rows, 8, 8, 96, scale);
    detail::cross_rms96<<<dim3(1, 1, 8), 384, detail::kCrossRmsSharedBytes, stream>>>(params, eps, unit);
    return cudaGetLastError();
}

#if defined(APXINF_SEGMENTED_ATTENTION_SM110)
namespace apxinf::cuda_new::cutlass_ops::detail {
using PackedAttention72Traits = ::Flash_fwd_kernel_traits<96, 128, 64, 4, false, false, cutlass::bfloat16_t>;
using PackedAttention72Mma = cute::TiledMMA<cute::MMA_Atom<cute::SM80_16x8x16_F32BF16BF16F32_TN>,
    cute::Layout<cute::Shape<cute::_4, cute::_1, cute::_1>>, cute::Tile<cute::_64, cute::_16, cute::_16>>;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static_assert(std::is_same_v<PackedAttention72Mma, PackedAttention72Traits::TiledMma>);
#endif
static_assert(PackedAttention72Traits::kSmemSize == 49152 && PackedAttention72Traits::kNThreads == 128);

__global__ void packed_attention72(__grid_constant__ const FLASH_NAMESPACE::Flash_fwd_params params) {
    FLASH_NAMESPACE::packed_bf16_attention72_body<PackedAttention72Traits, false, false, false,
        false, false, false, false, false>(params, blockIdx.y, blockIdx.z, blockIdx.x);
}
}  // namespace apxinf::cuda_new::cutlass_ops::detail

extern "C" cudaError_t apxinf_fa2_prepare_packed_bf16_attention72(int device, int* supported) {
    namespace detail = apxinf::cuda_new::cutlass_ops::detail;
    *supported = 0;
    int limit = 0;
    auto status = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    constexpr int kSharedBytes = detail::PackedAttention72Traits::kSmemSize;
    if (status != cudaSuccess || limit < kSharedBytes) return status;
    status = cudaFuncSetAttribute(detail::packed_attention72, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kSharedBytes);
    if (status == cudaSuccess) *supported = 1;
    return status;
}

extern "C" cudaError_t apxinf_fa2_packed_bf16_attention72(
    const void* packed, void* output, void* lse, float scale, cudaStream_t stream) {
    if (!stream || !aligned(packed) || !aligned(output) || !aligned(lse)) return cudaErrorInvalidValue;
    namespace detail = apxinf::cuda_new::cutlass_ops::detail;
    constexpr int kTokens = 729, kHeads = 16, kHeadDim = 72;
    constexpr int kPlaneBytes = kHeads * kHeadDim * sizeof(cutlass::bfloat16_t);
    const auto* q = static_cast<const char*>(packed);
    FLASH_NAMESPACE::Flash_fwd_params params{};
    fill_params(params, true, q, q + kPlaneBytes, q + 2 * kPlaneBytes, output, lse,
                2, kTokens, kTokens, kHeads, kHeads, kHeadDim, scale);
    params.q_row_stride *= 3;
    params.k_row_stride *= 3;
    params.v_row_stride *= 3;
    params.q_batch_stride *= 3;
    params.k_batch_stride *= 3;
    params.v_batch_stride *= 3;
    using Traits = detail::PackedAttention72Traits;
    detail::packed_attention72<<<dim3((kTokens + 127) / 128, 2, kHeads), Traits::kNThreads,
                                 Traits::kSmemSize, stream>>>(params);
    return cudaGetLastError();
}

namespace apxinf::cuda_new::cutlass_ops::detail {
using GroupedPrefillTraits = ::Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, cutlass::bfloat16_t>;
struct GroupedPrefillParams { FLASH_NAMESPACE::Flash_fwd_params segments[4]; };
static_assert(sizeof(GroupedPrefillParams) <= 4096 && GroupedPrefillTraits::kSmemSize == 49152);

constexpr int kPackedKvRows = 400;
constexpr int kKvRowVectors = 8 * 128 * sizeof(cutlass::bfloat16_t) / sizeof(uint4);

__global__ void gather_grouped_prefill_kv(
    const uint4* k, const uint4* v, uint4* packed_k, uint4* packed_v) {
    const int row = blockIdx.x;
    // The first image's keys skip the middle causal segment at rows 202..205.
    const int source_row = row + (row >= 202 ? 3 : 0);
    const int source = source_row * kKvRowVectors + threadIdx.x;
    const int target = row * kKvRowVectors + threadIdx.x;
    packed_k[target] = k[source];
    packed_v[target] = v[source];
}

__global__ void grouped_prefill_bf16(__grid_constant__ const GroupedPrefillParams params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned tile = blockIdx.x;
    const int head = blockIdx.z;
    if (tile == 0 || tile >= 9) {
        FLASH_NAMESPACE::prefill_grouped_rowblock<GroupedPrefillTraits, false, true, false,
            false, false, true, false, false>(params.segments[tile == 0 ? 0 : 3], head, tile == 0 ? 0 : tile - 9);
    } else {
        const auto& segment = params.segments[tile < 5 ? 1 : 2];
        const unsigned row_tile = (tile - 1) % 4;
        if (row_tile == 3) {
            // The last six rows fold four query heads sharing one KV head into one CTA.
            if (head % 4 == 0) {
                FLASH_NAMESPACE::prefill_grouped_rowblock<GroupedPrefillTraits, false, false, false,
                    false, false, true, false, false, true>(segment, head, row_tile);
            }
        } else {
            FLASH_NAMESPACE::prefill_grouped_rowblock<GroupedPrefillTraits, false, false, false,
                false, false, true, false, false>(segment, head, row_tile);
        }
    }
#endif
}
}  // namespace apxinf::cuda_new::cutlass_ops::detail

extern "C" cudaError_t apxinf_fa2_prepare_grouped_prefill(int device, int* supported) {
    using namespace apxinf::cuda_new::cutlass_ops::detail;
    if (!supported) return cudaErrorInvalidValue;
    *supported = 0;
    int shared = 0;
    auto status = cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status != cudaSuccess || shared < GroupedPrefillTraits::kSmemSize) return status;
    status = cudaFuncSetAttribute(grouped_prefill_bf16, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  GroupedPrefillTraits::kSmemSize);
    *supported = status == cudaSuccess;
    return status;
}

extern "C" cudaError_t apxinf_fa2_gather_grouped_prefill_kv(
    const void* k, const void* v, void* packed_k, void* packed_v, cudaStream_t stream) {
    using namespace apxinf::cuda_new::cutlass_ops::detail;
    if (!stream || !aligned(k) || !aligned(v) || !aligned(packed_k) || !aligned(packed_v)) {
        return cudaErrorInvalidValue;
    }
    gather_grouped_prefill_kv<<<kPackedKvRows, kKvRowVectors, 0, stream>>>(
        static_cast<const uint4*>(k), static_cast<const uint4*>(v),
        static_cast<uint4*>(packed_k), static_cast<uint4*>(packed_v));
    return cudaGetLastError();
}

extern "C" cudaError_t apxinf_fa2_grouped_prefill(
    const void* q, const void* k, const void* v, const void* packed_k, const void* packed_v,
    void* out, void* lse, int tokens, float scale, cudaStream_t stream) {
    using namespace apxinf::cuda_new::cutlass_ops::detail;
    if (!stream || !aligned(q) || !aligned(k) || !aligned(v) || !aligned(packed_k) ||
        !aligned(packed_v) || !aligned(out) || !aligned(lse) ||
        (tokens != 487 && tokens != 489 && tokens != 497)) return cudaErrorInvalidValue;

    constexpr int kRowBytes = 32 * 128 * sizeof(cutlass::bfloat16_t);
    const int starts[] = {0, 4, 205, 403};
    const int queries[] = {4, 198, 198, tokens - 403};
    const int keys[] = {4, 400, 403, tokens};
    GroupedPrefillParams params{};
    auto* lse_row = static_cast<float*>(lse);
    for (int i = 0; i < 4; ++i) {
        auto& segment = params.segments[i];
        fill_params(segment, true, static_cast<const char*>(q) + starts[i] * kRowBytes,
                    i == 1 ? packed_k : k, i == 1 ? packed_v : v,
                    static_cast<char*>(out) + starts[i] * kRowBytes, lse_row,
                    1, queries[i], keys[i], 32, 8, 128, scale);
        segment.is_causal = i == 0 || i == 3;
        if (segment.is_causal) segment.window_size_right = 0;
        lse_row += queries[i] * 32;
    }
    grouped_prefill_bf16<<<dim3(11, 1, 32), GroupedPrefillTraits::kNThreads,
                           GroupedPrefillTraits::kSmemSize, stream>>>(params);
    return cudaGetLastError();
}
#endif

namespace apxinf::cuda_new::cutlass_ops {

int fa2_bf16_decode_splitkv(const void* q, const void* k, const void* v,
                           void* output, void* workspace, int key_tokens,
                           float softmax_scale, cudaStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || output == nullptr ||
      workspace == nullptr || key_tokens < 128) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  FLASH_NAMESPACE::Flash_fwd_params params;
  fill_params(params, true, q, k, v, output, workspace, 1, 1, key_tokens,
              24, 4, 256, softmax_scale);
  params.h = 4;
  params.h_h_k_ratio = 1;
  params.seqlen_q = 6;
  params.q_row_stride = 256;
  params.o_row_stride = 256;
  params.q_head_stride = 6 * 256;
  params.o_head_stride = 6 * 256;
  params.num_splits = 5;
  const char* split_count = std::getenv("APXINF_FA2_DECODE_SPLITS");
  if (split_count != nullptr) {
    if (std::strcmp(split_count, "1") == 0) {
      params.num_splits = 1;
    } else if (std::strcmp(split_count, "5") != 0) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
  }
  params.softmax_lseaccum_ptr = static_cast<float*>(workspace) + 24;
  params.oaccum_ptr = static_cast<float*>(workspace) + 24 + 5 * 24;
  FLASH_NAMESPACE::run_decode_splitkv_bf16_hdim256(params, stream);
  return static_cast<int>(cudaSuccess);
}

int fa2_bf16_decode_splitkv_dynamic(const void* q, const void* k, const void* v,
                                   void* output, void* workspace,
                                   const void* seqused_device, int key_capacity,
                                   float softmax_scale, cudaStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || output == nullptr ||
      workspace == nullptr || seqused_device == nullptr ||
      key_capacity <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  FLASH_NAMESPACE::Flash_fwd_params params;
  fill_params(params, true, q, k, v, output, workspace, 1, 1, key_capacity,
              16, 8, 128, softmax_scale);
  params.seqused_k = const_cast<int*>(static_cast<const int*>(seqused_device));
  params.num_splits = 5;
  params.softmax_lseaccum_ptr = static_cast<float*>(workspace) + 16;
  params.oaccum_ptr = static_cast<float*>(workspace) + 16 + 5 * 16;
  FLASH_NAMESPACE::run_decode_splitkv_bf16_hdim128(params, stream);
  return static_cast<int>(cudaSuccess);
}

template <typename Element>
int fa2(
    const void* q, const void* k, const void* v, void* output,
    void* softmax_lse, int batch, int query_tokens, int key_tokens,
    int query_heads, int kv_heads, int head_dim, float softmax_scale,
    cudaStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || output == nullptr ||
      softmax_lse == nullptr || batch <= 0 || query_tokens <= 0 ||
      key_tokens <= 0 || query_heads <= 0 || kv_heads <= 0 || head_dim <= 0 ||
      head_dim > 256 || query_heads % kv_heads != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  FLASH_NAMESPACE::Flash_fwd_params params;
  fill_params(params, std::is_same<Element, cutlass::bfloat16_t>::value,
              q, k, v, output, softmax_lse, batch, query_tokens,
              key_tokens, query_heads, kv_heads, head_dim, softmax_scale);
  params.is_causal = false;
  if constexpr (std::is_same<Element, cutlass::bfloat16_t>::value) {
    if (head_dim == 64 && query_heads == 16 && kv_heads == 16 &&
        query_tokens == 256 && key_tokens == 256 && (batch == 1 || batch == 2)) {
      FLASH_NAMESPACE::run_mha_fwd_<Element, 64, false>(params, stream);
      return static_cast<int>(cudaSuccess);
    }
  }
  if (head_dim <= 96) {
    FLASH_NAMESPACE::run_mha_fwd_<Element, 96, false>(params, stream);
  } else if (head_dim <= 128) {
    FLASH_NAMESPACE::run_mha_fwd_<Element, 128, false>(params, stream);
  } else {
    FLASH_NAMESPACE::run_mha_fwd_<Element, 256, false>(params, stream);
  }
  return static_cast<int>(cudaSuccess);
}

template <typename Element>
int fa2_packed_qkv(const void* q, const void* k, const void* v, void* output,
                   void* softmax_lse, int batch, int tokens, int heads,
                   int head_dim, float softmax_scale, cudaStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || output == nullptr ||
      softmax_lse == nullptr || batch <= 0 || tokens <= 0 || heads <= 0 ||
      head_dim <= 0 || head_dim > 256) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  FLASH_NAMESPACE::Flash_fwd_params params;
  fill_params(params, std::is_same<Element, cutlass::bfloat16_t>::value,
              q, k, v, output, softmax_lse, batch, tokens, tokens, heads,
              heads, head_dim, softmax_scale);
  const int64_t packed_row_stride = static_cast<int64_t>(3) * heads * head_dim;
  const int64_t packed_batch_stride =
      static_cast<int64_t>(tokens) * packed_row_stride;
  params.q_row_stride = packed_row_stride;
  params.k_row_stride = packed_row_stride;
  params.v_row_stride = packed_row_stride;
  params.q_batch_stride = packed_batch_stride;
  params.k_batch_stride = packed_batch_stride;
  params.v_batch_stride = packed_batch_stride;
  if (head_dim <= 96) {
    FLASH_NAMESPACE::run_mha_fwd_<Element, 96, false>(params, stream);
  } else {
    FLASH_NAMESPACE::run_mha_fwd_<Element, 256, false>(params, stream);
  }
  return static_cast<int>(cudaSuccess);
}

template <typename Element>
int fa2_causal(
    const void* q, const void* k, const void* v, void* output,
    void* softmax_lse, int batch, int query_tokens, int key_tokens,
    int query_heads, int kv_heads, int head_dim, float softmax_scale,
    cudaStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || output == nullptr ||
      softmax_lse == nullptr || batch <= 0 || query_tokens <= 0 ||
      key_tokens < query_tokens || query_heads <= 0 || kv_heads <= 0 ||
      head_dim <= 0 || head_dim > 256 || query_heads % kv_heads != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  FLASH_NAMESPACE::Flash_fwd_params params;
  fill_params(params, std::is_same<Element, cutlass::bfloat16_t>::value,
              q, k, v, output, softmax_lse, batch, query_tokens,
              key_tokens, query_heads, kv_heads, head_dim, softmax_scale);
  params.is_causal = true;
  params.window_size_right = 0;
  if (head_dim <= 128) {
    FLASH_NAMESPACE::run_mha_fwd_<Element, 128, true>(params, stream);
  } else {
    FLASH_NAMESPACE::run_mha_fwd_<Element, 256, true>(params, stream);
  }
  return static_cast<int>(cudaSuccess);
}

template <typename Element, bool IsCausal>
int fa2_splitkv(
    const void* q, const void* k, const void* v, void* output,
    void* softmax_lse, void* softmax_lse_accum, void* o_accum, int batch,
    int query_tokens, int key_tokens, int query_heads, int kv_heads,
    int head_dim, float softmax_scale, int num_splits, cudaStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || output == nullptr ||
      softmax_lse == nullptr || softmax_lse_accum == nullptr ||
      o_accum == nullptr || batch <= 0 || query_tokens <= 0 ||
      key_tokens <= 0 || query_heads <= 0 || kv_heads <= 0 || head_dim <= 0 ||
      head_dim > 256 || query_heads % kv_heads != 0 || num_splits <= 1 ||
      num_splits > 128) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  FLASH_NAMESPACE::Flash_fwd_params params;
  fill_params(params, std::is_same<Element, cutlass::bfloat16_t>::value,
              q, k, v, output, softmax_lse, batch, query_tokens,
              key_tokens, query_heads, kv_heads, head_dim, softmax_scale);
  params.is_causal = IsCausal;
  if constexpr (IsCausal) {
    params.window_size_right = 0;
  }
  params.num_splits = num_splits;
  params.softmax_lseaccum_ptr = softmax_lse_accum;
  params.oaccum_ptr = o_accum;
  if (head_dim == 128) {
    FLASH_NAMESPACE::run_mha_fwd_splitkv_dispatch<Element, 128, IsCausal>(
        params, stream);
  } else if (head_dim == 256) {
    FLASH_NAMESPACE::run_mha_fwd_splitkv_dispatch<Element, 256, IsCausal>(
        params, stream);
  } else {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  return static_cast<int>(cudaSuccess);
}

int fa2_bf16_short_kv(const void* q, const void* k, const void* v,
                       void* output, void* softmax_lse, int batch,
                       float softmax_scale, cudaStream_t stream) {
  // Grid Y is limited to 65535. Head and row strides are multiples of two
  // BF16 values; the provider registry checks the base binding alignment.
  if (batch <= 0 || batch > 65535) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  FLASH_NAMESPACE::Flash_fwd_params params;
  fill_params(params, true, q, k, v, output, softmax_lse, batch, 1, 4,
              16, 16, 72, softmax_scale);
  detail::short_kv_bf16<<<dim3(1, batch, 4), 128, 0, stream>>>(params);
  return static_cast<int>(cudaGetLastError());
}

int fa2_bf16(
    const void* q, const void* k, const void* v, void* output,
    void* softmax_lse, int batch, int query_tokens, int key_tokens,
    int query_heads, int kv_heads, int head_dim, float softmax_scale,
    cudaStream_t stream) {
  return fa2<cutlass::bfloat16_t>(
      q, k, v, output, softmax_lse, batch, query_tokens, key_tokens,
      query_heads, kv_heads, head_dim, softmax_scale, stream);
}

int fa2_bf16_causal(
    const void* q, const void* k, const void* v, void* output,
    void* softmax_lse, int batch, int query_tokens, int key_tokens,
    int query_heads, int kv_heads, int head_dim, float softmax_scale,
    cudaStream_t stream) {
  return fa2_causal<cutlass::bfloat16_t>(
      q, k, v, output, softmax_lse, batch, query_tokens, key_tokens,
      query_heads, kv_heads, head_dim, softmax_scale, stream);
}

int fa2_bf16_causal_head_major(
    const void* q, const void* k_cache, const void* v_cache, void* output,
    void* softmax_lse, int batch, int query_tokens, int key_tokens,
    int key_capacity, int query_heads, int kv_heads, int head_dim,
    float softmax_scale, cudaStream_t stream) {
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      output == nullptr || softmax_lse == nullptr || batch <= 0 ||
      query_tokens <= 0 || key_tokens < query_tokens ||
      key_capacity < key_tokens || query_heads <= 0 || kv_heads <= 0 ||
      head_dim <= 0 || head_dim > 256 || query_heads % kv_heads != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  FLASH_NAMESPACE::Flash_fwd_params params;
  fill_params(params, true, q, k_cache, v_cache, output, softmax_lse, batch,
              query_tokens, key_tokens, query_heads, kv_heads, head_dim,
              softmax_scale);
  params.k_row_stride = head_dim;
  params.v_row_stride = head_dim;
  params.k_head_stride = static_cast<int64_t>(key_capacity) * head_dim;
  params.v_head_stride = static_cast<int64_t>(key_capacity) * head_dim;
  params.k_batch_stride = static_cast<int64_t>(kv_heads) * params.k_head_stride;
  params.v_batch_stride = params.k_batch_stride;
  params.is_causal = true;
  params.window_size_right = 0;
  if (head_dim <= 128) {
    FLASH_NAMESPACE::run_mha_fwd_<cutlass::bfloat16_t, 128, true>(params, stream);
  } else {
    FLASH_NAMESPACE::run_mha_fwd_<cutlass::bfloat16_t, 256, true>(params, stream);
  }
  return static_cast<int>(cudaSuccess);
}

int fa2_bf16_splitkv(
    const void* q, const void* k, const void* v, void* output,
    void* softmax_lse, void* softmax_lse_accum, void* o_accum, int batch,
    int query_tokens, int key_tokens, int query_heads, int kv_heads,
    int head_dim, float softmax_scale, int num_splits, cudaStream_t stream) {
  return fa2_splitkv<cutlass::bfloat16_t, false>(
      q, k, v, output, softmax_lse, softmax_lse_accum, o_accum, batch,
      query_tokens, key_tokens, query_heads, kv_heads, head_dim, softmax_scale,
      num_splits, stream);
}

int fa2_bf16_causal_splitkv(
    const void* q, const void* k, const void* v, void* output,
    void* softmax_lse, void* softmax_lse_accum, void* o_accum, int batch,
    int query_tokens, int key_tokens, int query_heads, int kv_heads,
    int head_dim, float softmax_scale, int num_splits, cudaStream_t stream) {
  return fa2_splitkv<cutlass::bfloat16_t, true>(
      q, k, v, output, softmax_lse, softmax_lse_accum, o_accum, batch,
      query_tokens, key_tokens, query_heads, kv_heads, head_dim, softmax_scale,
      num_splits, stream);
}

int fa2_f16(
    const void* q, const void* k, const void* v, void* output,
    void* softmax_lse, int batch, int query_tokens, int key_tokens,
    int query_heads, int kv_heads, int head_dim, float softmax_scale,
    cudaStream_t stream) {
  return fa2<cutlass::half_t>(
      q, k, v, output, softmax_lse, batch, query_tokens, key_tokens,
      query_heads, kv_heads, head_dim, softmax_scale, stream);
}

int fa2_f16_splitkv(
    const void* q, const void* k, const void* v, void* output,
    void* softmax_lse, void* softmax_lse_accum, void* o_accum, int batch,
    int query_tokens, int key_tokens, int query_heads, int kv_heads,
    int head_dim, float softmax_scale, int num_splits, cudaStream_t stream) {
  return fa2_splitkv<cutlass::half_t, false>(
      q, k, v, output, softmax_lse, softmax_lse_accum, o_accum, batch,
      query_tokens, key_tokens, query_heads, kv_heads, head_dim, softmax_scale,
      num_splits, stream);
}

int fa2_f16_packed_qkv(const void* q, const void* k, const void* v,
                       void* output, void* softmax_lse, int batch,
                       int tokens, int heads, int head_dim,
                       float softmax_scale, cudaStream_t stream) {
  return fa2_packed_qkv<cutlass::half_t>(
      q, k, v, output, softmax_lse, batch, tokens, heads, head_dim,
      softmax_scale, stream);
}

}  // namespace apxinf::cuda_new::cutlass_ops
