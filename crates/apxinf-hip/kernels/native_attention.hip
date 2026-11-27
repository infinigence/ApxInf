// Dense non-causal attention for `apxinf_hip::native`.
//
// Every pi05 attention is non-causal (cuda-new's `AttentionMask::None`):
// vision attends within each view, the prefix bidirectionally over itself, and
// the action expert's queries over the whole prefix plus every action row.
// One kernel covers all three:
//
//   q   [batch, q_tokens, q_heads, head_dim]   rows `q_token_stride` apart
//   k,v batch b, token j, KV head g at  b * kv_batch_stride + j * kv_token_stride + g * head_dim
//   out [batch, q_tokens, q_heads, head_dim]   contiguous
//
// with query head h reading KV head h / (q_heads / kv_heads). The strides let
// the action expert read a prefix cache that holds more rows than it attends,
// and let the fused DiT projection attend straight out of the packed
// `[rows, q_width + 2 * kv_width]` GEMM output, where q's rows sit
// `q_width + 2 * kv_width` elements apart.
//
// One block per (query token, query head, batch); a single pass with an online
// softmax, so no score matrix is materialized. Scores, probabilities and the PV
// sum stay F32 and the output is rounded once. This is the correctness
// kernel; the tuned kernels are milestone C.

#include "common.h"

#include <type_traits>

namespace {

using namespace apxinf_hip;
using bf16 = uint16_t;


// Dynamic shared memory: q and acc (head_dim floats each), then the tile's
// probabilities and a reduction buffer (blockDim floats each).
__global__ void attention_kernel(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                                 float* lse, int q_tokens, int q_heads, int kv_heads, int head_dim,
                                 int kv_tokens, int64_t kv_batch_stride, int64_t kv_token_stride,
                                 int64_t q_token_stride, float scale, int query_start,
                                 const unsigned char* is_image, int q_row0,
                                 const unsigned char* valid_key, int past_only) {
  extern __shared__ float smem[];
  float* q_s = smem;
  float* acc = q_s + head_dim;
  float* p_s = acc + head_dim;
  float* red = p_s + blockDim.x;

  const int i = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int tile = blockDim.x;
  const int64_t kv_base = static_cast<int64_t>(b) * kv_batch_stride +
                          static_cast<int64_t>(h / (q_heads / kv_heads)) * head_dim;
  // q may be a column section of a packed q/k/v projection, so its rows carry
  // an explicit stride; the output is always contiguous, so it keeps the
  // derived address.
  const int64_t q_row = static_cast<int64_t>(b) * q_tokens * q_token_stride +
                        static_cast<int64_t>(i) * q_token_stride +
                        static_cast<int64_t>(h) * head_dim;
  const int64_t out_base =
      ((static_cast<int64_t>(b) * q_tokens + i) * q_heads + h) * head_dim;
  // Causal masking: query row `i` sees keys [0, query_start + i]. A negative
  // `query_start` is the non-causal case, where every key is visible. The
  // masked keys are never visited rather than scored and discarded, so the
  // online softmax still sees a finite maximum in every tile.
  //
  // `is_image` adds MolmoAct2's `token_type` rule: a query row whose token is
  // an image token also sees every image *key*, including ones past its own
  // causal bound and in other image blocks. Row `i+1` therefore has to sweep
  // the whole key axis whenever it is an image row, and the per-key predicate
  // below decides what is actually scored.
  const int image_row = q_row0 + i;
  const bool image_query = is_image != nullptr && is_image[image_row] != 0;
  const int causal_bound = query_start < 0 ? kv_tokens : min(kv_tokens, query_start + i + 1);
  // past_only scans every key: its allowed set (image keys past the causal
  // bound) lies beyond `limit`, so the causal early-exit would skip them.
  const int limit = past_only ? kv_tokens : (image_query ? kv_tokens : causal_bound);

  for (int d = tid; d < head_dim; d += tile) {
    q_s[d] = bf16_to_f32(q[q_row + d]);
    acc[d] = 0.0f;
  }
  __syncthreads();

  float running_max = -INFINITY;
  float running_sum = 0.0f;
  for (int t0 = 0; t0 < limit; t0 += tile) {
    const int j = t0 + tid;
    float score = -INFINITY;
    // The key-validity bitmap is per batch: the MolmoAct2 pooling runs one
    // window per batch entry, so key `j` of batch `b` is its own byte. A
    // text-prefill call has batch 1 and a bitmap aligned with the key axis.
    const bool key_valid =
        valid_key == nullptr || valid_key[(int64_t)b * kv_tokens + j] != 0;
    // `past_only`: the complement of the causal part -- image rows attending
    // image keys *past* their own causal bound. With a causal call covering
    // [0, q] and this covering the image tail, the two key sets are disjoint
    // and an online-softmax merge is exact.
    const bool allowed =
        past_only ? (image_query && j >= causal_bound && is_image != nullptr && is_image[j] != 0)
                  : (j < causal_bound || (image_query && is_image != nullptr && is_image[j] != 0));
    if (j < limit && key_valid && allowed) {
      const bf16* key = k + kv_base + j * kv_token_stride;
      float dot = 0.0f;
      // Vectorized loads with the accumulation kept in `d` order: a scalar
      // 2-byte load per element is instruction-bound on this part (the same
      // finding as pi05's scalar-load campaign), and grouping the loads eight
      // at a time changes only how they are fetched, not the FMA sequence, so
      // the score is bit-identical to the scalar loop.
      const int d4 = head_dim & ~7;
      for (int d = 0; d < d4; d += 8) {
        const uint4 packed = *reinterpret_cast<const uint4*>(key + d);
        const uint32_t w[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float kv = bf16_to_f32(
              static_cast<uint16_t>(w[e >> 1] >> ((e & 1) * 16)));
          dot += q_s[d + e] * kv;
        }
      }
      for (int d = d4; d < head_dim; ++d) dot += q_s[d] * bf16_to_f32(key[d]);
      score = dot * scale;
    }

    red[tid] = score;
    __syncthreads();
    for (int stride = tile / 2; stride > 0; stride >>= 1) {
      if (tid < stride) red[tid] = fmaxf(red[tid], red[tid + stride]);
      __syncthreads();
    }
    // Without a mask, at least one key in every tile is in range, so the
    // maximum is finite. With one, a tile can be entirely masked out; then
    // `tile_max` is -inf and `exp(score - tile_max)` would be NaN, so the whole
    // block skips the tile. `tile_max` is uniform across threads, so the
    // skipped `__syncthreads()` calls are skipped by all of them together.
    const float tile_max = fmaxf(running_max, red[0]);
    __syncthreads();
    if (tile_max == -INFINITY) {
      continue;
    }

    const float p = j < limit ? expf(score - tile_max) : 0.0f;
    p_s[tid] = p;
    red[tid] = p;
    __syncthreads();
    for (int stride = tile / 2; stride > 0; stride >>= 1) {
      if (tid < stride) red[tid] += red[tid + stride];
      __syncthreads();
    }
    // exp(-inf) is 0 on the first tile, which zeroes the empty accumulator.
    const float correction = expf(running_max - tile_max);
    running_sum = running_sum * correction + red[0];

    const int in_tile = min(tile, limit - t0);
    for (int d = tid; d < head_dim; d += tile) {
      float a = acc[d] * correction;
      for (int t = 0; t < in_tile; ++t) {
        a += p_s[t] * bf16_to_f32(v[kv_base + (t0 + t) * kv_token_stride + d]);
      }
      acc[d] = a;
    }
    running_max = tile_max;
    __syncthreads();
  }

  // A row with no visible keys (the past-only mode's text rows) writes zeros
  // and reports -inf: a merge then gives it weight zero, and 0 * 0 is 0
  // rather than 0 * NaN.
  const float inverse_sum = (running_sum > 0.0f) ? 1.0f / running_sum : 0.0f;
  for (int d = tid; d < head_dim; d += tile) {
    out[out_base + d] = f32_to_bf16(acc[d] * inverse_sum);
  }
  // Row 0 of the block writes the log-sum-exp this row's merge needs:
  // lse = running_max + log(running_sum). -inf means "no visible key".
  if (tid == 0 && lse != nullptr) {
    const int64_t lse_index =
        (static_cast<int64_t>(b) * q_heads + h) * q_tokens + i;
    lse[lse_index] =
        (running_sum > 0.0f) ? (running_max + logf(running_sum)) : -INFINITY;
  }
}

}  // namespace

extern "C" int apxinf_hip_native_attention(const void* q, const void* k, const void* v, void* out,
                                           int batch, int q_tokens, int q_heads, int kv_heads,
                                           int head_dim, int kv_tokens, int64_t kv_batch_stride,
                                           int64_t kv_token_stride, int64_t q_token_stride,
                                           float scale, int query_start, void* stream) {
  if (batch <= 0 || q_tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 ||
      head_dim <= 0 || kv_tokens <= 0 || kv_token_stride < static_cast<int64_t>(kv_heads) * head_dim ||
      q_token_stride < static_cast<int64_t>(q_heads) * head_dim ||
      batch > 65535 || q_heads > 65535 || query_start < -1) {
    return kInvalidArgument;
  }
  const size_t shared =
      (2 * static_cast<size_t>(head_dim) + 2 * static_cast<size_t>(kAttentionBlock)) * sizeof(float);
  attention_kernel<<<dim3(q_tokens, q_heads, batch), kAttentionBlock, shared, as_stream(stream)>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<const bf16*>(v),
      static_cast<bf16*>(out), nullptr, q_tokens, q_heads, kv_heads, head_dim, kv_tokens,
      kv_batch_stride, kv_token_stride, q_token_stride, scale, query_start, nullptr, 0, nullptr, 0);
  return last_launch_status();
}

// `apxinf_hip_native_attention` plus MolmoAct2's query-type mask: a query row
// whose `is_image` byte is set also sees every image key, not just the keys
// inside its causal bound. `is_image` holds one byte per key row (1 = image
// token) and is indexed by the key row, so a prefill (query rows aligned with
// key rows) passes `q_row0 = 0`.
// `apxinf_hip_native_attention` plus two optional per-key bitmaps, either of
// which may be null:
//
//   is_image   1 = the key is an image token. A query row whose `is_image`
//              byte is set also sees every image key, not just the keys inside
//              its causal bound (MolmoAct2's `token_type` mask).
//   valid_key  0 = the key is removed outright. MolmoAct2's pooling attention
//              uses this for the patches a 2x2 window leaves out at the grid
//              edge; without it the zero-filled rows would score 0 and still
//              take softmax weight.

// The same attention as `attention_kernel`, with a tile of `ROWS` query rows
// per block instead of one.
//
// The one-row kernel reads each head's K and V once per query row, so the text
// prefill's 492 rows re-read 492 x 128 x 2 x 2 bytes 492 times: 4 GB per layer,
// and the measurement sits at ~0.8 TB/s of L2 traffic. Here every block covers
// `ROWS` rows, and each K/V element is loaded once and used for all of them,
// so the traffic falls by `ROWS`.
//
// The arithmetic order is unchanged — the dot still accumulates in `d` order,
// the softmax reduction still walks the same tree, and each row's PV sum still
// accumulates over keys in order — so the output is bit-identical to the
// one-row kernel. That is what the test asserts, which makes this a safe
// replacement rather than a numerical fork.
template <int ROWS>
__global__ void attention_tiled_kernel(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                                       float* lse, int q_tokens, int q_heads, int kv_heads,
                                       int head_dim, int kv_tokens, int64_t kv_batch_stride,
                                       int64_t kv_token_stride, int64_t q_token_stride,
                                       float scale, int query_start,
                                       const unsigned char* is_image, int q_row0,
                                       const unsigned char* valid_key, int past_only) {
  extern __shared__ float smem[];
  float* q_s = smem;                          // ROWS x head_dim
  float* acc = q_s + ROWS * head_dim;         // ROWS x head_dim
  float* p_s = acc + ROWS * head_dim;         // ROWS x blockDim.x
  float* red = p_s + ROWS * blockDim.x;       // blockDim.x

  const int tile = blockDim.x;
  const int tid = threadIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int row0 = blockIdx.x * ROWS;
  const int rows = min(ROWS, q_tokens - row0);
  const int64_t kv_base = static_cast<int64_t>(b) * kv_batch_stride +
                          static_cast<int64_t>(h / (q_heads / kv_heads)) * head_dim;

  // Per-row bounds. A row that does not exist sees nothing. Every row keeps
  // its real causal bound: an image row's mask is `causal || image-key`, not
  // "unbounded", so the bound is still what decides the text keys.
  int causal_bound[ROWS];
  bool image_row[ROWS];
  int sweep = 0;
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int row = row0 + r;
    causal_bound[r] = (r >= rows)
                          ? 0
                          : (query_start < 0 ? kv_tokens
                                             : min(kv_tokens, query_start + row + 1));
    image_row[r] = (r < rows) && is_image != nullptr && is_image[q_row0 + row] != 0;
    // An image row also sees image keys past its causal bound, so it has to
    // sweep the whole key axis; every row in the tile sweeps the widest.
    const int row_sweep = image_row[r] ? kv_tokens : causal_bound[r];
    sweep = max(sweep, row_sweep);
  }

  for (int r = 0; r < ROWS; ++r) {
    const int row = row0 + r;
    for (int d = tid; d < head_dim; d += tile) {
      const int64_t q_row = static_cast<int64_t>(b) * q_tokens * q_token_stride +
                            static_cast<int64_t>(row) * q_token_stride +
                            static_cast<int64_t>(h) * head_dim;
      q_s[r * head_dim + d] = (r < rows) ? bf16_to_f32(q[q_row + d]) : 0.0f;
      acc[r * head_dim + d] = 0.0f;
    }
  }
  __syncthreads();

  float running_max[ROWS];
  float running_sum[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    running_max[r] = -INFINITY;
    running_sum[r] = 0.0f;
  }

  for (int t0 = 0; t0 < sweep; t0 += tile) {
    const int j = t0 + tid;
    // One pass over `d` produces every row's score for this thread's key: the
    // K element is loaded once and reused, which is the traffic saving.
    float score[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) score[r] = -INFINITY;
    if (j < sweep) {
      float dot[ROWS];
#pragma unroll
      for (int r = 0; r < ROWS; ++r) dot[r] = 0.0f;
      const bf16* key = k + kv_base + j * kv_token_stride;
      for (int d = 0; d < head_dim; ++d) {
        const float kv = bf16_to_f32(key[d]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) dot[r] += q_s[r * head_dim + d] * kv;
      }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const bool allowed =
            past_only
                ? (image_row[r] && j >= causal_bound[r] && is_image[j] != 0)
                : ((j < causal_bound[r]) || (image_row[r] && is_image[j] != 0));
        const bool key_valid =
            valid_key == nullptr || valid_key[(int64_t)b * kv_tokens + j] != 0;
        score[r] = (allowed && key_valid) ? dot[r] * scale : -INFINITY;
      }
    }

    // Per row: a max then a sum over the tile, both block-wide.
    float tile_max[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      red[tid] = score[r];
      __syncthreads();
      for (int stride = tile / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] = fmaxf(red[tid], red[tid + stride]);
        __syncthreads();
      }
      tile_max[r] = fmaxf(running_max[r], red[0]);
      __syncthreads();
    }
    bool any = false;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) any = any || (tile_max[r] != -INFINITY);
    if (!any) continue;

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const float p = (j < sweep && score[r] > -INFINITY) ? expf(score[r] - tile_max[r]) : 0.0f;
      p_s[r * tile + tid] = p;
      red[tid] = p;
      __syncthreads();
      for (int stride = tile / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        __syncthreads();
      }
      // A row whose tile_max is -inf (text row in a mixed past-only block)
      // must not compute exp(-inf - -inf) = NaN: its weight contribution
      // is zero either way, so correction is 1 and nothing accumulates.
      const float correction =
          (tile_max[r] == -INFINITY) ? 1.0f : expf(running_max[r] - tile_max[r]);
      running_sum[r] = running_sum[r] * correction + red[0];
      __syncthreads();
      for (int d = tid; d < head_dim; d += tile) {
        acc[r * head_dim + d] *= correction;
      }
    }

    const int in_tile = min(tile, sweep - t0);
    for (int d = tid; d < head_dim; d += tile) {
      // V is loaded once per (key, dim) and applied to every row.
      float a[ROWS];
#pragma unroll
      for (int r = 0; r < ROWS; ++r) a[r] = acc[r * head_dim + d];
      for (int t = 0; t < in_tile; ++t) {
        const float vv = bf16_to_f32(v[kv_base + (t0 + t) * kv_token_stride + d]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) a[r] += p_s[r * tile + t] * vv;
      }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) acc[r * head_dim + d] = a[r];
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) running_max[r] = tile_max[r];
    __syncthreads();
  }

  for (int r = 0; r < ROWS; ++r) {
    if (r >= rows) continue;
    const int row = row0 + r;
    // Keyless rows write zeros (a merge multiplies them by weight 0, and
    // 0 * 0 is 0 rather than 0 * NaN) and report -inf.
    const float inverse_sum = (running_sum[r] > 0.0f) ? 1.0f / running_sum[r] : 0.0f;
    const int64_t out_base =
        ((static_cast<int64_t>(b) * q_tokens + row) * q_heads + h) * head_dim;
    for (int d = tid; d < head_dim; d += tile) {
      out[out_base + d] = f32_to_bf16(acc[r * head_dim + d] * inverse_sum);
    }
    if (tid == 0 && lse != nullptr) {
      lse[(static_cast<int64_t>(b) * q_heads + h) * q_tokens + row] =
          (running_sum[r] > 0.0f) ? (running_max[r] + logf(running_sum[r])) : -INFINITY;
    }
  }
}

// `attention_tiled_kernel` with a fixed tile height, chosen so the block fits
// the wave and the shared-memory budget: 8 rows x 256 threads keeps the
// K/V saving at 8x while the LDS set stays near 25 KB.
constexpr int kAttentionRows = 8;
constexpr int kAttentionTiledBlock = 128;


extern "C" int apxinf_hip_native_attention_masked_tiled_lse(
    const void* q, const void* k, const void* v, void* out, void* lse, const void* is_image,
    int q_tokens, int q_heads, int kv_heads, int head_dim, int kv_tokens,
    int64_t kv_batch_stride, int64_t kv_token_stride, int64_t q_token_stride, float scale,
    int query_start, int past_only, void* stream) {
  if (q_tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 ||
      head_dim <= 0 || kv_tokens <= 0 || query_start < -1 || is_image == nullptr) {
    return kInvalidArgument;
  }
  const int tile = kAttentionTiledBlock;
  const size_t shared = (2 * static_cast<size_t>(kAttentionRows) * head_dim +
                         2 * static_cast<size_t>(kAttentionRows) * tile +
                         2 * static_cast<size_t>(tile)) *
                        sizeof(float);
  if (shared > 64 * 1024) return kInvalidArgument;
  const int row_tiles = (q_tokens + kAttentionRows - 1) / kAttentionRows;
  attention_tiled_kernel<kAttentionRows>
      <<<dim3(row_tiles, q_heads, 1), tile, shared, as_stream(stream)>>>(
          static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<const bf16*>(v),
          static_cast<bf16*>(out), static_cast<float*>(lse), q_tokens, q_heads, kv_heads,
          head_dim, kv_tokens, kv_batch_stride, kv_token_stride, q_token_stride, scale,
          query_start, static_cast<const unsigned char*>(is_image), 0, nullptr, past_only);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_attention_masked_tiled(
    const void* q, const void* k, const void* v, void* out, const void* is_image,
    const void* valid_key, int batch, int q_tokens, int q_heads, int kv_heads, int head_dim,
    int kv_tokens, int64_t kv_batch_stride, int64_t kv_token_stride, int64_t q_token_stride,
    float scale, int query_start, int past_only, void* stream) {
  if (batch <= 0 || q_tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 ||
      head_dim <= 0 || kv_tokens <= 0 || kv_token_stride < static_cast<int64_t>(kv_heads) * head_dim ||
      q_token_stride < static_cast<int64_t>(q_heads) * head_dim ||
      batch > 65535 || q_heads > 65535 || query_start < -1 ||
      (is_image == nullptr && valid_key == nullptr)) {
    return kInvalidArgument;
  }
  const int tile = kAttentionTiledBlock;
  const size_t shared = (2 * static_cast<size_t>(kAttentionRows) * head_dim +
                         2 * static_cast<size_t>(kAttentionRows) * tile +
                         2 * static_cast<size_t>(tile)) *
                        sizeof(float);
  if (shared > 64 * 1024) return kInvalidArgument;
  const int row_tiles = (q_tokens + kAttentionRows - 1) / kAttentionRows;
  attention_tiled_kernel<kAttentionRows>
      <<<dim3(row_tiles, q_heads, batch), tile, shared, as_stream(stream)>>>(
          static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<const bf16*>(v),
          static_cast<bf16*>(out), nullptr, q_tokens, q_heads, kv_heads, head_dim, kv_tokens,
          kv_batch_stride, kv_token_stride, q_token_stride, scale, query_start,
          static_cast<const unsigned char*>(is_image), 0,
          static_cast<const unsigned char*>(valid_key), past_only);
  return last_launch_status();
}


// Merge two attention results over disjoint key sets into one:
//   out = (s1 * o1 + s2 * o2) / (s1 + s2)
// where s_i is exp(l_i - m) and m = max(m1, m2) — the online-softmax merge of
// a causal pass (keys [0, q], via CK) and an image-bidirectional pass (keys
// in the image spans, also via CK). This is what lets MolmoAct2's
// "causal OR image-to-image" mask run entirely on CK: the two calls' key sets
// are disjoint, so the merge is exact, and the second call is only the image
// spans (~396 keys against the causal's 492), so the pair costs about a third
// of the fused masked kernel.
// Merge N partial attention results over disjoint key sets:
//   out = Σ w_i o_i / Σ w_i,   w_i = exp(lse_i - max_j lse_j)
// `lse_i` is the per-row log-sum-exp of part i's scores (max + log(sum));
// -inf marks "this row has no keys in this part", whose weight is zero.
// `n` is the number of parts; the o/lse arrays are [rows, heads, ...] each.
__global__ void merge_attention_kernel(const bf16* o0, const float* l0, const bf16* o1,
                                       const float* l1, const bf16* o2, const float* l2,
                                       int n, bf16* out, int64_t rows, int heads,
                                       int head_dim) {
  const bf16* outs[3] = {o0, o1, o2};
  const float* lses[3] = {l0, l1, l2};
  const int64_t count = rows * heads * head_dim;
  for (int64_t i = global_index(); i < count; i += grid_stride()) {
    const int64_t row = i / (heads * head_dim);
    const int64_t head = (i / head_dim) % heads;
    // `lse` is head-major: [heads, rows], as both the causal-lse and the
    // masked-lse kernels write it.
    const int64_t li = head * rows + row;
    float m = -INFINITY;
    for (int p = 0; p < n; ++p) m = fmaxf(m, lses[p][li]);
    float wsum = 0.0f, acc = 0.0f;
    for (int p = 0; p < n; ++p) {
      const float w = (lses[p][li] > -INFINITY) ? expf(lses[p][li] - m) : 0.0f;
      wsum += w;
      acc += w * bf16_to_f32(outs[p][i]);
    }
    out[i] = f32_to_bf16(acc / wsum);
  }
}

// The causal log-sum-exp only, for merging a CK causal call (which does not
// export its statistics) with a second part: `lse[row] = m + log(Σ exp(s - m))`
// over the causal keys `[0, query_start + row]`. Reads q and k only -- no V,
// no attention output -- so it costs about half the traffic of the attention
// it accompanies, and only the rows that actually merge (MolmoAct2's image
// rows) need to run it.
__global__ void causal_lse_kernel(const bf16* q, const bf16* k, float* lse,
                                  int q_tokens, int q_heads, int kv_heads, int head_dim,
                                  int kv_tokens, int64_t kv_batch_stride, int64_t kv_token_stride,
                                  int64_t q_token_stride, float scale, int query_start,
                                  const unsigned char* is_image, int q_row0) {
  __shared__ float red[kAttentionBlock];
  const int i = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int tile = blockDim.x;
  const int64_t kv_base = static_cast<int64_t>(b) * kv_batch_stride +
                          static_cast<int64_t>(h / (q_heads / kv_heads)) * head_dim;
  const int64_t q_row = static_cast<int64_t>(b) * q_tokens * q_token_stride +
                        static_cast<int64_t>(i) * q_token_stride +
                        static_cast<int64_t>(h) * head_dim;
  const int limit = query_start < 0 ? kv_tokens : min(kv_tokens, query_start + i + 1);
  float running_max = -INFINITY;
  float running_sum = 0.0f;
  for (int t0 = 0; t0 < limit; t0 += tile) {
    const int j = t0 + tid;
    float score = -INFINITY;
    if (j < limit) {
      const bf16* key = k + kv_base + j * kv_token_stride;
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) dot += bf16_to_f32(q[q_row + d]) * bf16_to_f32(key[d]);
      score = dot * scale;
    }
    red[tid] = score;
    __syncthreads();
    for (int stride = tile / 2; stride > 0; stride >>= 1) {
      if (tid < stride) red[tid] = fmaxf(red[tid], red[tid + stride]);
      __syncthreads();
    }
    const float tile_max = fmaxf(running_max, red[0]);
    __syncthreads();
    if (tile_max == -INFINITY) continue;
    const float p = (j < limit) ? expf(score - tile_max) : 0.0f;
    red[tid] = p;
    __syncthreads();
    for (int stride = tile / 2; stride > 0; stride >>= 1) {
      if (tid < stride) red[tid] += red[tid + stride];
      __syncthreads();
    }
    const float correction = expf(running_max - tile_max);
    running_sum = running_sum * correction + red[0];
    running_max = tile_max;
    __syncthreads();
  }
  if (tid == 0) {
    lse[(static_cast<int64_t>(b) * q_heads + h) * q_tokens + i] =
        (running_sum > 0.0f) ? (running_max + logf(running_sum)) : -INFINITY;
  }
}


typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8  __attribute__((ext_vector_type(8)));


// WMMA flash attention for MolmoAct2's text-prefill mask
// (k <= q) OR (image_q AND image_k). v3 (GEAK 2026-11-25, verified 3.54x):
// S^T-fragment retile — QK operands swapped (D' = K x Q^T = S^T) so every
// softmax row is LANE-LOCAL (one query row per lane, hi-duplicated): the
// 4-deep ds_bpermute butterfly trees and the ldsS LDS transpose are gone;
// P is built in registers via 4 packed 32-bit pair-lane exchanges; PV
// computes O^T = V^T x P^T so the flash rescale is a scalar. Q B-fragments
// stage through LDS (replacing the 64-VGPR qf array: scratch 432 -> 68
// B/thread). Template <QT,QH,KVH>: the (492,32,8) production shape is a
// compile-time constant (token/head strides, group count, GQA ratio
// constant-folded; full/tail group split with guards only on the one
// partial group); any other shape takes the generic instantiation.
// Epilogue is branch-free: `val & (-(int)cond)` data mask + one v_rcp_f32
// for all 64 accumulator multiplies. The K t=0 chain-head tile is
// prefetched one group ahead into a double-buffered ldsKt. Numerics:
// cos 0.999998 / rel-l2 0.001845 vs the v1 kernel's own oracle (same
// rounding contract: P rounds to BF16 before row-sum and PV alike; the
// epilogue reciprocal rounds at 22 bits under the bf16 final rounding).
//
// Geometry: head_dim 128 (8 WMMA k-steps), GQA any ratio, batch 1,
// kv_tokens == q_tokens (the prefill reads its own rows). The mask applies
// between QK and softmax: a disallowed (row, key) scores -inf, so the
// online softmax never counts it.
//
// `q_row_stride`/`k_row_stride`/`v_row_stride` are element distances between
// consecutive q/k/v token rows of the *inputs*: `q_heads*head_dim` /
// `kv_heads*head_dim` for dense tensors, the packed row width for column
// sections of a fused qkv projection output. They are separate because the
// MolmoAct2 text path hands the kernel a dense rotated key beside a strided
// v section. The output stays dense.

union FragW {
  uint2 q[4];
  uint4 u[2];
  uint32_t w[8];
  short16 s;
};

__device__ __forceinline__ float wma_bshuf(float v, int mask) {
  const int r = __builtin_amdgcn_ds_bpermute((__lane_id() ^ mask) << 2,
                                             __float_as_int(v));
  return __int_as_float(r);
}
__device__ __forceinline__ uint32_t wma_ishuf(uint32_t v, int mask) {
  return (uint32_t)__builtin_amdgcn_ds_bpermute((__lane_id() ^ mask) << 2,
                                                 (int)v);
}
__device__ __forceinline__ float wma_b2f(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}
// Branchless round-to-nearest-even with the same NaN encoding as the
// frozen baseline's helper.
__device__ __forceinline__ uint16_t wma_f2b(float value) {
  const uint32_t b = __float_as_uint(value);
  const uint32_t rounded = b + 0x7fffu + ((b >> 16) & 1u);
  const uint32_t nanval = (b >> 16) | 0x40u;
  const bool isbad = (b & 0x7fffffffu) > 0x7f800000u;
  return static_cast<uint16_t>((isbad ? nanval : rounded) >> 16);
}
// Fast round for values that are finite and >= 0 (exp outputs): no NaN
// path, no branch.
__device__ __forceinline__ uint16_t wma_f2b_nn(float value) {
  uint32_t b = __float_as_uint(value);
  b += 0x7fffu + ((b >> 16) & 1u);
  return static_cast<uint16_t>(b >> 16);
}

using bf16 = uint16_t;

constexpr int kWmHeadDim = 128;
constexpr int kWmKSteps = 8;             // 128 / 16
constexpr int kWmKeyTile = 16;
constexpr int kWmKPerIter = 32;          // 2 key tiles per softmax round
constexpr int kWmWarps = 8;              // 256 threads, 128 rows per block
constexpr int kWmRows = kWmWarps * 16;
constexpr int kWmVtRow = 36;             // ldsVt row stride (bf16), 32 + 4 pad

// QT/QH/KVH: frozen shape when nonzero (492/32/8), generic (runtime)
// when zero. kv_tokens == q_tokens is enforced by the launch wrapper.
template <int QT, int QH, int KVH>
__global__ void __launch_bounds__(kWmWarps * 32) wmma_masked_attention(
    const bf16* q, const bf16* k, const bf16* v, bf16* out,
    const unsigned char* is_image, int q_tokens, int q_heads, int kv_heads,
    int kv_tokens, int64_t q_row_stride, int64_t k_row_stride,
    int64_t v_row_stride, float scale) {
  const int ktok = QT ? QT : kv_tokens;
  const int heads = QH ? QH : q_heads;
  const int kvh_den = QH && KVH ? QH / KVH : q_heads / kv_heads;
  // Stride/offset arithmetic width. In the frozen instantiation the strides
  // are compile-time (the launch wrapper's dispatch guarantees dense
  // q/k/v there: qstr = QH*128, kstr = vstr = KVH*128) and every q/k/v
  // element offset stays < 2^21 (492 * 4096), so all address math can run
  // as 32-bit offsets added to the SGPR-resident tensor bases: the baseline
  // instead kept 64-bit per-thread base pointers (kh etc.) live across the
  // whole group loop, and the register allocator spilled them -- 2 of the
  // 20 in-loop scratch_load_b32 fed the K-tile address chains every group.
  // The generic instantiation keeps the runtime int64 strides.
  using str_t = std::conditional_t<(QT != 0), int, int64_t>;
  const str_t qstr = QT ? (str_t)(QH * kWmHeadDim) : (str_t)q_row_stride;
  const str_t kstr = QT ? (str_t)(KVH * kWmHeadDim) : (str_t)k_row_stride;
  // v keeps the RUNTIME stride even in the frozen instantiation: the
  // production text path hands this kernel a strided v column section of
  // the fused qkv GEMM output (v_row_stride = the packed width), so a
  // compile-time dense vstr would silently misread it.
  const str_t vstr = (str_t)v_row_stride;
  (void)heads;
  // Softmax runs in the log2 domain: log2(e) is folded into the scale so
  // every exp is a single v_exp_f32 (no per-exp multiply).
  const float lgscale = scale * 1.4426950408889634f;

  const int head = blockIdx.x % heads;
  const int split = blockIdx.x / heads;
  const int q0 = split * kWmRows;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int lrow = lane & 15;
  const int hi = lane >> 4;
  const int warp = tid >> 5;

  __shared__ __align__(16) bf16 ldsVt[2][kWmHeadDim][kWmVtRow];
  // Q B-fragments staged in LDS (row stride 132 bf16 = 264 B: 8B-aligned
  // reads, lane lrow hits banks {2*lrow} — conflict-free). Replaces the
  // 64-VGPR register-resident qf array so the kernel fits ~190 registers
  // and can run 8 waves/SIMD (the frozen-baseline 5-wave residency was
  // the dominant latency wall).
  constexpr int kWmQRow = 132;
  __shared__ __align__(16) bf16 ldsQ[kWmWarps][16][kWmQRow];
  // r3_d2 secondary probe: dedicated next-group K t=0-tile buffer (16 keys
  // x 128 dims), DOUBLE-buffered so stores slot into the existing
  // store_full position and the barrier structure is untouched (a single
  // buffer would race cross-warp readers of the current tile, and staging
  // it before the barrier would need an extra barrier). +8448 B/WG static
  // LDS (52,224 -> 60,672; still 2 WG/WGP at 121.3 KB < 128 KB WGP LDS).
  // Row stride 132 bf16: lane key rows map to distinct banks (2*key mod
  // 32), hi-lane pairs broadcast. NOTE: this is 2x the direction's 4 KB
  // suggestion — the no-extra-barrier shape forces two tiles; stated for
  // the r3_d1 geometry coordination.
  constexpr int kWmKtRow = 132;
  __shared__ __align__(16) bf16 ldsKt[2][16][kWmKtRow];

  const int kvh = head / kvh_den;
  // 32-bit per-head offsets (frozen: < 2^11); addresses form as
  // base + (str_t)offset so no 64-bit per-thread base pointer is kept
  // live across the group loop (see the stride comment above). oh stays a
  // pointer: it is used only in the epilogue, outside the loop.
  const int qh_off = head * kWmHeadDim;
  const int kh_off = kvh * kWmHeadDim;
  // Uniform per-head K/V bases: kh_off derives from blockIdx, so these stay
  // scalar (an SGPR pair each) and every K/V global access is
  // base + 32-bit offset -- no kh_off value folded into per-thread VGPR
  // offsets (the allocator spilled that one, too).
  const bf16* kb = k + (str_t)kh_off;
  const bf16* vb = v + (str_t)kh_off;

  // Each lane owns ONE query row for the whole kernel (duplicated across
  // the hi lane halves, matching the w32 fragment encoding). Loads use a
  // clamped row index (ktok-1 for out-of-range lanes) so every load is
  // unconditional: out-of-range rows are -inf-masked before softmax and
  // never stored, so the clamped (real-data) values cannot leak.
  const int row = q0 + warp * 16 + lrow;
  const bool row_valid = row < ktok;
  const int row_c = row_valid ? row : ktok - 1;
  // Integer 0/1 forms for the branchless in-loop mask.
  const int row_valid_i = row_valid ? 1 : 0;
  const int img_row_i = (is_image[row_c] != 0) ? 1 : 0;

  // Q B-fragments: lane (hi, lrow) stages row lrow's dims [hi*64, hi*64+64)
  // into ldsQ (8B granularity, unconditional via the clamped row).
  {
    const bf16* qrow = q + (str_t)(qh_off + row_c * qstr) + hi * 64;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint2 w = *(const uint2*)(qrow + j * 4);
      *(uint2*)&ldsQ[warp][lrow][hi * 64 + j * 4] = w;
    }
  }

  // V staging: 32 keys x 128 dims, one group ahead in registers.
  // kChunks == 512 == exactly 2 passes of 256 threads: no bounds guard.
  constexpr int kChunks = kWmKPerIter * 16;
  constexpr int kPasses = kChunks / (kWmWarps * 32);
  static_assert(kChunks % (kWmWarps * 32) == 0, "pass split is exact");
  uint4 prev[kPasses];

  const int full = ktok / kWmKPerIter;      // groups with all 32 keys valid
  const int tail_keys = ktok % kWmKPerIter; // keys in the partial group
  const int groups = full + (tail_keys ? 1 : 0);

  auto load_full = [&](int g) {
    const int koff = g * kWmKPerIter;
#pragma unroll
    for (int c = 0; c < kPasses; ++c) {
      const int i = tid + c * (kWmWarps * 32);
      const int key = i % kWmKPerIter, u = i / kWmKPerIter;
      prev[c] = *(const uint4*)(vb + (str_t)((koff + key) * vstr + u * 8));
    }
  };
  auto store_full = [&](int g, int buf) {
#pragma unroll
    for (int c = 0; c < kPasses; ++c) {
      const int i = tid + c * (kWmWarps * 32);
      const int key = i % kWmKPerIter, u = i / kWmKPerIter;
      const bf16* pv = (const bf16*)&prev[c];
#pragma unroll
      for (int j = 0; j < 8; ++j) ldsVt[buf][u * 8 + j][key] = pv[j];
    }
  };
  auto load_tail = [&](int g) {
    const int koff = g * kWmKPerIter;
    const int rem = ktok - koff;  // 1..31
#pragma unroll
    for (int c = 0; c < kPasses; ++c) {
      const int i = tid + c * (kWmWarps * 32);
      const int key = i % kWmKPerIter, u = i / kWmKPerIter;
      prev[c] = (key < rem)
                    ? *(const uint4*)(vb + (str_t)((koff + key) *
                                                     vstr +
                                                 u * 8))
                    : uint4{0, 0, 0, 0};
    }
  };
  auto store_tail = [&](int g, int buf) {
#pragma unroll
    for (int c = 0; c < kPasses; ++c) {
      const int i = tid + c * (kWmWarps * 32);
      const int key = i % kWmKPerIter, u = i / kWmKPerIter;
      const bf16* pv = (const bf16*)&prev[c];
#pragma unroll
      for (int j = 0; j < 8; ++j) ldsVt[buf][u * 8 + j][key] = pv[j];
    }
  };

  // Next-group K t=0-tile prefetch: 256 threads move 16 keys x 128 dims
  // (one uint4 each: key = tid & 15, dims (tid >> 4) * 8..+8). The global
  // load is issued at the TOP of the previous group's iteration so its
  // latency is covered by the whole QK+softmax+PV chain; the LDS store
  // happens where store_full goes (other buffer half than the tile the
  // current group reads), and the existing barrier publishes it. The
  // clamp mirrors group_body's (out-of-range keys read row ktok-1; the
  // -inf mask makes the value unreachable).
  uint4 kpre;
  auto load_ktile = [&](int g) {
    const int key = g * kWmKPerIter + (tid & 15);
    const int d = (tid >> 4) << 3;
    const int key_c = key < ktok ? key : ktok - 1;
    kpre = *(const uint4*)(kb + (str_t)(key_c * kstr + d));
  };
  auto store_ktile = [&](int g) {
    // Row stride is 264 B (8 mod 16): store as two 8 B halves — a uint4
    // store would be misaligned on odd rows.
    const uint2* pv = (const uint2*)&kpre;
    uint2* dst = (uint2*)&ldsKt[g & 1][tid & 15][(tid >> 4) << 3];
    dst[0] = pv[0];
    dst[1] = pv[1];
  };

  float8 acc[kWmKSteps];
#pragma unroll
  for (int ns = 0; ns < kWmKSteps; ++ns) acc[ns] = float8{};
  float run_max = -INFINITY;
  float run_sum = 0.0f;

  // ---- D3 (round 3): cross-group QK(g+1)-before-softmax/PV(g) overlap ----
  // The t=1 (global-K) half of group g+1's QK is issued INSIDE group g's
  // pipe-idle middle segment (the mask/softmax VALU window between the QK
  // and PV wmma batches): its global loads hoist into the QK(t=0) LDS-wait
  // shadow, its 8 wmmas fire between the mask and the exp so the matrix
  // pipe receives issue during the window that previously carried only
  // VALU. g+1's t=1 wmmas have NO dependency on group g's ldsVt/ldsKt
  // stores or on the loop-bottom barrier (A-fragments: global K rows; B:
  // ldsQ, loop-invariant and warp-private) -- only the t=0 half must wait
  // for the barrier, and it still does. The next iteration's QK region
  // therefore shrinks to the LDS-fed t=0 half, and the 8 just-in-time
  // global-load waits that used to sit in that region are gone (the loads
  // now issue one full segment earlier).
  //
  // s1_park is the loop-carried live range: produced by the early wmma
  // chain in group g's middle segment, consumed by group g+1's mask/exp.
  // The rotation copy s[1] = s1_park at the body top lets the early chain
  // overwrite s1_park (a genuine cross-iteration live range, not a renamed
  // array) while the mask still reads the copy. VGPR cost: +8 parked
  // across the barrier +8 double-live inside the middle segment.
  float8 s1_park = float8{};
  // 2-deep early-chain fragment batch: the 4-deep form measured 256 VGPR +
  // 5 spill slots + 24 B scratch (over the wall); 2 fragments keep kfa2
  // concurrently live with the t=0 chain while staying under the cap.
  // r4_d2: the deferred wmma (the early chain's LAST, completed in the
  // loop-tail window) reuses kfa2[1] -- loaded by the same batch-3 load
  // that feeds the in-middle ks-6 wmma, so the deferral costs at most
  // 8 VGPR of live-range extension (kfa2[1] lives from its load in the
  // middle segment to the tail wmma) instead of a dedicated 16-register
  // array.
  FragW kfa2[2];

  // t=0 half of QK: A-fragments from the prefetched ldsKt[buf] tile
  // (published by the previous group's loop-bottom barrier), B from ldsQ.
  auto qk_t0 = [&](int g) -> float8 {
    const int buf = g & 1;
    float8 s0 = float8{};
    FragW kfa[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ks = h * 4 + j;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          kfa[j].q[i] = *(const uint2*)&ldsKt[buf][lrow][ks * 16 + i * 4];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ks = h * 4 + j;
        FragW qb;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          qb.q[i] = *(const uint2*)&ldsQ[warp][lrow][ks * 16 + i * 4];
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kfa[j].s, qb.s, s0);
      }
    }
    return s0;
  };

  // t=1 half of QK for group gn, split into a load part and a wmma part so
  // the global loads issue early (covered by the QK(t=0) shadow and the
  // mask VALU stream) while the wmmas fire in the middle segment. A-frag
  // rows are gn*32+16+lrow (out-of-range keys clamp to ktok-1; the -inf
  // mask makes the value unreachable -- same contract as the old in-body
  // t=1 loads). kf is the fragment batch: kfa2 for the in-middle batches,
  // kfa2d for the deferred (loop-tail) batches.
  auto t1e_load = [&](int gn, int b, FragW (&kf)[2]) {
    const int kkey = gn * kWmKPerIter + kWmKeyTile + lrow;
    const int kkey_c = kkey < ktok ? kkey : ktok - 1;
    const int krow_off = kkey_c * kstr;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int ks = b * 2 + j;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        kf[j].q[i] =
            *(const uint2*)(kb + (str_t)(krow_off + ks * 16 + i * 4));
    }
  };
  auto t1e_wmma = [&](int b, float8 s1, const FragW (&kf)[2]) -> float8 {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int ks = b * 2 + j;
      FragW qb;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        qb.q[i] = *(const uint2*)&ldsQ[warp][lrow][ks * 16 + i * 4];
      s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kf[j].s, qb.s, s1);
    }
    return s1;
  };
  // Single-wmma step of the same chain (k-step ks, fragment kf): used to
  // split a batch across the middle segment / loop-tail boundary.
  auto t1e_wmma1 = [&](int ks, float8 s1, const FragW& kf) -> float8 {
    FragW qb;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      qb.q[i] = *(const uint2*)&ldsQ[warp][lrow][ks * 16 + i * 4];
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kf.s, qb.s, s1);
  };

  if (full > 0) {
    load_full(0);
    load_ktile(0);
    t1e_load(0, 0, kfa2);  // group 0's t=1 A-fragments: issued pre-barrier so the
                           // barrier wait covers the global-load latency
    store_full(0, 0);
    store_ktile(0);
    if (full > 1) load_full(1);
    __syncthreads();
    float8 s1p = float8{};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      if (b) t1e_load(0, b, kfa2);
      s1p = t1e_wmma(b, s1p, kfa2);
    }
    s1_park = s1p;
  } else {
    load_tail(0);
    t1e_load(0, 0, kfa2);
    store_tail(0, 0);
    load_ktile(0);
    store_ktile(0);
    __syncthreads();
    float8 s1p = float8{};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      if (b) t1e_load(0, b, kfa2);
      s1p = t1e_wmma(b, s1p, kfa2);
    }
    s1_park = s1p;
  }

  // One 32-key group. kv_rem = number of valid keys in the group (32 for
  // full groups, ktok % 32 for the tail): every tail-only adjustment is
  // pure DATA (no branch inside the unrolled body — a runtime `partial`
  // bool here compiled to 16 exec-mask branch pairs per group).
  // `early` (compile-time at both call sites) gates the next group's t=1
  // early chain: true inside the loop (there is always a group g+1 there),
  // false for the tail body (no successor).
  auto group_body = [&](int g, int kv_rem, bool early) {
    const int buf = g & 1;
    const int row_local = row - g * kWmKPerIter;

    // Group key bitmap: bit l = is_image[key g*32 + l] (lane < 32 always
    // holds for full groups, where the compiler folds it away).
    const unsigned imgbm =
        __ballot((lane < kv_rem) &
                 (is_image[g * kWmKPerIter + lane] != 0));

    // QK^T with operands swapped: D' = K x Q^T = S^T.
    // s[t][i] = S[row][key g*32 + t*16 + 2i + hi].
    // The t=0 half reads the prefetched ldsKt tile (published by the
    // previous group's barrier). The t=1 half is the PARKED accumulator
    // produced by the previous group's early chain (the prologue's for
    // g==0) -- no wmmas issue here anymore.
    float8 s[2] = {float8{}, float8{}};
    s[1] = s1_park;
    s[0] = qk_t0(g);
    if (early) t1e_load(g + 1, 0, kfa2);

    // Mask: (key <= row) OR (is_image[row] AND is_image[key]), as integer
    // arithmetic so it stays VALU selects. RAW domain — lgscale is folded into
    // the exp argument below via the monotone-max identity (lgscale > 0:
    // max(s*lgs) == max(s)*lgs, rounding is monotone), which deletes the 16
    // per-slot multiplies and turns the 16 subtracts into FMA addends.
    // hi is folded OUT of the per-slot key indices: key_idx = kc + hi with
    // kc = t*16 + 2i compile-time, so (exact integer identities)
    //   imgbm >> key_idx      ==  (imgbm >> hi) >> kc
    //   key_idx <= row_local  ==  kc <= row_local - hi
    //   key_idx <  kv_rem     ==  kc <  kv_rem - hi
    // The canonical form materialized all 16 key_idx values as registers,
    // LICM-hoisted them across the group loop, and the allocator spilled
    // ~10 of them. With the fold, the shifts and compares take kc as an
    // immediate: zero per-slot key registers, zero spill slots.
    const unsigned imgbm_h = imgbm >> hi;
    const int rlh = row_local - hi;
    const int kvr_h = kv_rem - hi;
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int kc = t * kWmKeyTile + 2 * i;
        const int img_k = (int)((imgbm_h >> kc) & 1u);
        const int ok =
            row_valid_i &
            (((kc <= rlh) | (img_row_i & img_k)) &
             (kc < kvr_h));
        s[t][i] = ok ? s[t][i] : -INFINITY;
      }

    // Row max: lane-local tree over the 16 slots + one pair exchange.
    float mt[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      mt[t] = fmaxf(fmaxf(fmaxf(s[t][0], s[t][1]), fmaxf(s[t][2], s[t][3])),
                    fmaxf(fmaxf(s[t][4], s[t][5]), fmaxf(s[t][6], s[t][7])));
    }
    const float m = fmaxf(mt[0], mt[1]);
    const float tmax = fmaxf(m, wma_bshuf(m, 16));

    // nmax/run_max stay in the RAW score domain; the exp argument carries
    // lgscale (one FMA) instead of the pre-scaled values.
    const float nmax = fmaxf(run_max, tmax);
    const float nmax_lgs = nmax * lgscale;
    // Raw v_exp_f32 (TRANS pipe, 2^-23): the exp argument is always <= 0 and
    // the result rounds to BF16, so the libm exp2f denormal-fixup chain
    // (cmp + 2 cndmask + add + ldexp per call) is dead weight — arguments
    // below -134 round to bf16 0 anyway. NaN/-inf propagation matches.
    const float corr = __builtin_amdgcn_exp2f(fmaf(run_max, lgscale, -nmax_lgs));

    // Early chain, corr-PINNED to the mid segment: the wmma chain's
    // accumulator init is corr*0.0f -- numerically exactly +0.0 (corr is
    // finite and positive for every row that is ever stored: the exp2
    // argument is <= 0, so corr in [0,1]; the only NaN case is the
    // fully-masked invalid rows, whose slots the mask overwrites with
    // -inf before anything is stored). IEEE NaN/Inf semantics forbid the
    // compiler from folding the multiply to a literal zero, and because
    // corr is produced HERE -- after the row-max tree, inside the
    // pipe-idle window -- the scheduler cannot hoist the wmma issues back
    // into the QK region (the round-3 v1 attempt without this pin was
    // exactly that codegen no-op: the wmmas followed their loads to the
    // top). The A-fragment loads above stay free to hoist; their
    // registers then stay genuinely concurrently live with the t=0 chain.
    if (early) {
      const float zero_c = corr * 0.0f;
      float8 zc = float8{};
#pragma unroll
      for (int i = 0; i < 8; ++i) zc[i] = zero_c;
      s1_park = t1e_wmma(0, zc, kfa2);
      t1e_load(g + 1, 1, kfa2);
      s1_park = t1e_wmma(1, s1_park, kfa2);
      t1e_load(g + 1, 2, kfa2);
      s1_park = t1e_wmma(2, s1_park, kfa2);
      t1e_load(g + 1, 3, kfa2);  // ks 6 -> kfa2[0], ks 7 -> kfa2[1]
      s1_park = t1e_wmma1(6, s1_park, kfa2[0]);
      // The LAST wmma of the chain (kfa2[1], ks 7) defers to the loop-tail
      // window below the last PV wmmas (r4_d2, mechanism b): matrix issue
      // covering the 16-V-store cluster + barrier arrival window. Its
      // B-fragment re-reads ldsQ at the consumption point (ldsQ is
      // loop-invariant; a re-read avoids extending the top-region
      // B-fragments' liveness through the PV cluster, which would collide
      // with the ldsVt A-read registers).
    }

    // P: exp, ONE bf16 rounding (bits reused for the PV fragment, the
    // rounded value for the row sum).
    uint16_t pb[2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        pb[t][i] =
            wma_f2b_nn(__builtin_amdgcn_exp2f(fmaf(s[t][i], lgscale, -nmax_lgs)));

    // Row sum of the rounded P: lane-local tree + one pair exchange.
    float st[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      st[t] = (wma_b2f(pb[t][0]) + wma_b2f(pb[t][1])) +
              (wma_b2f(pb[t][2]) + wma_b2f(pb[t][3])) +
              (wma_b2f(pb[t][4]) + wma_b2f(pb[t][5])) +
              (wma_b2f(pb[t][6]) + wma_b2f(pb[t][7]));
    }
    const float tsum = st[0] + st[1] + wma_bshuf(st[0] + st[1], 16);
    run_sum = run_sum * corr + tsum;
    run_max = nmax;

    // Rescale the PV accumulators: the row is lane-local -> scalar corr.
#pragma unroll
    for (int ns = 0; ns < kWmKSteps; ++ns)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[ns][i] *= corr;

    // P B-fragment: lane owns row lrow's 16 keys in k-order 0..15; this
    // lane holds keys {2j + hi}, the pair lane (lane ^ 16) the others.
    FragW pf[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t mine[4];
#pragma unroll
      for (int m = 0; m < 4; ++m)
        mine[m] =
            (uint32_t)pb[t][2 * m] | ((uint32_t)pb[t][2 * m + 1] << 16);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint32_t recv = wma_ishuf(mine[m], 16);
        const uint32_t a = hi ? recv : mine[m];
        const uint32_t b = hi ? mine[m] : recv;
        pf[t].w[2 * m] = (a & 0xffffu) | (b << 16);
        pf[t].w[2 * m + 1] = (a >> 16) | ((b >> 16) << 16);
      }
    }

    // PV: O^T = V^T x P^T. A = dim-row of V^T (the ldsVt read), B = the
    // P fragment. acc[ns][i] = O^T[dim ns*16 + 2i + hi][row lrow]. The
    // reused vfa[2] pair bounds V-fragment liveness at 2 fragments (the
    // scheduler otherwise hoists all 16 reads above the softmax, which
    // overflows VGPRs and spills the accumulators).
    FragW vfa[2];
#pragma unroll
    for (int ns = 0; ns < kWmKSteps; ++ns) {
#pragma unroll
      for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
          vfa[t].q[i] = *(const uint2*)&ldsVt[buf][ns * 16 + lrow]
                                         [t * kWmKeyTile + i * 4];
        acc[ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vfa[t].s,
                                                              pf[t].s,
                                                              acc[ns]);
      }
    }

    // Loop-tail cover (r4_d2, mechanism b): the early chain's LAST wmma
    // (kfa2[1], ks 7) completes HERE, below the last PV wmmas, inside the
    // 16-V-store + K-store + barrier-arrival window. The MMA-class
    // sched_barrier is the position pin: without it the scheduler hoists
    // the wmma back toward its fragment loads (codegen no-op -- the
    // round-3 unpinned attempt measured exactly that); with mask 0x8 only
    // matrix-pipe instructions cannot cross the fence, so the PV wmmas
    // stay above it, the deferred wmma stays below it, and the global/LDS
    // loads keep their freedom to hoist (the r3_d0 win mechanism). The
    // accumulator is the chain's RAW continuation of the corr-pinned
    // b0/b1/b2 result; the wmma result's latency is covered by the
    // barrier wait itself (s1_park is consumed only by the NEXT group's
    // mask, after the barrier), and the park is COMPLETE pre-barrier so
    // the next mask's critical path is unchanged. In the emitted SASS the
    // scheduler additionally sinks the chain's tail wmma into the
    // post-barrier backedge block (matrix issue spanning the barrier) --
    // both sides of the barrier now receive matrix issue.
    if (early) {
      __builtin_amdgcn_sched_barrier(8);
      s1_park = t1e_wmma1(7, s1_park, kfa2[1]);
    }
  };

  // Frozen shape: the loop's g+1 always exists (full=15, groups=16), so the
  // early-chain guard folds to a constant; generic shapes keep the runtime
  // check.
  const bool always_next = (QT != 0);

  for (int g = 0; g < full; ++g) {
    if (g + 1 < groups) load_ktile(g + 1);
    if (g + 1 < full) load_full(g + 1);
    else if (tail_keys) load_tail(g + 1);
    group_body(g, kWmKPerIter, always_next || (g + 1 < groups));
    // One branchless staging path: when g+1 is the tail group, load_tail has
    // already zero-filled the out-of-range key slots (a separate store_tail
    // arm here spilled kpre and put a scratch reload + two extra vmcnt waits
    // on the barrier's critical path). The -inf mask makes the zeroed slots
    // unreachable, so store_full is valid for the tail as well.
    if (g + 1 < groups) {
      store_full(g + 1, (g + 1) & 1);
      store_ktile(g + 1);
    }
    __syncthreads();
  }

  // Tail group: its ldsVt/ldsKt stores were already published by the last
  // full-group barrier (load_tail/store_tail ran inside that iteration, the
  // load's latency covered by the full group body), and the epilogue that
  // follows reads no LDS — so the two former tail __syncthreads are both
  // dead: the pre-body one is subsumed by the loop's barrier, the post-body
  // one has no readers to publish to. This also removes the tail's exposed
  // global-load wait (the old code loaded the tail V right after a barrier
  // and consumed it immediately). The tail's t=1 scores are the s1_park
  // produced by the LAST loop iteration's early chain (its A-fragments
  // clamped/masked exactly as before); no early chain fires here (no
  // successor group).
  if (tail_keys) {
    group_body(full, tail_keys, false);
  }

  // Epilogue: lane owns O[row][dim ns*16 + 2i + hi]. row_valid is uniform
  // across all 64 stores of a thread, so ONE exec guard covers the whole
  // epilogue, and ONE reciprocal (a single div sequence) serves every
  // accumulator — the per-element f32 divide lowered to a v_div_scale +
  // v_rcp + v_fma chain + v_div_fmas + v_div_fixup sequence 64 times over
  // in the round-2 SASS. rcp-then-multiply rounds differently than divide;
  // the harness judge gates that. run_sum <= 0 / NaN rows still write 0
  // (value-level select), out-of-range rows still never store (the guard).
  // (r4_d2: oh is computed HERE, inside the epilogue guard, so the output
  // pointer's 2 registers do not stay live across the group loop -- at the
  // 256-VGPR cap the allocator was otherwise forced to spill exactly that
  // pointer once per block; recomputing it from `head` after the loop is 2
  // VALU ops on a path that runs once per block.)
  if (row_valid) {
    bf16* oh = out + (int64_t)head * kWmHeadDim;
    // v_rcp_f32 (raw, 22-bit): the outputs are rounded to bf16 (8-bit
    // mantissa), so a 2^-22-accurate reciprocal is invisible next to the
    // final rounding step — and it keeps all 64 multiplies off the
    // ~10-instruction IEEE div refinement chain.
    const float rsum = __builtin_amdgcn_rcpf(run_sum);
    // (run_sum > 0) folded into a DATA mask (0xffff/0x0000), not a select:
    // the ternary form let the compiler re-branch the unrolled stores
    // (64 exec save/branch/restore trios hanging off a late-arriving
    // vcc). ANDing the mask keeps the write-0 semantics bit-exactly
    // (masking the FLOAT scale instead would hit inf * 0 = NaN).
    const uint16_t nz =
        (uint16_t)(-(int)(run_sum > 0.0f));  // 0xffff if run_sum > 0 else 0
#pragma unroll
    for (int ns = 0; ns < kWmKSteps; ++ns) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int64_t off =
            (int64_t)row * heads * kWmHeadDim + ns * 16 + 2 * i + hi;
        oh[off] = (uint16_t)(wma_f2b(acc[ns][i] * rsum) & nz);
      }
    }
  }
}


extern "C" int apxinf_hip_native_wmma_masked(
    const void* q, const void* k, const void* v, void* out,
    const void* is_image, int q_tokens, int q_heads, int kv_heads,
    int head_dim, int kv_tokens, long long q_row_stride, long long k_row_stride,
    long long v_row_stride, void* stream) {
  if (head_dim != kWmHeadDim || q_heads % kv_heads != 0 || q_tokens <= 0 ||
      kv_tokens != q_tokens || is_image == nullptr ||
      q_row_stride < static_cast<long long>(q_heads) * head_dim ||
      k_row_stride < static_cast<long long>(kv_heads) * head_dim ||
      v_row_stride < static_cast<long long>(kv_heads) * head_dim) {
    return kInvalidArgument;
  }
  const int splits = (q_tokens + kWmRows - 1) / kWmRows;
  const float scale = 1.0f / sqrtf((float)kWmHeadDim);
  const dim3 grid(splits * q_heads);
  const dim3 block(kWmWarps * 32);
  hipStream_t s = as_stream(stream);
  if (q_tokens == 492 && q_heads == 32 && kv_heads == 8 &&
      // The frozen instantiation folds DENSE q/k strides into compile-time
      // 32-bit offsets (the addressing diet), so it only serves calls that
      // actually pass the dense widths; anything else takes the generic
      // form. v's stride is always honored at runtime (strided column
      // sections are the production path).
      q_row_stride == static_cast<long long>(q_heads) * kWmHeadDim &&
      k_row_stride == static_cast<long long>(kv_heads) * kWmHeadDim) {
    // Frozen MolmoAct2 text-prefill shape (GEAK-verified specialization).
    wmma_masked_attention<492, 32, 8><<<grid, block, 0, s>>>(
        static_cast<const bf16*>(q), static_cast<const bf16*>(k),
        static_cast<const bf16*>(v), static_cast<bf16*>(out),
        static_cast<const unsigned char*>(is_image), q_tokens, q_heads,
        kv_heads, kv_tokens, q_row_stride, k_row_stride, v_row_stride, scale);
  } else {
    wmma_masked_attention<0, 0, 0><<<grid, block, 0, s>>>(
        static_cast<const bf16*>(q), static_cast<const bf16*>(k),
        static_cast<const bf16*>(v), static_cast<bf16*>(out),
        static_cast<const unsigned char*>(is_image), q_tokens, q_heads,
        kv_heads, kv_tokens, q_row_stride, k_row_stride, v_row_stride, scale);
  }
  return last_launch_status();
}

extern "C" int apxinf_hip_native_causal_lse(const void* q, const void* k, void* lse,
                                            int q_tokens, int q_heads, int kv_heads,
                                            int head_dim, int kv_tokens,
                                            int64_t kv_batch_stride, int64_t kv_token_stride,
                                            int64_t q_token_stride, float scale, int query_start,
                                            const void* is_image, int q_row0, void* stream) {
  if (q_tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 ||
      q_heads % kv_heads != 0 || query_start < -1) {
    return kInvalidArgument;
  }
  causal_lse_kernel<<<dim3(q_tokens, q_heads, 1), kAttentionBlock, 0, as_stream(stream)>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<float*>(lse),
      q_tokens, q_heads, kv_heads, head_dim, kv_tokens, kv_batch_stride, kv_token_stride,
      q_token_stride, scale, query_start,
      static_cast<const unsigned char*>(is_image), q_row0);
  return last_launch_status();
}

// The part pointers arrive as kernel arguments (a host-side array of device
// pointers cannot be dereferenced by the kernel), padded to three slots.
extern "C" int apxinf_hip_native_merge_attention(const void* o0, const void* l0, const void* o1,
                                                 const void* l1, const void* o2, const void* l2,
                                                 int n, void* out, int64_t rows, int heads,
                                                 int head_dim, void* stream) {
  if (rows <= 0 || heads <= 0 || head_dim <= 0 || n <= 0 || n > 3) return kInvalidArgument;
  const int64_t count = rows * heads * head_dim;
  merge_attention_kernel<<<(unsigned)((count + 255) / 256), 256, 0, as_stream(stream)>>>(
      static_cast<const bf16*>(o0), static_cast<const float*>(l0),
      static_cast<const bf16*>(o1), static_cast<const float*>(l1),
      static_cast<const bf16*>(o2), static_cast<const float*>(l2),
      n, static_cast<bf16*>(out), rows, heads, head_dim);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_attention_masked_lse_past(
    const void* q, const void* k, const void* v, void* out, void* lse, const void* is_image,
    int q_tokens, int q_heads, int kv_heads, int head_dim, int kv_tokens,
    int64_t kv_batch_stride, int64_t kv_token_stride, int64_t q_token_stride, float scale,
    int query_start, int past_only, void* stream) {
  if (q_tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 ||
      q_heads % kv_heads != 0 || is_image == nullptr || query_start < -1) {
    return kInvalidArgument;
  }
  const size_t shared =
      (2 * static_cast<size_t>(head_dim) + 2 * static_cast<size_t>(kAttentionBlock)) * sizeof(float);
  attention_kernel<<<dim3(q_tokens, q_heads, 1), kAttentionBlock, shared, as_stream(stream)>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<const bf16*>(v),
      static_cast<bf16*>(out), static_cast<float*>(lse), q_tokens, q_heads, kv_heads, head_dim,
      kv_tokens, kv_batch_stride, kv_token_stride, q_token_stride, scale, query_start,
      static_cast<const unsigned char*>(is_image), 0, nullptr, past_only);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_attention_masked_lse(
    const void* q, const void* k, const void* v, void* out, void* lse, const void* is_image,
    const void* valid_key, int batch, int q_tokens, int q_heads, int kv_heads, int head_dim,
    int kv_tokens, int64_t kv_batch_stride, int64_t kv_token_stride, int64_t q_token_stride,
    float scale, int query_start, void* stream) {
  if (batch <= 0 || q_tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 ||
      head_dim <= 0 || kv_tokens <= 0 || query_start < -1 ||
      (is_image == nullptr && valid_key == nullptr)) {
    return kInvalidArgument;
  }
  const size_t shared =
      (2 * static_cast<size_t>(head_dim) + 2 * static_cast<size_t>(kAttentionBlock)) * sizeof(float);
  attention_kernel<<<dim3(q_tokens, q_heads, batch), kAttentionBlock, shared, as_stream(stream)>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<const bf16*>(v),
      static_cast<bf16*>(out), static_cast<float*>(lse), q_tokens, q_heads, kv_heads, head_dim,
      kv_tokens, kv_batch_stride, kv_token_stride, q_token_stride, scale, query_start,
      static_cast<const unsigned char*>(is_image), 0,
      static_cast<const unsigned char*>(valid_key), 0);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_attention_masked(
    const void* q, const void* k, const void* v, void* out, const void* is_image,
    const void* valid_key, int batch, int q_tokens, int q_heads, int kv_heads, int head_dim,
    int kv_tokens, int64_t kv_batch_stride, int64_t kv_token_stride, int64_t q_token_stride,
    float scale, int query_start, void* stream) {
  if (batch <= 0 || q_tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 ||
      head_dim <= 0 || kv_tokens <= 0 || kv_token_stride < static_cast<int64_t>(kv_heads) * head_dim ||
      q_token_stride < static_cast<int64_t>(q_heads) * head_dim ||
      batch > 65535 || q_heads > 65535 || query_start < -1 ||
      (is_image == nullptr && valid_key == nullptr)) {
    return kInvalidArgument;
  }
  const size_t shared =
      (2 * static_cast<size_t>(head_dim) + 2 * static_cast<size_t>(kAttentionBlock)) * sizeof(float);
  attention_kernel<<<dim3(q_tokens, q_heads, batch), kAttentionBlock, shared, as_stream(stream)>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<const bf16*>(v),
      static_cast<bf16*>(out), nullptr, q_tokens, q_heads, kv_heads, head_dim, kv_tokens,
      kv_batch_stride, kv_token_stride, q_token_stride, scale, query_start,
      static_cast<const unsigned char*>(is_image), 0,
      static_cast<const unsigned char*>(valid_key), 0);
  return last_launch_status();
}

// ── Small self-attention (action expert chunk) ──────────────────────
// The action expert's self-attention is 10 rows by 10 keys, 8 heads of 96,
// unmasked (the chunk is one bidirectional query set). The whole problem
// per head is ~40 K FLOP and 5.8 KB of operands -- nanoseconds of work --
// yet CK's 64-row pipeline charges its full fill cost: 7.8 us per call,
// 2.8 ms per forward, 26x the roofline (2026-11-25 profile). One block per
// head holds Q, K, V and the whole 10x10 score matrix in LDS, so the
// kernel is launch overhead plus ~1 us of scalar work: no tiling, no
// online softmax, no merge, no scratch.
//
//   q, k, out    [rows, heads * dim] row-major, head-major columns,
//                `token_stride` elements per row; rows == keys (self),
//                rows <= 16, q_heads == kv_heads.
//   v            same layout but `v_token_stride` elements per row: the fused
//                qkv GEMM writes v as a strided column section of its packed
//                output (q and k arrive dense from the RoPE kernel), so the
//                v loads take the packed row width. The stride only widens
//                the addressing -- the same elements are read in the same
//                order as the dense call.
__device__ __forceinline__ float2 bf16x2_to_f32(uint p) {
  return make_float2(bf16_to_f32(static_cast<uint16_t>(p & 0xFFFFu)),
                     bf16_to_f32(static_cast<uint16_t>(p >> 16)));
}

__global__ void act_self_attention_kernel(const bf16* q, const bf16* k, const bf16* v,
                                          bf16* out, int rows, int heads, int dim,
                                          int64_t token_stride, int64_t v_token_stride,
                                          float scale) {
  extern __shared__ unsigned char smem_raw[];
  bf16* q_s = reinterpret_cast<bf16*>(smem_raw);         // [rows, dim]
  bf16* k_s = q_s + rows * dim;                          // [rows, dim]
  bf16* v_s = k_s + rows * dim;                          // [rows, dim]
  float* s_s = reinterpret_cast<float*>(v_s + rows * dim); // [rows, rows]
  float* l_s = s_s + rows * rows;                        // [rows]
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t hoff = static_cast<int64_t>(h) * dim;

  // dim is even by contract, so every access below is a uint (two bf16).
#pragma unroll 4
  for (int i = tid; i < rows * dim / 2; i += blockDim.x) {
    const int r = i / (dim / 2), d2 = i % (dim / 2);
    const int64_t src = static_cast<int64_t>(r) * token_stride + hoff + 2 * d2;
    *reinterpret_cast<uint*>(q_s + r * dim + 2 * d2) =
        *reinterpret_cast<const uint*>(q + src);
    *reinterpret_cast<uint*>(k_s + r * dim + 2 * d2) =
        *reinterpret_cast<const uint*>(k + src);
    const int64_t vsrc = static_cast<int64_t>(r) * v_token_stride + hoff + 2 * d2;
    *reinterpret_cast<uint*>(v_s + r * dim + 2 * d2) =
        *reinterpret_cast<const uint*>(v + vsrc);
  }
  __syncthreads();

  // Scores: one thread per (row, key) pair; the dot stays F32 with four
  // accumulators so the FMA chain and the pair loads pipeline.
  for (int pair = tid; pair < rows * rows; pair += blockDim.x) {
    const int r = pair / rows, j = pair % rows;
    const uint* q2 = reinterpret_cast<const uint*>(q_s + r * dim);
    const uint* k2 = reinterpret_cast<const uint*>(k_s + j * dim);
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 8
    for (int d2 = 0; d2 < dim / 2; ++d2) {
      const float2 qf = bf16x2_to_f32(q2[d2]);
      const float2 kf = bf16x2_to_f32(k2[d2]);
      a0 += qf.x * kf.x;
      a1 += qf.y * kf.y;
    }
    s_s[pair] = (a0 + a1) * scale;
  }
  __syncthreads();

  // Softmax per row: thread r owns row r (rows <= 16 <= blockDim). P
  // overwrites S in place.
  if (tid < rows) {
    const int r = tid;
    float m = -INFINITY;
    for (int j = 0; j < rows; ++j) m = fmaxf(m, s_s[r * rows + j]);
    float l = 0.0f;
    for (int j = 0; j < rows; ++j) {
      const float p = expf(s_s[r * rows + j] - m);
      s_s[r * rows + j] = p;
      l += p;
    }
    l_s[r] = l;
  }
  __syncthreads();

  // PV: one thread per (row, dim pair), straight to global as BF16.
  for (int pair = tid; pair < rows * dim / 2; pair += blockDim.x) {
    const int r = pair / (dim / 2), d2 = pair % (dim / 2);
    const float* pr = s_s + r * rows;
    const uint* v2 = reinterpret_cast<const uint*>(v_s + 2 * d2);
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 4
    for (int j = 0; j < rows; ++j) {
      const float2 vf = bf16x2_to_f32(v2[j * (dim / 2)]);
      a0 += pr[j] * vf.x;
      a1 += pr[j] * vf.y;
    }
    *reinterpret_cast<uint*>(out + static_cast<int64_t>(r) * token_stride + hoff + 2 * d2) =
        (static_cast<uint>(f32_to_bf16(a0 / l_s[r])) |
         (static_cast<uint>(f32_to_bf16(a1 / l_s[r])) << 16));
  }
}

// ── Block flash-decoding for the action expert's cross attention ────
// rows x keys x dim with rows <= 16, unmasked, e.g. 10 x 492 x 96 x 8 heads
// (360 calls per forward). Five hand-written versions measured 30.2-322 us
// against CK's 30.9 (2026-11-25): block-per-head idles at 8 CTAs
// (scalar phase-instruction bound), warp-per-row cannot hide the
// per-key shuffle/global-load chain at 80 warps, and warp-level key splits
// re-read K/V once per row -- 15.4 MB through the MALL at ~350 GB/s. The
// design that closes all three: block flash-decoding (the v6 estimate the
// campaign stopped before writing). Grid (chunks, heads): each block
// covers all rows against one key chunk with one warp per row half
// (rows*2 <= 32 lanes = one warp), lanes owning two dims of a
// multi-warp-folded row slice. K/V for the chunk is staged in LDS once,
// so its 2*chunk*dim elements are read once per block no matter how many
// rows: 8 heads x 1.5 MB of K/V per call is one pass through the MALL.
// Four warps per block x 40+ blocks = 160+ warps fill the machine (the
// occupancy v3/v4 starved on). Per key, each row's dot is a 5-step
// shuffle butterfly; the rows' chains are independent, so the issue slots
// interleave them -- the account that estimates ~20 us against the
// measured 30.9.
//
// Scratch layout (F32, 5*rows per (chunk, head) row-block):
//   [chunk][head][row][acc(2*dim), max, sum]
// The combine kernel (grid rows*heads) merges the chunks' online-softmax
// partials, so the pair is flash-decoding with the split at block
// granularity rather than CK's per-query-tile pipelines.

constexpr int kCkChunk = 32;   // keys per block: 16 blocks x 8 heads for 492
                               // keys doubles the occupancy of the 64-key
                               // chunk (128 blocks) at zero K/V cost: every
                               // (chunk, head) block stages its own slice,
                               // so total reads stay one pass.
// Scratch stats per (chunk, head, row): [acc(DIM), max, sum]. DIM is the
// template's, so the stride rides as a kernel arg; 256 covers the contract
// maximum and keeps the combine's address math simple.
constexpr int kCkStatsMax = 2 * 128 + 2;

// bf16x2 held as raw uint bits; `lowf/highf` extract the halves as F32
// without a convert (the bf16 payload IS the top 16 bits of an F32).
__device__ __forceinline__ float xlowf(uint32_t w) {
  return __uint_as_float(w << 16);
}
__device__ __forceinline__ float xhighf(uint32_t w) {
  return __uint_as_float(w & 0xffff0000u);
}

// One-instruction lane exchange (see action_attention.hip for the
// primitive's cost account; the __shfl_xor_sync wrapper is ~11 instrs).
__device__ __forceinline__ float xbshuf(float v, int mask) {
  const int r = __builtin_amdgcn_ds_bpermute((__lane_id() ^ mask) << 2,
                                             __float_as_int(v));
  return __int_as_float(r);
}

// Per (chunk, head) block: 128 threads = 4 warps, one warp per 2-3 rows
// (ROWS=10: warps 0-2 own rows 0-2? no -- see `row_of`). Lane ownership of
// the head's DIM: uints {l, 32+l, 64+l...} while the index is < DIM/2 --
// DIM=96 is 48 uints, so lanes 0-15 own 2 uints (l, 32+l... 32+l < 48
// only for l < 16) and lanes 16-31 own 1. The ragged map is a compile-time
// constant per lane, so the unrolled load/FMA arrays have fixed offsets.
// The dot needs a 5-step butterfly over the ragged partials, which is
// ownership-agnostic (the reduce sums whatever each lane holds).
template <int ROWS, int DIM>
__global__ void act_cross_partial_kernel(const bf16* q, const bf16* k, const bf16* v,
                                         float* scratch, int keys, int64_t kv_stride,
                                         int q_row_stride, int rows, float scale) {
  extern __shared__ unsigned char smem_raw[];
  bf16* k_s = reinterpret_cast<bf16*>(smem_raw);              // [chunk, DIM]
  bf16* v_s = k_s + kCkChunk * DIM;                           // [chunk, DIM]
  const int head = blockIdx.y;
  const int chunk = blockIdx.x;
  const int chunk_keys = min(kCkChunk, keys - chunk * kCkChunk);
  const int lane = threadIdx.x & 31;
  const int64_t hoff = static_cast<int64_t>(head) * DIM;

  // Stage the chunk's K and V once per block: rows*DIM elements shared by
  // every row -- the amortization the warp-level splits paid 10x for.
#pragma unroll 2
  for (int i = threadIdx.x; i < chunk_keys * DIM / 2; i += blockDim.x) {
    const int j = i / (DIM / 2), d2 = i % (DIM / 2);
    const int64_t src = static_cast<int64_t>(chunk * kCkChunk + j) * kv_stride + hoff + 2 * d2;
    *reinterpret_cast<uint*>(k_s + j * DIM + 2 * d2) =
        *reinterpret_cast<const uint*>(k + src);
    *reinterpret_cast<uint*>(v_s + j * DIM + 2 * d2) =
        *reinterpret_cast<const uint*>(v + src);
  }
  __syncthreads();

  // Row assignment: 8 lanes per row (kLanes), 4 rows per warp. The dot's
  // reduce is a 3-step butterfly over the 8-lane group (vs 5 at 32 lanes),
  // and four independent row chains per warp interleave in the issue
  // slots -- the latency hiding the one-row-per-warp form starved on.
  constexpr int kLanes = 8;
  constexpr int kUInts = DIM / 2;            // uints per row
  constexpr int kUPG = kUInts / kLanes;      // uints per (row) lane
  const int sublane = lane & (kLanes - 1);   // lane's column group
  // Warp w covers rows [w*4, w*4+4): group g = lane/8 is the row in-warp.
  const int warp = threadIdx.x >> 5;
  const int row0 = warp * 4 + (lane >> 3);
  uint qreg[kUPG];
  float acc[kUPG * 2];
  float run_max = -INFINITY;
  float run_sum = 0.0f;
  const bool row_live = row0 < rows;

  if (row_live) {
    // Lane (row0, sublane) owns uints sublane*kUPG .. +kUPG-1: a
    // contiguous block, so the warp's K/V LDS reads are conflict-free.
#pragma unroll
    for (int n = 0; n < kUPG; ++n) {
      qreg[n] = *reinterpret_cast<const uint*>(
          q + static_cast<int64_t>(row0) * q_row_stride + hoff + 2 * (sublane * kUPG + n));
    }
#pragma unroll
    for (int n = 0; n < kUPG * 2; ++n) acc[n] = 0.0f;
  }
  // Scratch: [chunk][head][row][acc(DIM), max, sum]; `rows` (not the
  // template ROWS) strides so the combine kernel's layout matches.
  float* row_scratch = scratch +
      (static_cast<int64_t>(chunk) * gridDim.y + head) * rows * kCkStatsMax;

  // All four row groups run the same key loop together (SIMD), each with
  // its own accumulators: one LDS read of K/V serves four rows.
  const int j_end = chunk_keys;
  for (int j = 0; j < j_end; ++j) {
    const uint* k2 = reinterpret_cast<const uint*>(k_s + j * DIM);
    const uint* v2 = reinterpret_cast<const uint*>(v_s + j * DIM);
    float d = 0.0f;
    if (row_live) {
#pragma unroll
      for (int n = 0; n < kUPG; ++n) {
        d += xlowf(qreg[n]) * xlowf(k2[sublane * kUPG + n]) +
             xhighf(qreg[n]) * xhighf(k2[sublane * kUPG + n]);
      }
    }
    // 3-step butterfly within the 8-lane row group. The mask stays
    // `sublane ^ k`-free: the xor pattern crosses group boundaries for
    // masks >= 8 only, which the 3 steps never touch.
    d += xbshuf(d, 4);
    d += xbshuf(d, 2);
    d += xbshuf(d, 1);
    if (row_live) {
      const float s = d * scale;
      const float m = fmaxf(run_max, s);
      const float c = __expf(run_max - m), p = __expf(s - m);
      run_sum = run_sum * c + p;
      run_max = m;
#pragma unroll
      for (int n = 0; n < kUPG; ++n) {
        acc[2 * n] = acc[2 * n] * c + p * xlowf(v2[sublane * kUPG + n]);
        acc[2 * n + 1] = acc[2 * n + 1] * c + p * xhighf(v2[sublane * kUPG + n]);
      }
    }
  }
  if (row_live) {
    float* stats = row_scratch + static_cast<int64_t>(row0) * kCkStatsMax;
#pragma unroll
    for (int n = 0; n < kUPG; ++n) {
      stats[2 * (sublane * kUPG + n)] = acc[2 * n];
      stats[2 * (sublane * kUPG + n) + 1] = acc[2 * n + 1];
    }
    if (sublane == 0) {
      stats[DIM] = run_max;
      stats[DIM + 1] = run_sum;
    }
  }
}

// Flash-decoding combine over the chunks' partials, one warp-sized block
// per (row, head) with thread u owning uint u: out = sum_chunk (acc_c *
// exp(m_c - m)) / sum_chunk (l_c * exp(m_c - m)). Online rescaling in a
// single pass over the chunks (the m-first two-pass form serialized two
// dependent load loops; this form's loads all issue before the rescale
// chain needs them). `chunks` rides as an argument (the partial kernel's
// gridDim.x), `heads` for the scratch layout's head stride.
__global__ void act_cross_combine_kernel(const float* scratch, bf16* out, int chunks,
                                         int heads, int rows, int dim,
                                         int64_t out_row_stride) {
  const int rh = blockIdx.x;  // row * heads + head
  const int row = rh / heads, head = rh % heads;
  const int u = threadIdx.x;  // uint index within the row (dim/2 threads)
  // Scratch layout matches the partial kernel: [chunk][head][row][stats].
  const float* base = scratch + static_cast<int64_t>(row) * kCkStatsMax +
      static_cast<int64_t>(head) * rows * kCkStatsMax;
  const int64_t chunk_stride = static_cast<int64_t>(heads) * rows * kCkStatsMax;
  float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
  for (int c = 0; c < chunks; ++c) {
    const float* slot = base + static_cast<int64_t>(c) * chunk_stride;
    const float mc = slot[dim];
    const float lc = slot[dim + 1];
    const float x0 = slot[2 * u], x1 = slot[2 * u + 1];
    const float mn = fmaxf(m, mc);
    const float w = __expf(m - mn), wc = __expf(mc - mn);
    l = l * w + lc * wc;
    a0 = a0 * w + x0 * wc;
    a1 = a1 * w + x1 * wc;
    m = mn;
  }
  *reinterpret_cast<uint*>(
      out + static_cast<int64_t>(row) * out_row_stride +
      static_cast<int64_t>(head) * dim + 2 * u) =
      static_cast<uint>(f32_to_bf16(a0 / l)) |
      (static_cast<uint>(f32_to_bf16(a1 / l)) << 16);
}

extern "C" int apxinf_hip_native_act_self_attention(const void* q, const void* k,
                                                    const void* v, void* out, int rows,
                                                    int heads, int dim, long token_stride,
                                                    long v_token_stride, void* stream) {
  if (rows <= 0 || rows > 16 || heads <= 0 || dim <= 0 || dim > 256 || dim % 2 != 0 ||
      token_stride != static_cast<long>(dim) * heads ||
      v_token_stride < static_cast<long>(dim) * heads) {
    return kInvalidArgument;
  }
  const size_t shared = static_cast<size_t>(3 * rows * dim) * 2 +
                        static_cast<size_t>(rows * rows + rows) * 4;
  const float scale = 1.0f / sqrtf(static_cast<float>(dim));
  act_self_attention_kernel<<<heads, kAttentionBlock, shared, as_stream(stream)>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<const bf16*>(v),
      static_cast<bf16*>(out), rows, heads, dim, token_stride, v_token_stride, scale);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_act_cross_attention(
    const void* q, const void* k, const void* v, void* out, void* scratch,
    int rows, int keys, int heads, int dim, long q_row_stride, long kv_stride,
    void* stream) {
  // Contract: rows <= 16, dim <= 96 (uints/row <= 48), 128-thread blocks
  // with 4 warps. The partial template instantiates on (ROWS, DIM); the
  // geometric shapes the model runs are (10, 96) and a few oracle shapes.
  if (rows <= 0 || rows > 16 || keys <= 0 || heads <= 0 || dim <= 0 ||
      dim > 96 || dim % 2 != 0 || q_row_stride < static_cast<long>(dim) * heads ||
      kv_stride < static_cast<long>(dim) * heads || scratch == nullptr) {
    return kInvalidArgument;
  }
  const int chunks = (keys + kCkChunk - 1) / kCkChunk;
  const float scale = 1.0f / sqrtf(static_cast<float>(dim));
  const dim3 grid(chunks, heads);
  const size_t shared = static_cast<size_t>(2 * kCkChunk * dim) * 2;
  auto launch = [&](auto rows_tag, auto dim_tag) {
    constexpr int R = decltype(rows_tag)::value;
    constexpr int D = decltype(dim_tag)::value;
    act_cross_partial_kernel<R, D><<<grid, kAttentionBlock, shared, as_stream(stream)>>>(
        static_cast<const bf16*>(q), static_cast<const bf16*>(k),
        static_cast<const bf16*>(v), static_cast<float*>(scratch), keys,
        static_cast<int64_t>(kv_stride), static_cast<int64_t>(q_row_stride),
        rows, scale);
  };
  hipError_t partial_status;
  if (rows == 10 && dim == 96) {
    launch(std::integral_constant<int, 10>{}, std::integral_constant<int, 96>{});
  } else if (rows <= 8 && dim == 64) {
    launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 64>{});
  } else if (rows <= 16 && dim == 64) {
    launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 64>{});
  } else {
    return kNoCkInstance;  // no template instantiation for this geometry
  }
  partial_status = hipGetLastError();
  if (partial_status != hipSuccess) return static_cast<int>(partial_status);
  act_cross_combine_kernel<<<rows * heads, dim / 2, 0, as_stream(stream)>>>(
      static_cast<const float*>(scratch), static_cast<bf16*>(out), chunks, heads,
      rows, dim, static_cast<int64_t>(dim) * heads);
  return last_launch_status();
}
