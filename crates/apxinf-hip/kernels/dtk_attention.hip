// Hygon BW (gfx936), DTK's 16x16x16 BF16 matrix multiply with F32 accumulation.
// One wave owns 16 queries. MQA heads are folded into the query rows by the
// caller. For short queries waves visit disjoint key tiles, then merge once.
#include "common.h"
#include <climits>
#include <du_mma.h>

namespace {
using namespace apxinf_hip;
using namespace du::dumma;
using bf16 = uint16_t;
using Query = DUFragment<matrix_a, 16, 16, 16, __hip_bfloat16, row_major>;
using Key = DUFragment<matrix_b, 16, 16, 16, __hip_bfloat16, col_major>;
using Value = DUFragment<matrix_b, 16, 16, 16, __hip_bfloat16, row_major>;
using Acc = DUFragment<accumulator, 16, 16, 16, float>;

template <int D>
__global__ void attention(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                          int queries, int heads, int keys, int64_t kv_batch_stride,
                          int splits, float* partial, float scale) {
  constexpr int tiles = (D + 15) / 16;
  const int lane = threadIdx.x & 15, group = threadIdx.x >> 4;
  const int batch = blockIdx.z / splits, split = blockIdx.z % splits;
  const int i = blockIdx.x * 16 + lane, h = blockIdx.y;
  const int stride = heads * D;
  q += (int64_t(batch) * queries + min(i, queries - 1)) * stride + h * D;
  k += batch * kv_batch_stride + h * D;
  v += batch * kv_batch_stride + h * D;

  Query query[tiles];
  Acc output[tiles];
  #pragma unroll
  for (int j = 0; j < tiles; ++j) {
    const int col = j * 16 + group * 4;
    if (col < D) __builtin_memcpy(query[j].x, q + col, 8);
    else __builtin_memset(query[j].x, 0, 8);
    du_fill_fragment(output[j], 0.f);
  }

  float maximum = -INFINITY, sum = 0.f;
  for (int n = split * 16; n < keys; n += splits * 16) {
    // DTK returns columns group + 4*t. Permute the K rows so the four
    // scores in a lane are adjacent, just as the next MMA's A operand needs.
    const int row = min(n + (lane % 4) * 4 + lane / 4, keys - 1);
    Acc scores;
    du_fill_fragment(scores, 0.f);
    #pragma unroll
    for (int j = 0; j < tiles; ++j) {
      Key key;
      const int col = j * 16 + group * 4;
      if (col < D) __builtin_memcpy(key.x, k + int64_t(row) * stride + col, 8);
      else __builtin_memset(key.x, 0, 8);
      du_mma_sync(scores, query[j], key, scores);
    }
    float next = maximum;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      scores.x[t] = n + group * 4 + t < keys ? scores.x[t] * scale : -INFINITY;
      next = fmaxf(next, scores.x[t]);
    }
    next = fmaxf(next, __shfl_xor_sync(~0ull, next, 16, 64));
    next = fmaxf(next, __shfl_xor_sync(~0ull, next, 32, 64));
    const float correction = __expf(maximum - next);
    maximum = next;
    sum *= correction;

    // Keep the softmax in F32. A second MMA adds back the BF16 rounding
    // residual of the probabilities before the final output rounding.
    Query prob, residual;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const float p = __expf(scores.x[t] - maximum);
      sum += p;
      prob.x[t] = __float2bfloat16(p);
      residual.x[t] = __float2bfloat16(p - __bfloat162float(prob.x[t]));
    }
    #pragma unroll
    for (int j = 0; j < tiles; ++j) {
      Value value;
      const int col = j * 16 + lane;
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        output[j].x[t] *= correction;
        const int key = n + group * 4 + t;
        const bf16 x = key < keys && col < D ? v[int64_t(key) * stride + col] : 0;
        __builtin_memcpy(&value.x[t], &x, 2);
      }
      du_mma_sync(output[j], prob, value, output[j]);
      du_mma_sync(output[j], residual, value, output[j]);
    }
  }
  sum += __shfl_xor_sync(~0ull, sum, 16, 64);
  sum += __shfl_xor_sync(~0ull, sum, 32, 64);
  if (i >= queries) return;
  const int64_t rows = int64_t(gridDim.z / splits) * queries * heads;
  const int64_t row = (int64_t(batch) * queries + i) * heads + h;
  const int64_t index = split * rows + row;
  if (splits > 1 && group == 0) partial[index] = maximum + __logf(sum);
  #pragma unroll
  for (int j = 0; j < tiles; ++j) {
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int col = j * 16 + group + 4 * t;
      if (col >= D) continue;
      const float x = output[j].x[t] / sum;
      if (splits > 1) partial[rows * splits + index * D + col] = x;
      else out[row * D + col] = f32_to_bf16(x);
    }
  }
}

// One workgroup per query head. The first wave normalizes the log-sum-exps
// from all key splits, then each thread combines one of the 256 channels.
__global__ void combine(const float* partial, bf16* out, int splits) {
  __shared__ float weight[64];
  const int tid = threadIdx.x;
  const int64_t rows = gridDim.x, row = blockIdx.x;
  if (tid < 64) {
    const float lse = tid < splits ? partial[tid * rows + row] : -INFINITY;
    float m = lse;
    #pragma unroll
    for (int x = 32; x; x >>= 1) m = fmaxf(m, __shfl_xor_sync(~0ull, m, x, 64));
    const float w = __expf(lse - m);
    float sum = w;
    #pragma unroll
    for (int x = 32; x; x >>= 1) sum += __shfl_xor_sync(~0ull, sum, x, 64);
    weight[tid] = w / sum;
  }
  __syncthreads();
  const int64_t index = row * 256 + tid;
  float acc = 0.f;
  for (int j = 0; j < splits; ++j) {
    acc += weight[j] * partial[rows * splits + j * rows * 256 + index];
  }
  out[index] = f32_to_bf16(acc);
}
}  // namespace

extern "C" int apxinf_hip_dtk_attention(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                                        int batch, int queries, int heads, int dim, int keys,
                                        int64_t kv_batch_stride, int splits, float* partial,
                                        float scale, void* stream) {
  if (queries < 1 || heads < 1 || heads > 65535 || batch < 1 || splits < 1 || splits > 64 ||
      batch > 65535 / splits || queries > INT_MAX / batch / heads ||
      keys <= (splits - 1) * 16 || keys > INT_MAX - splits * 16 ||
      (splits > 1 && (dim != 256 || !partial))) return kInvalidArgument;
  const dim3 grid((queries - 1) / 16 + 1, heads, batch * splits);
  if (dim == 72) {
    attention<72><<<grid, 64, 0, as_stream(stream)>>>(q, k, v, out, queries, heads, keys,
                                                      kv_batch_stride, splits, partial, scale);
  } else if (dim == 256) {
    attention<256><<<grid, 64, 0, as_stream(stream)>>>(q, k, v, out, queries, heads, keys,
                                                       kv_batch_stride, splits, partial, scale);
  } else {
    return kInvalidArgument;
  }
  int status = last_launch_status();
  if (status != 0 || splits == 1) return status;
  combine<<<batch * queries * heads, 256, 0, as_stream(stream)>>>(partial, out, splits);
  return last_launch_status();
}
