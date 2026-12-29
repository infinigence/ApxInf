// Folded flash-decoding attention for `apxinf_hip::native`, specialized for
// the geometry pi05's action expert runs 180 times per forward: one batch,
// few query rows whose heads all share one KV head, head_dim 256, many keys,
// no mask.
//
//   q   [q_rows, 256]        q_rows = q_tokens * q_heads, head-major fold
//   k,v [kv_rows, 256]       rows `kv_row_stride` elements apart
//   out [q_rows, 256]
//
// The kernel pair (see native/attention.rs, `AttentionKernel::Folded`):
//
//   `folded_partial`  grid (q_rows/8, 8): one row per warp, lane l owns dims
//                     [8l, 8l+8). The warp's 32 uint4 loads cover one 512-B
//                     K (or V) row exactly once -- zero load redundancy, no
//                     LDS staging, no barriers. Two keys per iteration keep
//                     two independent butterfly chains in flight. The
//                     256-dim dot is a 5-step `ds_bpermute` butterfly (the
//                     `__shfl_xor_sync` wrapper costs ~11 instructions per
//                     call on this stack; the raw intrinsic is one, with the
//                     float bit-cast done explicitly so no `v_cvt` round
//                     trip creeps in). F32 online softmax throughout.
//   `folded_combine`  grid q_rows: merges the 8 splits' (max, sum, acc)
//                     partials from scratch [q_rows][8][258].
//
// K/V is read about once per 8-row group through L1/L2, so the pair runs at
// a fraction of the CK split-KV + combine it replaces (probe
// devlocal/pi05-hip/perf/attention_probe.cpp: 19.9 us against 27.5, warm L2).
// Scores, probabilities and the PV sum stay F32 and the output is rounded
// once -- the reference kernel's numerics, closer to the CUDA port than
// CK's BF16-rounded probabilities.

#include "common.h"

namespace {

using namespace apxinf_hip;
using bf16 = uint16_t;

// One-instruction lane exchange. AMD-only by construction: this translation
// unit only compiles for AMD targets, and the dispatch in attention.rs gates
// on RDNA (wave32) architectures.
__device__ __forceinline__ float bshuf(float v, int mask) {
  const int r = __builtin_amdgcn_ds_bpermute((__lane_id() ^ mask) << 2,
                                             __float_as_int(v));
  return __int_as_float(r);
}

__device__ __forceinline__ float lowf(uint32_t w) {
  return __uint_as_float(w << 16);
}
__device__ __forceinline__ float highf(uint32_t w) {
  return __uint_as_float(w & 0xffff0000u);
}

constexpr int kDim = 256;   // head_dim; this kernel is D-specialized
constexpr int kSplits = 8;  // K-splits, measured fastest (probe, 2026-11-17)
constexpr int kRowsPerBlock = 8;
constexpr int kStats = kDim + 2;  // acc + max + sum per (row, split)

// One contiguous run of keys [j0, j1) for one (row, split). Factored out so a
// masked call can run it twice -- the keys before the gap, then the keys after
// it -- without duplicating the butterfly chains.
__device__ __forceinline__ void folded_range(const uint32_t* q4, const bf16* k,
                                            const bf16* v, int64_t kv_stride,
                                            int j0, int j1, int lane8, float scale,
                                            float* acc, float& run_max,
                                            float& run_sum) {
  const bf16* kp = k + (int64_t)j0 * kv_stride + lane8;
  const bf16* vp = v + (int64_t)j0 * kv_stride + lane8;
  int j = j0;
    for (; j + 1 < j1; j += 2, kp += 2 * kv_stride, vp += 2 * kv_stride) {
      const uint4 ka = *reinterpret_cast<const uint4*>(kp);
      const uint4 va = *reinterpret_cast<const uint4*>(vp);
      const uint4 kb = *reinterpret_cast<const uint4*>(kp + kv_stride);
      const uint4 vb = *reinterpret_cast<const uint4*>(vp + kv_stride);
      const uint32_t kwa[4] = {ka.x, ka.y, ka.z, ka.w};
      const uint32_t kwb[4] = {kb.x, kb.y, kb.z, kb.w};
      const uint32_t vwa[4] = {va.x, va.y, va.z, va.w};
      const uint32_t vwb[4] = {vb.x, vb.y, vb.z, vb.w};
      float da = 0.0f, db = 0.0f;
  #pragma unroll
      for (int h = 0; h < 4; ++h) {
        da += lowf(q4[h]) * lowf(kwa[h]) + highf(q4[h]) * highf(kwa[h]);
        db += lowf(q4[h]) * lowf(kwb[h]) + highf(q4[h]) * highf(kwb[h]);
      }
      da += bshuf(da, 16); da += bshuf(da, 8); da += bshuf(da, 4); da += bshuf(da, 2); da += bshuf(da, 1);
      db += bshuf(db, 16); db += bshuf(db, 8); db += bshuf(db, 4); db += bshuf(db, 2); db += bshuf(db, 1);
      const float sa = da * scale, sb = db * scale;
      const float ma = fmaxf(run_max, sa);
      const float ca = __expf(run_max - ma), pa = __expf(sa - ma);
      const float mb = fmaxf(ma, sb);
      const float cb = __expf(ma - mb), pb = __expf(sb - mb);
      run_sum = (run_sum * ca + pa) * cb + pb;
      run_max = mb;
      const float c2 = ca * cb, pac = pa * cb;
  #pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float v0 = lowf(vwa[h]), v1 = highf(vwa[h]);
        const float u0 = lowf(vwb[h]), u1 = highf(vwb[h]);
        acc[2 * h] = acc[2 * h] * c2 + pac * v0 + pb * u0;
        acc[2 * h + 1] = acc[2 * h + 1] * c2 + pac * v1 + pb * u1;
      }
    }
    for (; j < j1; ++j, kp += kv_stride, vp += kv_stride) {
      const uint4 ka = *reinterpret_cast<const uint4*>(kp);
      const uint4 va = *reinterpret_cast<const uint4*>(vp);
      const uint32_t kwa[4] = {ka.x, ka.y, ka.z, ka.w};
      const uint32_t vwa[4] = {va.x, va.y, va.z, va.w};
      float da = 0.0f;
  #pragma unroll
      for (int h = 0; h < 4; ++h) da += lowf(q4[h]) * lowf(kwa[h]) + highf(q4[h]) * highf(kwa[h]);
      da += bshuf(da, 16); da += bshuf(da, 8); da += bshuf(da, 4); da += bshuf(da, 2); da += bshuf(da, 1);
      const float sa = da * scale;
      const float ma = fmaxf(run_max, sa);
      const float ca = __expf(run_max - ma), pa = __expf(sa - ma);
      run_sum = run_sum * ca + pa;
      run_max = ma;
  #pragma unroll
      for (int h = 0; h < 4; ++h) {
        acc[2 * h] = acc[2 * h] * ca + pa * lowf(vwa[h]);
        acc[2 * h + 1] = acc[2 * h + 1] * ca + pa * highf(vwa[h]);
      }
    }
}

template <int kRows, int kSplitsN>
__global__ void folded_partial(const bf16* q, const bf16* k, const bf16* v,
                               float* scratch, int kv_tokens,
                               int64_t kv_stride, float scale,
                               int gap_start, int gap_end,
                               const int* __restrict__ gap_pair) {
  if (gap_pair != nullptr) {
    gap_start = gap_pair[0];
    gap_end = gap_pair[1];
    if (gap_start < 0) gap_start = 0;
    if (gap_end < gap_start) gap_end = gap_start;
    if (gap_end > kv_tokens) gap_end = kv_tokens;
  }
  const int row = blockIdx.x * kRows + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int split = blockIdx.y;
  const int lane8 = lane * 8;
  uint32_t q4[4];
  {
    const uint4 t = *reinterpret_cast<const uint4*>(q + (int64_t)row * kDim + lane8);
    q4[0] = t.x; q4[1] = t.y; q4[2] = t.z; q4[3] = t.w;
  }
  // Keys in [gap_start, gap_end) are invisible to every query. The *visible*
  // keys are what gets split, so each split does the same amount of work
  // whether or not a gap is present.
  const int gap_len = gap_end - gap_start;
  const int visible = kv_tokens - gap_len;
  const int keys_per_split = (visible + kSplitsN - 1) / kSplitsN;
  const int v0 = split * keys_per_split;
  const int v1 = min(visible, v0 + keys_per_split);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float run_max = -INFINITY;
  float run_sum = 0.0f;
  if (gap_len == 0) {
    folded_range(q4, k, v, kv_stride, v0, v1, lane8, scale, acc, run_max, run_sum);
  } else {
    // Visible [v0, min(v1, gap_start)) is physical [v0, min(v1, gap_start));
    // visible [max(v0, gap_start), v1) is physical shifted by gap_len.
    const int a0 = v0;
    const int a1 = min(v1, gap_start);
    if (a0 < a1) folded_range(q4, k, v, kv_stride, a0, a1, lane8, scale, acc, run_max, run_sum);
    const int b0 = max(v0, gap_start) + gap_len;
    const int b1 = v1 + gap_len;
    if (b0 < b1) folded_range(q4, k, v, kv_stride, b0, b1, lane8, scale, acc, run_max, run_sum);
  }
  float* slot = scratch + ((int64_t)row * kSplitsN + split) * kStats;
  if (lane == 0) {
    slot[kDim] = run_max;
    slot[kDim + 1] = run_sum;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) slot[lane8 + i] = acc[i];
}

template <int kRows, int kSplitsN>
__global__ void folded_combine(const float* scratch, bf16* out) {
  const int row = blockIdx.x;
  const int d = threadIdx.x;
  const float* base = scratch + (int64_t)row * kSplitsN * kStats;
  float m = -INFINITY;
  for (int s = 0; s < kSplitsN; ++s) m = fmaxf(m, base[s * kStats + kDim]);
  if (m == -INFINITY) {
    // Every split of this row fell inside the gap: no visible key at all.
    out[(int64_t)row * kDim + d] = 0;
    return;
  }
  float sum = 0.0f, value = 0.0f;
  for (int s = 0; s < kSplitsN; ++s) {
    const float w = __expf(base[s * kStats + kDim] - m);
    sum += base[s * kStats + kDim + 1] * w;
    value += base[s * kStats + d] * w;
  }
  out[(int64_t)row * kDim + d] = f32_to_bf16(value / sum);
}

}  // namespace

extern "C" int apxinf_hip_folded_attention(const void* q, const void* k,
                                           const void* v, void* out,
                                           void* scratch, int q_rows,
                                           int kv_tokens, int64_t kv_row_stride,
                                           float scale, int gap_start,
                                           int gap_end, void* stream) {
  if (q_rows <= 0 || q_rows % kRowsPerBlock != 0 || kv_tokens <= 0 ||
      kv_row_stride < kDim || kv_row_stride % 8 != 0 || gap_start < 0 ||
      gap_end < gap_start || gap_end > kv_tokens) {
    return kInvalidArgument;
  }
  // Both kernels read Q, K and V as uint4 vectors from the base pointers;
  // the Rust entry checks this too, and a caller reaching the C ABI directly
  // must get a refusal rather than an unaligned vector load.
  if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(k) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(v) & 15u) != 0) {
    return kInvalidArgument;
  }
  hipStream_t s = as_stream(stream);
  const dim3 grid(q_rows / kRowsPerBlock, kSplits);
  folded_partial<kRowsPerBlock, kSplits><<<grid, kRowsPerBlock * 32, 0, s>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k),
      static_cast<const bf16*>(v), static_cast<float*>(scratch), kv_tokens,
      kv_row_stride, scale, gap_start, gap_end, nullptr);
  const hipError_t partial = hipGetLastError();
  if (partial != hipSuccess) return static_cast<int>(partial);
  folded_combine<kRowsPerBlock, kSplits><<<q_rows, kDim, 0, s>>>(
      static_cast<const float*>(scratch), static_cast<bf16*>(out));
  return last_launch_status();
}

// The same pair at a wider tile, for shapes with many query rows over few keys
// -- pi05's prefix is 5696 rows over 712 keys. `rows_per_block` and `splits`
// are runtime so the tile can be swept by measurement; the instantiations are
// compile-time. `rows_per_block * 32` threads must fit a 1024-thread block.
extern "C" int apxinf_hip_folded_wide_attention(
    const void* q, const void* k, const void* v, void* out, void* scratch,
    int q_rows, int kv_tokens, int64_t kv_row_stride, float scale,
    int gap_start, int gap_end, int rows_per_block, int splits, void* stream) {
  if (q_rows <= 0 || kv_tokens <= 0 || kv_row_stride < kDim ||
      kv_row_stride % 8 != 0 || gap_start < 0 || gap_end < gap_start ||
      gap_end > kv_tokens) {
    return kInvalidArgument;
  }
  hipStream_t s = as_stream(stream);
#define APXINF_FOLDED_WIDE(R, S)                                              \
  if (rows_per_block == (R) && splits == (S)) {                               \
    if (q_rows % (R) != 0) return kInvalidArgument;                           \
    folded_partial<R, S><<<dim3(q_rows / (R), (S)), (R) * 32, 0, s>>>(        \
        static_cast<const bf16*>(q), static_cast<const bf16*>(k),             \
        static_cast<const bf16*>(v), static_cast<float*>(scratch), kv_tokens, \
        kv_row_stride, scale, gap_start, gap_end, nullptr);                   \
    const hipError_t partial = hipGetLastError();                             \
    if (partial != hipSuccess) return static_cast<int>(partial);              \
    folded_combine<R, S><<<q_rows, kDim, 0, s>>>(                            \
        static_cast<const float*>(scratch), static_cast<bf16*>(out));         \
    return last_launch_status();                                              \
  }
  APXINF_FOLDED_WIDE(8, 8)
  APXINF_FOLDED_WIDE(8, 4)
  APXINF_FOLDED_WIDE(8, 2)
  APXINF_FOLDED_WIDE(8, 1)
  APXINF_FOLDED_WIDE(16, 4)
  APXINF_FOLDED_WIDE(16, 2)
  APXINF_FOLDED_WIDE(16, 1)
  APXINF_FOLDED_WIDE(32, 4)
  APXINF_FOLDED_WIDE(32, 2)
  APXINF_FOLDED_WIDE(32, 1)
#undef APXINF_FOLDED_WIDE
  return kInvalidArgument;
}

extern "C" int apxinf_hip_folded_attention_masked(
    const void* q, const void* k, const void* v, void* out, void* scratch,
    int q_rows, int kv_tokens, int64_t kv_row_stride, float scale,
    const void* gap_pair, void* stream) {
  if (q_rows <= 0 || q_rows % kRowsPerBlock != 0 || kv_tokens <= 0 ||
      kv_row_stride < kDim || kv_row_stride % 8 != 0 || gap_pair == nullptr) {
    return kInvalidArgument;
  }
  hipStream_t s = as_stream(stream);
  const dim3 grid(q_rows / kRowsPerBlock, kSplits);
  folded_partial<kRowsPerBlock, kSplits><<<grid, kRowsPerBlock * 32, 0, s>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k),
      static_cast<const bf16*>(v), static_cast<float*>(scratch), kv_tokens,
      kv_row_stride, scale, 0, 0, static_cast<const int*>(gap_pair));
  const hipError_t partial = hipGetLastError();
  if (partial != hipSuccess) return static_cast<int>(partial);
  folded_combine<kRowsPerBlock, kSplits><<<q_rows, kDim, 0, s>>>(
      static_cast<const float*>(scratch), static_cast<bf16*>(out));
  return last_launch_status();
}
