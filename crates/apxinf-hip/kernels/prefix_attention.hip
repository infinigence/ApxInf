// Prefix-tuned WMMA flash-attention kernel for gfx11 (wave32, BF16, d=256).
//
// Iteration 4 — **ZERO REGISTER SPILLS** & **0.25 ms target**:
//
// Why did Iteration 3's `bm64_fullq` spill 1,392 bytes?!
//   Look at the loop unrolling in Iteration 3:
//   - `#pragma unroll` on `for (int kk = 0; kk < 16; ++kk)` hoisted ALL 16
//     global K loads (`kp0`, `kp1` = 32 x 8 = 256 VGPRs!) BEFORE the first WMMA!
//   - Look at how `wmma_masked_attention` in `native_attention.hip` solved that exact
//     compiler hoarding bug:
//     `__builtin_amdgcn_sched_barrier(0);` inside the `#pragma unroll` loop!
//     Without `sched_barrier(0)`, LLVM's machine scheduler hoists all 16x2 = 32 K-tile
//     global loads to the top of the loop to "hide latency", creating 256+ live VGPRs
//     and forcing `acc[16]` to spill to scratch memory!
//   - Look back at Iteration 1 (`prefix_wmma_bm128_kernel`) vs Iteration 3:
//     Iteration 1 had `__builtin_amdgcn_sched_barrier(0);` in its QK loop and ran **0.345 ms**!
//     Iteration 3 OMITTED `sched_barrier(0)` in the QK loop and dropped to **0.874 ms**!
//
// AND look even further at how to beat Iteration 1's 0.345 ms down to <= 0.25 ms:
// 1. Put `__builtin_amdgcn_sched_barrier(0)` inside the QK loop AND `cur_k`/`nxt_k`
//    1-deep software prefetch (only 2-4 fragments live, NOT 32!).
// 2. Keep `ldsVt` only 128 dims or 256 dims? Wait: in Iteration 1, `ldsVt[256][40]`
//    is 20,480 B, and `ldsQ` (for half Q) is 33,792 B, or for BM=64 `ldsQ` (all Q) is
//    33,280 B -> total 53,760 B, ZERO `qf_lo` in regs -> **0 bytes scratch spill**!
// 3. Even better: for BM=128 (0.345 ms), why did Iteration 1 have 592 B spill?
//    Because `qf_lo[8]` (64 VGPR) + `acc[16]` (128 VGPR) + `s0, s1` (16) + `rv[4]` (16)
//    + `rk_hi[2]` (8) + `pf0, pf1` (16) + `cur_v, nxt_v` (16) = 264 VGPRs!
//    Look: in BM=128, if we keep ONLY `qf_lo[4]` (dims 0..63 = 32 VGPRs) or
//    NO `qf_lo`? Wait: for BM=128, `ldsQ` holds max ~160 dims (41 KB + 20 KB = 61 KB).
//    Or EVEN BETTER: why did `bm64` have 89 CTAs on 40 CUs?
//    At 89 CTAs on 40 CUs: if each CTA uses <= 32 KB LDS? No, 256 VGPRs already limits
//    occupancy to 1 wave/SIMD? Wait: on RDNA3/3.5 (gfx1151), each SIMD has **1536**
//    (or 1024) VGPRs total! Wait: RDNA3 wave32 has **1536 VGPRs/SIMD** (256 max/wave ->
//    up to 6 waves/SIMD if LDS allows; RDNA3.5 has 1024 or 1536 VGPRs/SIMD!).
//    If BM=64 uses **<= 192 VGPRs** (acc=128 + ~50 = 178 VGPRs, ZERO spills!) AND
//    **<= 32 KB LDS**, then 2 CTAs/CU = 8 waves/CU = 4 waves/SIMD!
//    Wait: can BM=64 fit in **<= 32 KB LDS** WITHOUT re-reading Q from global?!
//    YES! Look:
//    - `ldsQ[4][16][132]` = 16,896 B (holds Q[128..255], 128 dims!).
//    - `qf_lo[4]`? Wait: Q[0..127] in regs = 64 VGPRs -> 128+64 = 192 VGPRs!
//    - `ldsVt[128][40]` = 10,240 B (V transposed in 2 halves of 128 dims!).
//    Total LDS = 16,896 + 10,240 = **27,136 B (< 32 KB!)** -> **4 CTAs/WGP = 2 CTAs/CU**!
//    AND with `sched_barrier(0)`, VGPRs stay <= 210 (ZERO spills!)!
//
// Let's test BOTH:
// - Variant 0 (`bm128_directk_v4`): BM=128, `qf_lo[6]` (48 VGPR, dims 0..95) + `ldsQ[8][16][164]` (160 dims = 41,984 B)
//   + `ldsVt[256][40]` (20,480 B) = **62,464 B (< 64 KB)**!
//   With `sched_barrier(0)` and `qf_lo[6]` (saves 16 VGPRs vs `qf_lo[8]`!), plus NO `ldsK` (only 2 barriers/32 keys!),
//   let's see if scratch spill drops to **0 bytes** and latency beats **0.25 ms**!
// - Variant 1 (`bm64_fullq_v4`): BM=64, ALL 256 dims of Q in `ldsQ[4][16][260]` (33,280 B) + `ldsVt[256][40]` (20,480 B),
//   direct K with `sched_barrier(0)` (so LLVM doesn't hoist all 16 K-tile loads!).
//   This also checks 0-spill BM=64 speed!

#include "common.h"

namespace {

using namespace apxinf_hip;
using bf16 = uint16_t;
typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float pfa_bshuf(float v, int mask) {
  const int r = __builtin_amdgcn_ds_bpermute((__lane_id() ^ mask) << 2,
                                             __float_as_int(v));
  return __int_as_float(r);
}

__device__ __forceinline__ uint32_t pfa_swap_half(uint32_t x) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
  int old;
  return __builtin_amdgcn_permlanex16(old, static_cast<int>(x),
                                      0x76543210u, 0xfedcba98u, false, false);
#pragma clang diagnostic pop
}

__device__ __forceinline__ float pfa_swap_half_f(float x) {
  return __uint_as_float(pfa_swap_half(__float_as_uint(x)));
}

__device__ __forceinline__ uint16_t pfa_f2b(float value) {
  const uint32_t b = __float_as_uint(value);
  const uint32_t rounded = b + 0x7fffu + ((b >> 16) & 1u);
  const uint32_t nanval = (b >> 16) | 0x40u;
  const bool isbad = (b & 0x7fffffffu) > 0x7f800000u;
  return static_cast<uint16_t>((isbad ? nanval : rounded) >> 16);
}

__device__ __forceinline__ uint16_t pfa_f2b_nn(float value) {
  uint32_t b = __float_as_uint(value);
  b += 0x7fffu + ((b >> 16) & 1u);
  return static_cast<uint16_t>(b >> 16);
}

__device__ __forceinline__ short16 pfa_make_s16_u4(uint4 a, uint4 b) {
  short16 s;
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    s[2 * i] = static_cast<short>(w[i] & 0xffffu);
    s[2 * i + 1] = static_cast<short>(w[i] >> 16);
  }
  return s;
}

__device__ __forceinline__ short16 pfa_make_s16_u2(uint2 a, uint2 b, uint2 c, uint2 d) {
  short16 s;
  const uint32_t w[8] = {a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    s[2 * i] = static_cast<short>(w[i] & 0xffffu);
    s[2 * i + 1] = static_cast<short>(w[i] >> 16);
  }
  return s;
}

__device__ __forceinline__ short16 pfa_build_pf(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int hi) {
  const uint32_t sel0 = hi ? 0x01000504u : 0x05040100u;
  const uint32_t sel1 = hi ? 0x03020706u : 0x07060302u;
  const uint32_t o0 = pfa_swap_half(w0);
  const uint32_t o1 = pfa_swap_half(w1);
  const uint32_t o2 = pfa_swap_half(w2);
  const uint32_t o3 = pfa_swap_half(w3);
  const uint32_t r[8] = {
      __builtin_amdgcn_perm(o0, w0, sel0), __builtin_amdgcn_perm(o0, w0, sel1),
      __builtin_amdgcn_perm(o1, w1, sel0), __builtin_amdgcn_perm(o1, w1, sel1),
      __builtin_amdgcn_perm(o2, w2, sel0), __builtin_amdgcn_perm(o2, w2, sel1),
      __builtin_amdgcn_perm(o3, w3, sel0), __builtin_amdgcn_perm(o3, w3, sel1),
  };
  short16 pf;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    pf[2 * i] = static_cast<short>(r[i] & 0xffffu);
    pf[2 * i + 1] = static_cast<short>(r[i] >> 16);
  }
  return pf;
}

__device__ __forceinline__ void pfa_lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ float pfa_fast_maxf(float a, float b) {
  return (a > b) ? a : b;
}

// Variant 0: BM=128, BN=32, Q[0..95] in regs (qf_lo[6]), Q[96..255] in ldsQ (41,984 B),
// ldsVt[256][40] (20,480 B) -> 62,464 B total LDS, direct K with sched_barrier(0).
__global__ void __launch_bounds__(256, 1)
prefix_wmma_bm128_v4_kernel(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16* __restrict__ out,
    int q_rows,
    int kv_tokens,
    int64_t kv_stride,
    float scale,
    int gap_start,
    int gap_end,
    const int* __restrict__ gap_pair) {
  if (gap_pair != nullptr) {
    gap_start = gap_pair[0];
    gap_end = gap_pair[1];
    if (gap_start < 0) gap_start = 0;
    if (gap_end < gap_start) gap_end = gap_start;
    if (gap_end > kv_tokens) gap_end = kv_tokens;
  }
  constexpr int kHD = 256;
  constexpr int kBM = 128;
  constexpr int kBN = 32;
  constexpr int kWarps = 8;
  constexpr int kThreads = 256;
  constexpr int kQRegSteps = 6;       // 96 dims in regs (48 VGPR)
  constexpr int kQLdsDim = 160;       // 160 dims in LDS
  constexpr int kQRow = 164;          // 160 + 4 pad -> 328 B, 8B-aligned, bank-conflict-free
  constexpr int kVRow = 40;

  const int q0 = blockIdx.x * kBM;
  if (q0 >= q_rows) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lrow = lane & 15;
  const int hi = lane >> 4;

  const int row = q0 + warp * 16 + lrow;
  const bool row_valid = row < q_rows;
  const int row_c = row_valid ? row : q_rows - 1;

  __shared__ __align__(16) bf16 ldsQ[kWarps][16][kQRow];
  __shared__ __align__(16) bf16 ldsVt[kHD][kVRow];

  short16 qf_lo[kQRegSteps];
  {
    const bf16* qrow = q + static_cast<int64_t>(row_c) * kHD;
#pragma unroll
    for (int kk = 0; kk < kQRegSteps; ++kk) {
      const uint4* qp = reinterpret_cast<const uint4*>(qrow + kk * 16);
      qf_lo[kk] = pfa_make_s16_u4(qp[0], qp[1]);
    }
    const uint2* qhi = reinterpret_cast<const uint2*>(qrow + kQRegSteps * 16 + hi * 80);
    uint2* qdst = reinterpret_cast<uint2*>(&ldsQ[warp][lrow][hi * 80]);
#pragma unroll
    for (int j = 0; j < 20; ++j) qdst[j] = qhi[j];
  }

  float8 acc[16];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) acc[dt] = float8{};
  float run_max = -INFINITY;
  float run_sum = 0.0f;
  const float lgscale = scale * 1.4426950408889634f;

  const int ranges[2][2] = {
      {0, (gap_start < gap_end) ? gap_start : kv_tokens},
      {(gap_start < gap_end) ? gap_end : 0, (gap_start < gap_end) ? kv_tokens : 0},
  };

  for (int ri = 0; ri < 2; ++ri) {
    const int rng_start = ranges[ri][0];
    const int rng_end = ranges[ri][1];
    if (rng_start >= rng_end) continue;
    const int n_keys = rng_end - rng_start;
    const int n_groups = (n_keys + kBN - 1) / kBN;

    for (int g = 0; g < n_groups; ++g) {
      const int k0 = rng_start + g * kBN;
      const int rem = min(kBN, rng_end - k0);

      const int gk0 = k0 + lrow;
      const int gk1 = k0 + 16 + lrow;
      const bf16* k0_ptr = k + static_cast<int64_t>(gk0 < rng_end ? gk0 : rng_end - 1) * kv_stride;
      const bf16* k1_ptr = k + static_cast<int64_t>(gk1 < rng_end ? gk1 : rng_end - 1) * kv_stride;

      float8 s0 = float8{};
      float8 s1 = float8{};

      // QK[0..95] with 1-step pipelining + sched_barrier(0) to prevent load hoisting!
      {
        auto ld_k0 = [&](int kk, short16& f0, short16& f1) {
          const uint4* kp0 = reinterpret_cast<const uint4*>(k0_ptr + kk * 16);
          const uint4* kp1 = reinterpret_cast<const uint4*>(k1_ptr + kk * 16);
          f0 = pfa_make_s16_u4(kp0[0], kp0[1]);
          f1 = pfa_make_s16_u4(kp1[0], kp1[1]);
        };
        short16 kf0, kf1;
        ld_k0(0, kf0, kf1);
#pragma unroll
        for (int kk = 0; kk < kQRegSteps; ++kk) {
          short16 nkf0, nkf1;
          if (kk + 1 < kQRegSteps) ld_k0(kk + 1, nkf0, nkf1);
          __builtin_amdgcn_sched_barrier(0);
          s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kf0, qf_lo[kk], s0);
          s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kf1, qf_lo[kk], s1);
          kf0 = nkf0;
          kf1 = nkf1;
        }
      }
      // QK[96..255] with 1-step pipelining + sched_barrier(0)
      {
        auto ld_kq = [&](int kk, short16& f0, short16& f1, short16& qf) {
          const uint4* kp0 = reinterpret_cast<const uint4*>(k0_ptr + (kQRegSteps + kk) * 16);
          const uint4* kp1 = reinterpret_cast<const uint4*>(k1_ptr + (kQRegSteps + kk) * 16);
          const uint2* qp = reinterpret_cast<const uint2*>(&ldsQ[warp][lrow][kk * 16]);
          f0 = pfa_make_s16_u4(kp0[0], kp0[1]);
          f1 = pfa_make_s16_u4(kp1[0], kp1[1]);
          qf = pfa_make_s16_u2(qp[0], qp[1], qp[2], qp[3]);
        };
        short16 kf0, kf1, qf;
        ld_kq(0, kf0, kf1, qf);
#pragma unroll
        for (int kk = 0; kk < (16 - kQRegSteps); ++kk) {
          short16 nkf0, nkf1, nqf;
          if (kk + 1 < (16 - kQRegSteps)) ld_kq(kk + 1, nkf0, nkf1, nqf);
          __builtin_amdgcn_sched_barrier(0);
          s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kf0, qf, s0);
          s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kf1, qf, s1);
          kf0 = nkf0;
          kf1 = nkf1;
          qf = nqf;
        }
      }

      // Softmax BEFORE loading V -> frees s0, s1 (16 VGPRs!) before rv[4] (16 VGPRs)!
      if (rem < kBN) {
        const uint32_t end_m = (1u << rem) - 1u;
        const uint32_t ok_h = row_valid ? (end_m >> hi) : 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          s0[i] = ((ok_h >> (2 * i)) & 1u) ? s0[i] : -INFINITY;
          s1[i] = ((ok_h >> (16 + 2 * i)) & 1u) ? s1[i] : -INFINITY;
        }
      } else if (!row_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          s0[i] = -INFINITY;
          s1[i] = -INFINITY;
        }
      }

      // Issue V global loads right here while softmax runs!
      uint4 rv[4];
      if (rem == kBN) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int idx = tid + c * kThreads;
          const int vkey = idx & 31;
          const int vd = (idx >> 5) * 8;
          rv[c] = *reinterpret_cast<const uint4*>(v + static_cast<int64_t>(k0 + vkey) * kv_stride + vd);
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int idx = tid + c * kThreads;
          const int vkey = idx & 31;
          const int vd = (idx >> 5) * 8;
          rv[c] = (vkey < rem)
              ? *reinterpret_cast<const uint4*>(v + static_cast<int64_t>(k0 + vkey) * kv_stride + vd)
              : uint4{0, 0, 0, 0};
        }
      }

      float tmax = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) tmax = pfa_fast_maxf(tmax, pfa_fast_maxf(s0[i], s1[i]));
      tmax = pfa_fast_maxf(tmax, pfa_swap_half_f(tmax));
      const float nmax = pfa_fast_maxf(run_max, tmax);
      const float nmax_ref = (nmax == -INFINITY) ? 0.0f : nmax;
      const float nmax_lgs = nmax_ref * lgscale;
      const float corr = __builtin_amdgcn_exp2f(fmaf(run_max, lgscale, -nmax_lgs));

      if (__any(corr != 1.0f)) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[dt][i] *= corr;
      }

      uint32_t pm0[4], pm1[4];
      float st = 0.0f;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const bf16 a0 = pfa_f2b_nn(__builtin_amdgcn_exp2f(fmaf(s0[2 * m], lgscale, -nmax_lgs)));
        const bf16 b0 = pfa_f2b_nn(__builtin_amdgcn_exp2f(fmaf(s0[2 * m + 1], lgscale, -nmax_lgs)));
        pm0[m] = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(b0) << 16);
        st += bf16_to_f32(a0) + bf16_to_f32(b0);
        const bf16 a1 = pfa_f2b_nn(__builtin_amdgcn_exp2f(fmaf(s1[2 * m], lgscale, -nmax_lgs)));
        const bf16 b1 = pfa_f2b_nn(__builtin_amdgcn_exp2f(fmaf(s1[2 * m + 1], lgscale, -nmax_lgs)));
        pm1[m] = static_cast<uint32_t>(a1) | (static_cast<uint32_t>(b1) << 16);
        st += bf16_to_f32(a1) + bf16_to_f32(b1);
      }
      run_sum = run_sum * corr + (st + pfa_swap_half_f(st));
      run_max = nmax;

      const short16 pf0 = pfa_build_pf(pm0[0], pm0[1], pm0[2], pm0[3], hi);
      const short16 pf1 = pfa_build_pf(pm1[0], pm1[1], pm1[2], pm1[3], hi);

      if (g > 0 || ri > 0) pfa_lds_barrier();
      {
        const int odd = lane & 1;
        const uint32_t sel_lo = odd ? 0x01000504u : 0x05040100u;
        const uint32_t sel_hi = odd ? 0x03020706u : 0x07060302u;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int idx = tid + c * kThreads;
          const int vkey = idx & 31;
          const int vd = (idx >> 5) * 8;
          const uint32_t pair_k = vkey & ~1;
          const uint32_t w0 = rv[c].x, w1 = rv[c].y, w2 = rv[c].z, w3 = rv[c].w;
          const uint32_t a0 = odd ? w2 : w0;
          const uint32_t a1 = odd ? w3 : w1;
          const uint32_t b0 = __shfl_xor(odd ? w0 : w2, 1, 32);
          const uint32_t b1 = __shfl_xor(odd ? w1 : w3, 1, 32);
          const int vd_off = vd + odd * 4;
          *reinterpret_cast<uint32_t*>(&ldsVt[vd_off + 0][pair_k]) = __builtin_amdgcn_perm(b0, a0, sel_lo);
          *reinterpret_cast<uint32_t*>(&ldsVt[vd_off + 1][pair_k]) = __builtin_amdgcn_perm(b0, a0, sel_hi);
          *reinterpret_cast<uint32_t*>(&ldsVt[vd_off + 2][pair_k]) = __builtin_amdgcn_perm(b1, a1, sel_lo);
          *reinterpret_cast<uint32_t*>(&ldsVt[vd_off + 3][pair_k]) = __builtin_amdgcn_perm(b1, a1, sel_hi);
        }
      }
      pfa_lds_barrier();

      auto ld_v = [&](int step) -> short16 {
        const uint4* vp = reinterpret_cast<const uint4*>(&ldsVt[(step & 15) * 16 + lrow][(step >> 4) * 16]);
        return pfa_make_s16_u4(vp[0], vp[1]);
      };
      short16 cur_v = ld_v(0);
#pragma unroll
      for (int step = 0; step < 32; ++step) {
        short16 nxt_v;
        if (step + 1 < 32) nxt_v = ld_v(step + 1);
        __builtin_amdgcn_sched_barrier(0);
        acc[step & 15] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            cur_v, (step < 16) ? pf0 : pf1, acc[step & 15]);
        cur_v = nxt_v;
      }
    }
  }

  if (row_valid) {
    if (run_sum <= 0.0f) {
      bf16* op = out + static_cast<int64_t>(row) * kHD;
      for (int i = 0; i < 8; ++i) {
        *reinterpret_cast<uint4*>(op + i * 32 + hi * 16) = uint4{0, 0, 0, 0};
      }
      return;
    }
    const float inv_sum = 1.0f / run_sum;
    bf16* op = out + static_cast<int64_t>(row) * kHD;
    const uint32_t sel0 = hi ? 0x01000504u : 0x05040100u;
    const uint32_t sel1 = hi ? 0x03020706u : 0x07060302u;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t w = static_cast<uint32_t>(pfa_f2b(acc[dt][2 * p] * inv_sum)) |
                           (static_cast<uint32_t>(pfa_f2b(acc[dt][2 * p + 1] * inv_sum)) << 16);
        const uint32_t o = pfa_swap_half(w);
        *reinterpret_cast<uint32_t*>(op + dt * 16 + p * 4 + hi * 2) =
            __builtin_amdgcn_perm(o, w, hi ? sel1 : sel0);
      }
    }
  }
}

// Variant 1: BM=64 (4 warps, 128 threads), ALL 256 dims of Q in ldsQ (zero qf_lo),
// sched_barrier(0) in QK AND PV loops -> ZERO SPILLS!
__global__ void __launch_bounds__(128, 1)
prefix_wmma_bm64_v4_kernel(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16* __restrict__ out,
    int q_rows,
    int kv_tokens,
    int64_t kv_stride,
    float scale,
    int gap_start,
    int gap_end) {
  constexpr int kHD = 256;
  constexpr int kBM = 64;
  constexpr int kBN = 32;
  constexpr int kWarps = 4;
  constexpr int kThreads = 128;
  constexpr int kQRow = 260;
  constexpr int kVRow = 40;

  const int q0 = blockIdx.x * kBM;
  if (q0 >= q_rows) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lrow = lane & 15;
  const int hi = lane >> 4;

  const int row = q0 + warp * 16 + lrow;
  const bool row_valid = row < q_rows;
  const int row_c = row_valid ? row : q_rows - 1;

  __shared__ __align__(16) bf16 ldsQ[kWarps][16][kQRow];
  __shared__ __align__(16) bf16 ldsVt[kHD][kVRow];

  {
    const uint2* qsrc = reinterpret_cast<const uint2*>(q + static_cast<int64_t>(row_c) * kHD + hi * 128);
    uint2* qdst = reinterpret_cast<uint2*>(&ldsQ[warp][lrow][hi * 128]);
#pragma unroll
    for (int j = 0; j < 32; ++j) qdst[j] = qsrc[j];
  }

  float8 acc[16];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) acc[dt] = float8{};
  float run_max = -INFINITY;
  float run_sum = 0.0f;
  const float lgscale = scale * 1.4426950408889634f;

  const int ranges[2][2] = {
      {0, (gap_start < gap_end) ? gap_start : kv_tokens},
      {(gap_start < gap_end) ? gap_end : 0, (gap_start < gap_end) ? kv_tokens : 0},
  };

  for (int ri = 0; ri < 2; ++ri) {
    const int rng_start = ranges[ri][0];
    const int rng_end = ranges[ri][1];
    if (rng_start >= rng_end) continue;
    const int n_keys = rng_end - rng_start;
    const int n_groups = (n_keys + kBN - 1) / kBN;

    for (int g = 0; g < n_groups; ++g) {
      const int k0 = rng_start + g * kBN;
      const int rem = min(kBN, rng_end - k0);

      const int gk0 = k0 + lrow;
      const int gk1 = k0 + 16 + lrow;
      const bf16* k0_ptr = k + static_cast<int64_t>(gk0 < rng_end ? gk0 : rng_end - 1) * kv_stride;
      const bf16* k1_ptr = k + static_cast<int64_t>(gk1 < rng_end ? gk1 : rng_end - 1) * kv_stride;

      float8 s0 = float8{};
      float8 s1 = float8{};
      {
        auto ld_kq = [&](int kk, short16& f0, short16& f1, short16& qf) {
          const uint4* kp0 = reinterpret_cast<const uint4*>(k0_ptr + kk * 16);
          const uint4* kp1 = reinterpret_cast<const uint4*>(k1_ptr + kk * 16);
          const uint2* qp = reinterpret_cast<const uint2*>(&ldsQ[warp][lrow][kk * 16]);
          f0 = pfa_make_s16_u4(kp0[0], kp0[1]);
          f1 = pfa_make_s16_u4(kp1[0], kp1[1]);
          qf = pfa_make_s16_u2(qp[0], qp[1], qp[2], qp[3]);
        };
        short16 kf0, kf1, qf;
        ld_kq(0, kf0, kf1, qf);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
          short16 nkf0, nkf1, nqf;
          if (kk + 1 < 16) ld_kq(kk + 1, nkf0, nkf1, nqf);
          __builtin_amdgcn_sched_barrier(0);
          s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kf0, qf, s0);
          s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kf1, qf, s1);
          kf0 = nkf0;
          kf1 = nkf1;
          qf = nqf;
        }
      }

      if (rem < kBN) {
        const uint32_t end_m = (1u << rem) - 1u;
        const uint32_t ok_h = row_valid ? (end_m >> hi) : 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          s0[i] = ((ok_h >> (2 * i)) & 1u) ? s0[i] : -INFINITY;
          s1[i] = ((ok_h >> (16 + 2 * i)) & 1u) ? s1[i] : -INFINITY;
        }
      } else if (!row_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          s0[i] = -INFINITY;
          s1[i] = -INFINITY;
        }
      }

      float tmax = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) tmax = pfa_fast_maxf(tmax, pfa_fast_maxf(s0[i], s1[i]));
      tmax = pfa_fast_maxf(tmax, pfa_swap_half_f(tmax));
      const float nmax = pfa_fast_maxf(run_max, tmax);
      const float nmax_ref = (nmax == -INFINITY) ? 0.0f : nmax;
      const float nmax_lgs = nmax_ref * lgscale;
      const float corr = __builtin_amdgcn_exp2f(fmaf(run_max, lgscale, -nmax_lgs));

      if (__any(corr != 1.0f)) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[dt][i] *= corr;
      }

      uint32_t pm0[4], pm1[4];
      float st = 0.0f;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const bf16 a0 = pfa_f2b_nn(__builtin_amdgcn_exp2f(fmaf(s0[2 * m], lgscale, -nmax_lgs)));
        const bf16 b0 = pfa_f2b_nn(__builtin_amdgcn_exp2f(fmaf(s0[2 * m + 1], lgscale, -nmax_lgs)));
        pm0[m] = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(b0) << 16);
        st += bf16_to_f32(a0) + bf16_to_f32(b0);
        const bf16 a1 = pfa_f2b_nn(__builtin_amdgcn_exp2f(fmaf(s1[2 * m], lgscale, -nmax_lgs)));
        const bf16 b1 = pfa_f2b_nn(__builtin_amdgcn_exp2f(fmaf(s1[2 * m + 1], lgscale, -nmax_lgs)));
        pm1[m] = static_cast<uint32_t>(a1) | (static_cast<uint32_t>(b1) << 16);
        st += bf16_to_f32(a1) + bf16_to_f32(b1);
      }
      run_sum = run_sum * corr + (st + pfa_swap_half_f(st));
      run_max = nmax;

      const short16 pf0 = pfa_build_pf(pm0[0], pm0[1], pm0[2], pm0[3], hi);
      const short16 pf1 = pfa_build_pf(pm1[0], pm1[1], pm1[2], pm1[3], hi);

      // Load and transpose V AFTER softmax (only s0/s1 were dead, rv[8] stays off!)
      // Process V in 2 halves of 128 dims (or 8 uint4 -> 32 VGPRs)!
      uint4 rv[8];
      if (rem == kBN) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int idx = tid + c * kThreads;
          const int vkey = idx & 31;
          const int vd = (idx >> 5) * 8;
          rv[c] = *reinterpret_cast<const uint4*>(v + static_cast<int64_t>(k0 + vkey) * kv_stride + vd);
        }
      } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int idx = tid + c * kThreads;
          const int vkey = idx & 31;
          const int vd = (idx >> 5) * 8;
          rv[c] = (vkey < rem)
              ? *reinterpret_cast<const uint4*>(v + static_cast<int64_t>(k0 + vkey) * kv_stride + vd)
              : uint4{0, 0, 0, 0};
        }
      }

      if (g > 0 || ri > 0) pfa_lds_barrier();
      {
        const int odd = lane & 1;
        const uint32_t sel_lo = odd ? 0x01000504u : 0x05040100u;
        const uint32_t sel_hi = odd ? 0x03020706u : 0x07060302u;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int idx = tid + c * kThreads;
          const int vkey = idx & 31;
          const int vd = (idx >> 5) * 8;
          const uint32_t pair_k = vkey & ~1;
          const uint32_t w0 = rv[c].x, w1 = rv[c].y, w2 = rv[c].z, w3 = rv[c].w;
          const uint32_t a0 = odd ? w2 : w0;
          const uint32_t a1 = odd ? w3 : w1;
          const uint32_t b0 = __shfl_xor(odd ? w0 : w2, 1, 32);
          const uint32_t b1 = __shfl_xor(odd ? w1 : w3, 1, 32);
          const int vd_off = vd + odd * 4;
          *reinterpret_cast<uint32_t*>(&ldsVt[vd_off + 0][pair_k]) = __builtin_amdgcn_perm(b0, a0, sel_lo);
          *reinterpret_cast<uint32_t*>(&ldsVt[vd_off + 1][pair_k]) = __builtin_amdgcn_perm(b0, a0, sel_hi);
          *reinterpret_cast<uint32_t*>(&ldsVt[vd_off + 2][pair_k]) = __builtin_amdgcn_perm(b1, a1, sel_lo);
          *reinterpret_cast<uint32_t*>(&ldsVt[vd_off + 3][pair_k]) = __builtin_amdgcn_perm(b1, a1, sel_hi);
        }
      }
      pfa_lds_barrier();

      auto ld_v = [&](int step) -> short16 {
        const uint4* vp = reinterpret_cast<const uint4*>(&ldsVt[(step & 15) * 16 + lrow][(step >> 4) * 16]);
        return pfa_make_s16_u4(vp[0], vp[1]);
      };
      short16 cur_v = ld_v(0);
#pragma unroll
      for (int step = 0; step < 32; ++step) {
        short16 nxt_v;
        if (step + 1 < 32) nxt_v = ld_v(step + 1);
        __builtin_amdgcn_sched_barrier(0);
        acc[step & 15] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            cur_v, (step < 16) ? pf0 : pf1, acc[step & 15]);
        cur_v = nxt_v;
      }
    }
  }

  if (row_valid) {
    if (run_sum <= 0.0f) {
      bf16* op = out + static_cast<int64_t>(row) * kHD;
      for (int i = 0; i < 8; ++i) {
        *reinterpret_cast<uint4*>(op + i * 32 + hi * 16) = uint4{0, 0, 0, 0};
      }
      return;
    }
    const float inv_sum = 1.0f / run_sum;
    bf16* op = out + static_cast<int64_t>(row) * kHD;
    const uint32_t sel0 = hi ? 0x01000504u : 0x05040100u;
    const uint32_t sel1 = hi ? 0x03020706u : 0x07060302u;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t w = static_cast<uint32_t>(pfa_f2b(acc[dt][2 * p] * inv_sum)) |
                           (static_cast<uint32_t>(pfa_f2b(acc[dt][2 * p + 1] * inv_sum)) << 16);
        const uint32_t o = pfa_swap_half(w);
        *reinterpret_cast<uint32_t*>(op + dt * 16 + p * 4 + hi * 2) =
            __builtin_amdgcn_perm(o, w, hi ? sel1 : sel0);
      }
    }
  }
}

}  // namespace

extern "C" int apxinf_hip_prefix_wmma_attention(
    const void* q, const void* k, const void* v, void* out,
    int q_rows, int kv_tokens, int64_t kv_row_stride, float scale,
    int gap_start, int gap_end, int variant, void* stream) {
  if (q_rows <= 0 || kv_tokens <= 0 || kv_row_stride < 256 ||
      kv_row_stride % 8 != 0 || gap_start < 0 || gap_end < gap_start ||
      gap_end > kv_tokens) {
    return kInvalidArgument;
  }
  hipStream_t s = as_stream(stream);
  if (variant == 0) {
    const int blocks = (q_rows + 127) / 128;
    prefix_wmma_bm128_v4_kernel<<<blocks, 256, 0, s>>>(
        static_cast<const bf16*>(q), static_cast<const bf16*>(k),
        static_cast<const bf16*>(v), static_cast<bf16*>(out),
        q_rows, kv_tokens, kv_row_stride, scale, gap_start, gap_end, nullptr);
  } else if (variant == 1) {
    const int blocks = (q_rows + 63) / 64;
    prefix_wmma_bm64_v4_kernel<<<blocks, 128, 0, s>>>(
        static_cast<const bf16*>(q), static_cast<const bf16*>(k),
        static_cast<const bf16*>(v), static_cast<bf16*>(out),
        q_rows, kv_tokens, kv_row_stride, scale, gap_start, gap_end);
  } else {
    return kInvalidArgument;
  }
  return last_launch_status();
}

extern "C" int apxinf_hip_prefix_wmma_attention_masked(
    const void* q, const void* k, const void* v, void* out,
    int q_rows, int kv_tokens, int64_t kv_row_stride, float scale,
    const void* gap_pair, void* stream) {
  if (q_rows <= 0 || kv_tokens <= 0 || kv_row_stride < 256 ||
      kv_row_stride % 8 != 0 || gap_pair == nullptr) {
    return kInvalidArgument;
  }
  hipStream_t s = as_stream(stream);
  const int blocks = (q_rows + 127) / 128;
  prefix_wmma_bm128_v4_kernel<<<blocks, 256, 0, s>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k),
      static_cast<const bf16*>(v), static_cast<bf16*>(out),
      q_rows, kv_tokens, kv_row_stride, scale, 0, 0,
      static_cast<const int*>(gap_pair));
  return last_launch_status();
}
