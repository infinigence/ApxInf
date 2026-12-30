// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace short_fc2 {

// Each persistent CTA cycles through three complete K=512 problems. Each
// stage has a private accumulator, so the store warps can trail the MMA warp.
constexpr int stages = 3;
struct alignas(1024) Stage {
  unsigned char a[32768], b[32768], as[4096], bs[4096];
};
struct Shared {
  Stage data[stages];
  unsigned long long loaded[stages], done[stages], free[stages];
  unsigned base;
};

__device__ __forceinline__ unsigned sm(const void* p) {
  return __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void init(void* p, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :: "r"(sm(p)), "r"(n) : "memory");
}

__device__ __forceinline__ void wait(void* p, int phase) {
  asm volatile("{ .reg .pred ready;\n"
               "Lwait: mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;\n"
               "@!ready bra Lwait; }"
               :: "r"(sm(p)), "r"(phase) : "memory");
}

__device__ __forceinline__ void load(unsigned dest, const CUtensorMap* map,
                                     int x, int y, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2,%3}], [%4];"
               :: "r"(dest), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}

__device__ __forceinline__ void scales(unsigned dest, const unsigned char* src,
                                       unsigned bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
               "[%0], [%1], 4096, [%2];"
               :: "r"(dest), "l"(src), "r"(bar) : "memory");
}

__device__ __forceinline__ void issue(Stage& t, unsigned acc, unsigned bar) {
  // The 512-column allocation starts at zero. Columns [0,384) hold
  // accumulators, [384,416) and [416,448) hold the two UE4M3 scale tiles.
  // Each K64 step consumes a contiguous 512-byte scale block per operand.
  constexpr unsigned long long version = 1ull << 46;
  constexpr auto sf_desc = version | (8ull << 32) | (16ull << 16);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const auto da = sf_desc + (sm(t.as) >> 4) + 32 * i;
    const auto db = sf_desc + (sm(t.bs) >> 4) + 32 * i;
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                 :: "r"(384 + 4 * i), "l"(da));
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                 :: "r"(416 + 4 * i), "l"(db));
  }
  // K-major E2M1 operands, 128-byte swizzle, strides in 16-byte units.
  constexpr auto desc = version | (2ull << 61) | (64ull << 32) | (1ull << 16);
  constexpr unsigned mma = (8u << 24) | (16u << 17) | (1u << 10) | (1u << 7);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int offset = (i / 4) * 1024 + (i % 4) * 2;
    const auto da = desc + (sm(t.a) >> 4) + offset;
    const auto db = desc + (sm(t.b) >> 4) + offset;
    asm volatile("{ .reg .pred accumulate; setp.ne.b32 accumulate,%6,0; "
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
                 "[%0], %1, %2, %3, [%4], [%5], accumulate; }"
                 :: "r"(acc), "l"(da), "l"(db), "r"(mma), "r"(384 + 4 * i),
                    "r"(416 + 4 * i), "r"(i));
  }
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(bar) : "memory");
}

template<bool Long>
__device__ __forceinline__ void store(unsigned src, __half* dst, float scale,
                                      int row, uint4* temp) {
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int j = 0; j < 128; j += 32) {
    float r[32];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
                   "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
                   "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
                   "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
                   "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
                   "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
                   "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
                   "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
                 : "r"(src + j));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (Long || dst) {
      // Exactly one writer per expanded route/channel. Retain the original
      // atomic add to +0 locally, including its treatment of negative zero.
#pragma unroll
      for (int v = 0; v < 32; v += 8) {
        unsigned words[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = v + 2 * k;
          __half2 h = __floats2half2_rn(__fmul_rn(scale, r[i]), __fmul_rn(scale, r[i+1]));
          h = __hadd2_rn(h, __float2half2_rn(0.f));
          words[k] = __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
        }
        uint4 packed = make_uint4(words[0], words[1], words[2], words[3]);
        if constexpr (Long) {
          temp[lane * 16 + (((j + v) / 8) ^ (lane & 7))] = packed;
        } else {
          *reinterpret_cast<uint4*>(dst + j + v) = packed;
        }
      }
    }
  }
  if constexpr (Long) {
    // The MMA completion barrier retires this stage's A operand. Each
    // warp reuses 8 KiB for its 32 rows, swizzled in 16-byte units.
    // Two half-warps now write two contiguous 256-byte row segments.
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
      const int r = i + lane / 16;
      const int target = __shfl_sync(0xffffffffu, row, r);
      const int col = lane & 15;
      if (target >= 0) {
        reinterpret_cast<uint4*>(dst)[size_t(target) * 256 + col] =
            temp[r * 16 + (col ^ (r & 7))];
      }
    }
    // Order the generic shared accesses before releasing A back to TMA.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
}

template<bool Long>
__global__ void project(const __grid_constant__ CUtensorMap a,
                        const __grid_constant__ CUtensorMap b,
                        const unsigned char* as, const unsigned char* bs,
                        __half* out, const float* alpha, const float* down,
                        const int* groups, const int* limits, const int* perm,
                        const int* nt, const float* weights) {
  extern __shared__ __align__(1024) unsigned char buf[];
  auto& s = *reinterpret_cast<Shared*>(buf);
  const int tid = threadIdx.x, warp = tid / 32;
  const int tiles = *nt * 16;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < stages; ++i) {
      init(s.loaded + i, 1);
      init(s.done + i, 1);
      init(s.free + i, 4);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
                 :: "r"(sm(&s.base)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  int stage = 0, phase = 0;
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int g = tile / 16, c = tile % 16;
    Stage& t = s.data[stage];
    if (warp == 4) {
      if (tid == 128) {
        const int w = groups[g] * 16 + c;
        const int stripes = Long ? 8 : (limits[g] - 128 * g + 15) / 16;
        if (tile >= gridDim.x * stages) wait(s.free + stage, phase ^ 1);
        const unsigned bar = sm(s.loaded + stage);
        // Both scale blocks and the full weight tile are always consumed.
        // Unmapped rows after the last stripe have no output or reduction
        // dependency. Each live row reads both 128-byte halves of K.
        const int bytes = sizeof(t.b) + sizeof(t.as) + sizeof(t.bs) + stripes * 4096;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(bar), "r"(bytes) : "memory");
        load(sm(t.b), &b, 0, 128 * w, bar);
        load(sm(t.b) + 16384, &b, 128, 128 * w, bar);
        scales(sm(t.bs), bs + 4096 * w, bar);
        // Long FC1 reserves complete 128-row padded tiles. Read each
        // half in one transaction. Padding never has a live permutation.
        for (int j = 0; j < (Long ? 1 : stripes); ++j) {
          load(sm(t.a) + 2048 * j, &a, 0, 128 * g + 16 * j, bar);
          load(sm(t.a) + 16384 + 2048 * j, &a, 128, 128 * g + 16 * j, bar);
        }
        scales(sm(t.as), as + size_t(4096) * g, bar);
      }
    } else if (warp == 5) {
      if (tid == 160) {
        wait(s.loaded + stage, phase);
        asm volatile("tcgen05.fence::after_thread_sync;");
        issue(t, stage * 128, sm(s.done + stage));
      }
    } else {
      const int row = perm[g * 128 + tid];
      const int e = groups[g];
      const float scale = row >= 0 ? __fmul_rn(__fmul_rn(alpha[e], weights[row]), down[e]) : 0.f;
      const int count = limits[g] - 128 * g;
      wait(s.done + stage, phase);
      asm volatile("tcgen05.fence::after_thread_sync;");
      if (warp * 32 < count) {
        __half* dst = Long ? out + c * 128
                           : (row >= 0 ? out + row * 2048 + c * 128 : nullptr);
        store<Long>(stage * 128 + (warp << 21), dst, scale, row,
                    reinterpret_cast<uint4*>(t.a) + 512 * warp);
      }
      asm volatile("tcgen05.fence::before_thread_sync;");
      __syncwarp();
      if (tid % 32 == 0) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                     :: "r"(sm(s.free + stage)) : "memory");
      }
    }
    if (++stage == stages) {
      stage = 0;
      phase ^= 1;
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(s.base));
  }
}

inline CUresult map(CUtensorMap* desc, const void* ptr, int rows, unsigned height) {
  cuuint64_t shape[] = {256, static_cast<cuuint64_t>(rows)}, stride[] = {256};
  cuuint32_t box[] = {128, height}, step[] = {1, 1};
  return cuTensorMapEncodeTiled(desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
      const_cast<void*>(ptr), shape, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
}  // namespace short_fc2

extern "C" int apxinf_moe_short_fc2_sm110a(
    const void* a, const void* b, const void* as, const void* bs, void* out,
    const float* alpha, const float* down, const int* groups, const int* limits,
    const int* perm, const int* nt, const float* weights, int padded, int sms,
    cudaStream_t stream) {
  CUtensorMap ma, mb;
  if (short_fc2::map(&ma, a, padded, 16) != CUDA_SUCCESS ||
      short_fc2::map(&mb, b, 256 * 2048, 128) != CUDA_SUCCESS) return -1;
  constexpr int bytes = sizeof(short_fc2::Shared);
  if (cudaFuncSetAttribute(short_fc2::project<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           bytes) != cudaSuccess) return -2;
  short_fc2::project<false><<<sms, 192, bytes, stream>>>(
      ma, mb, static_cast<const unsigned char*>(as), static_cast<const unsigned char*>(bs),
      static_cast<__half*>(out), alpha, down, groups, limits, perm, nt, weights);
  return 0;
}

// Parallel routing omits invalid expert IDs. Their expanded rows must still
// contribute +0 to the ordered reduction, including on graph replay.
namespace short_fc2 {
__global__ void zero_invalid(const int* ids, int routes, __half* out) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < routes && static_cast<unsigned>(ids[r]) >= 256u) {
    for (int c = 0; c < 256; ++c) {
      reinterpret_cast<uint4*>(out)[size_t(r) * 256 + c] = make_uint4(0, 0, 0, 0);
    }
  }
}
}  // namespace short_fc2

extern "C" int apxinf_moe_long_fc2_sm110a(
    const int* ids, int routes, const void* a, const void* b, const void* as, const void* bs,
    void* out, const float* alpha, const float* down, const int* groups, const int* limits,
    const int* perm, const int* nt, const float* weights, int padded, int sms,
    cudaStream_t stream) {
  CUtensorMap ma, mb;
  if (short_fc2::map(&ma, a, padded, 128) != CUDA_SUCCESS ||
      short_fc2::map(&mb, b, 256 * 2048, 128) != CUDA_SUCCESS) return -1;
  constexpr int bytes = sizeof(short_fc2::Shared);
  if (cudaFuncSetAttribute(short_fc2::project<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           bytes) != cudaSuccess) return -2;
  short_fc2::zero_invalid<<<(routes + 255) / 256, 256, 0, stream>>>(
      ids, routes, static_cast<__half*>(out));
  short_fc2::project<true><<<sms, 192, bytes, stream>>>(
      ma, mb, static_cast<const unsigned char*>(as), static_cast<const unsigned char*>(bs),
      static_cast<__half*>(out), alpha, down, groups, limits, perm, nt, weights);
  return 0;
}
