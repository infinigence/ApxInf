// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace slot_fc2 {
using Q = unsigned long long;
__device__ __forceinline__ unsigned addr(const void* p) { return __cvta_generic_to_shared(p); }
__device__ __forceinline__ Q desc(const void* p, int step) {
  return (addr(p) >> 4) | (8ull << 16) | (Q(step) << 32) | (1ull << 46);
}
// A stage holds one complete 128 x 512 NVFP4 weight tile and its scales.
// The two 128-byte TMA boxes occupy consecutive swizzled 16 KiB regions.
struct Stage {
  uint4 w[2048], sf[256];
};
struct Shared {
  Stage ring[4];
  uint4 x[8][128];
  unsigned xs[8][1024];
  Q full[4], empty[4];
  unsigned tm;
};
__device__ __forceinline__ void wait(Q* bar, unsigned phase) {
  unsigned ready;
  do {
    asm volatile(
        "{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.b32 %0,1,0,p;}"
        : "=r"(ready)
        : "r"(addr(bar)), "r"(phase)
        : "memory");
  } while (!ready);
}
// Each CTA owns 128 output channels across all eight experts. The fused
// router emits one live row per distinct expert, in increasing expert order.
// Its permutation maps that row back to the original top-k slot.
__global__ void kernel(const uint4* x, const unsigned* xs, const __grid_constant__ CUtensorMap map,
                       const uint4* ws, half* out, const float* alpha, const float* down,
                       const int* group, const int* perm, const int* ids, const float* prob) {
  extern __shared__ __align__(1024) unsigned char raw[];
  auto& b = *reinterpret_cast<Shared*>(raw);
  int t = threadIdx.x, c = blockIdx.x;
  if (t < 32) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;" ::"r"(addr(&b.tm))
        : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (t == 128) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(addr(b.full + i)) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(addr(b.empty + i)) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  // The fifth warp streams two rounds of the ring. Each MMA commit
  // releases one stage, independently of the final ordered reduction.
  if (t >= 128) {
    if (t == 128) {
#pragma unroll
      for (int g = 0; g < 8; g++) {
        int z = g & 3, r = group[g] * 16 + c;
        if (g >= 4) wait(b.empty + z, 0);
        unsigned f = addr(b.full + z);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 36864;" ::"r"(f)
                     : "memory");
#pragma unroll
        for (int k = 0; k < 2; k++) {
          asm volatile(
              "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, "
              "{%2,%3}], [%4];" ::"r"(addr(b.ring[z].w + k * 1024)),
              "l"(&map), "r"(k * 128), "r"(r * 128), "r"(f)
              : "memory");
        }
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 4096, "
            "[%2];" ::"r"(addr(b.ring[z].sf)),
            "l"(ws + r * 256), "r"(f)
            : "memory");
      }
    }
    return;
  }
  unsigned base = b.tm;
  // Row zero is the only live row in each padded FC1 tile. Expand it to
  // the K-major N=8 operand and place the four scale bytes per K64 step
  // at the start of the corresponding 512-byte scale block.
  uint4 a = x[(t / 16) * 2048 + (t & 15)];
  unsigned sf = t < 64 ? xs[t * 128] : 0;
#pragma unroll
  for (int g = 0; g < 8; g++) {
    b.x[g][t] = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < 8; j++) b.xs[g][j * 128 + t] = 0;
  }
  asm volatile("bar.sync 1,128;" ::: "memory");
  b.x[t / 16][(t & 15) * 8] = a;
  if (t < 64) b.xs[t / 8][(t & 7) * 128] = sf;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1,128;" ::: "memory");
  float scale[8];
#pragma unroll
  for (int i = 0; i < 8; i++) scale[i] = __fmul_rn(__fmul_rn(alpha[ids[i]], prob[i]), down[ids[i]]);
  if (t == 0) {
#pragma unroll 1
    for (int g = 0; g < 8; g++) {
      int z = g & 3;
      auto& buf = b.ring[z];
      // TMEM [0,64) holds eight N=8 accumulators by slot. The upper
      // 64 columns hold the two K=512 scale operands.
      unsigned dst = base + 8 * perm[g * 128];
      wait(b.full + z, g / 4);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
      for (int j = 0; j < 8; j++) {
        unsigned sa = base + 64 + j * 4, sb = base + 96 + j * 4;
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(sa),
                     "l"(desc(buf.sf + j * 32, 8))
                     : "memory");
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(sb),
                     "l"(desc(b.xs[g] + j * 128, 8))
                     : "memory");
        constexpr unsigned inst = (8u << 24) | (1u << 17) | (1u << 7) | (1u << 10);
        Q wd = (addr(buf.w + 1024 * (j / 4) + 2 * (j % 4)) >> 4) | (1ull << 16) | (64ull << 32) |
               (1ull << 46) | (2ull << 61);
        asm volatile(
            "{.reg .pred p; setp.ne.b32 p, %6, 0; "
            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], "
            "[%5], p;}" ::"r"(dst),
            "l"(wd), "l"(desc(b.x[g] + 16 * j, 16)), "r"(inst), "r"(sa), "r"(sb), "r"(j)
            : "memory");
      }
      asm volatile(
          "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(
              addr(b.empty + z))
          : "memory");
    }
  }
  asm volatile("bar.sync 1,128;" ::: "memory");
  // Issuing the last tile requires the first use of stage 3 to have
  // completed. Its second completion covers all preceding MMA work.
  wait(b.empty + 3, 1);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  float v[8], sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=f"(v[i])
                 : "r"(base + 8 * i + ((t / 32) << 21))
                 : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("bar.sync 1,128;" ::: "memory");
  if (t < 32)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128;" ::"r"(base) : "memory");
#pragma unroll
  for (int i = 0; i < 8; i++) {
    // Match the FP16 scatter into a zeroed row, including signed zero,
    // before the ordered FP32 sum.
    half h = __hadd_rn(__float2half_rn(__fmul_rn(v[i], scale[i])), __float2half_rn(0.f));
    asm volatile("add.rn.f32 %0,%1,%2;" : "=f"(sum) : "f"(sum), "f"(__half2float(h)));
  }
  out[c * 128 + t] = __float2half_rn(sum);
}
}  // namespace slot_fc2

extern "C" int apxinf_moe_decode_fc2_sm110a(const void* x, const void* xs, const void* w,
                                            const void* ws, void* out, const float* alpha,
                                            const float* down, const int* groups, const int* perm,
                                            const int* ids, const float* prob,
                                            cudaStream_t stream) {
  CUtensorMap map{};
  cuuint64_t dim[] = {256, 256 * 2048}, stride[] = {256};
  cuuint32_t box[] = {128, 128}, step[] = {1, 1};
  if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(w), dim,
                             stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return -1;
  constexpr int bytes = sizeof(slot_fc2::Shared);
  static_assert(bytes <= 193 * 1024);
  if (cudaFuncSetAttribute(slot_fc2::kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
      cudaSuccess)
    return -2;
  slot_fc2::kernel<<<16, 160, bytes, stream>>>(
      static_cast<const uint4*>(x), static_cast<const unsigned*>(xs), map,
      static_cast<const uint4*>(ws), static_cast<__half*>(out), alpha, down, groups, perm, ids,
      prob);
  return 0;
}
