// Copyright 2025 ApxInf contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Causal head_dim-128 BF16 prefill FMHA for SM110 (Thor), GQA, variable seq.
//
// It reads K/V straight out of the head-major KV cache, `[kv_heads, capacity,
// 128]` per layer, by giving the TMA descriptors the cache strides (token
// stride = head_dim, head stride = capacity * head_dim). No token-major gather
// copy is made, so the caller passes no gather scratch and the call allocates
// nothing: it is safe under CUDA graph capture.
//
// Launch shape: the stock two-Q-stage 1-CTA CUTLASS SM100 collective
// (TileShape 256x128x128 over two 128-row Q stages, two softmax warpgroups
// ping-ponging two O accumulators). tmem = 2*N + 2*D = 512 columns, smem
// (2*M + 3*N)*D*2 = 160 KiB. build.rs compiles this file with
// `-DAPXINF_EX2_APPROX=1 -DAPXINF_EX2_FTZ=1` (asm `ex2.approx.ftz`), which
// drops ptxas's subnormal guard around MUFU.EX2; it is exact in the normal
// range and is what keeps the softmax warps off the issue limit.
//
// FlashAttention / CUTLASS provenance and licences: kernels/cutlass/licenses.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// K and V alternate in one circular buffer of this many stages; read by the
// mainloop header at class scope.
#ifndef APXINF_FMHA_KV_STAGES
#define APXINF_FMHA_KV_STAGES 2
#endif

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cute/tensor.hpp"

// The upstream example guard recognizes SM100 and SM103. CUTLASS enables the
// same kernel path for SM101 and SM110, so alias those architecture markers
// only while parsing the kernel header.
#if (defined(CUTLASS_ARCH_MMA_SM101A_ENABLED) ||  \
     defined(CUTLASS_ARCH_MMA_SM110A_ENABLED)) && \
    !defined(CUTLASS_ARCH_MMA_SM100A_ENABLED)
#define APXINF_FMHA_UNDEF_SM100A 1
#define CUTLASS_ARCH_MMA_SM100A_ENABLED 1
#endif
#if (defined(CUTLASS_ARCH_MMA_SM101F_ENABLED) ||  \
     defined(CUTLASS_ARCH_MMA_SM110F_ENABLED)) && \
    !defined(CUTLASS_ARCH_MMA_SM100F_ENABLED)
#define APXINF_FMHA_UNDEF_SM100F 1
#define CUTLASS_ARCH_MMA_SM100F_ENABLED 1
#endif
#include "kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp"
#if defined(APXINF_FMHA_UNDEF_SM100A)
#undef CUTLASS_ARCH_MMA_SM100A_ENABLED
#undef APXINF_FMHA_UNDEF_SM100A
#endif
#if defined(APXINF_FMHA_UNDEF_SM100F)
#undef CUTLASS_ARCH_MMA_SM100F_ENABLED
#undef APXINF_FMHA_UNDEF_SM100F
#endif
#include "collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp"
#include "device/fmha.hpp"
#include "collective/sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp"
#include "collective/sm100_fmha_load_tma_warpspecialized.hpp"
#include "collective/fmha_fusion.hpp"

namespace apxinf_attention_d128_causal_sm110 {

using namespace cute;

using Element = cutlass::bfloat16_t;
using TileShape = Shape<_256, _128, _128>;
using ClusterShape = Shape<_1, _1, _1>;
using ThreadShape = Shape<_2, _1, _1>;  // two Q stages

// The EX2 flags configure the vendored mainloop without taking part in name
// mangling. A mask type local to this namespace keeps every instantiation here
// disjoint from other translation units (the d256 / generic sm100 FMHA) that
// include the same headers with different flags.
struct Mask : cutlass::fmha::collective::CausalMask<true> {};

using StrideQ = cute::tuple<int, _1, cute::tuple<cute::tuple<int, int>, int>>;
using StrideK = cute::tuple<int, _1, cute::tuple<cute::tuple<_0, int>, int>>;
using StrideV = StrideK;
using StrideO = StrideQ;
using StrideLSE = cute::tuple<_1, cute::tuple<cute::tuple<int, int>, int>>;
using ProblemShape =
    cute::tuple<int, int, int, cute::tuple<cute::tuple<int, int>, int>>;

using Mainloop =
    cutlass::fmha::collective::Sm100FmhaFwdMainloopTmaWarpspecialized<
        Element, float, float, TileShape, StrideQ, StrideK, StrideV, Mask,
        ThreadShape, ClusterShape>;
using Epilogue =
    cutlass::fmha::collective::Sm100FmhaFwdEpilogueTmaWarpspecialized<
        Element, float, typename Mainloop::CtaShapePV, StrideO, StrideLSE,
        cute::false_type, /*NumAccStages=*/2>;
using Kernel = cutlass::fmha::kernel::Sm100FmhaFwdKernelTmaWarpspecialized<
    ProblemShape, Mainloop, Epilogue,
    cutlass::fmha::kernel::ReverseIndividualTileScheduler,
    cutlass::fmha::kernel::Sm100FmhaCtxKernelWarpspecializedSchedule>;
using Op = cutlass::fmha::device::FMHA<Kernel>;

constexpr int kHeadDim = 128;

// q/o: token-major [query_tokens, query_heads, 128].
// k/v: head-major  [kv_heads, key_capacity, 128]; rows [0, key_tokens) valid.
// The causal mask is aligned at the top-left, so this requires
// query_tokens == key_tokens (full prefill from position 0).
int run(const void* q, const void* k_cache, const void* v_cache, void* output,
        int query_tokens, int key_tokens, int key_capacity, int query_heads,
        int kv_heads, float scale, cudaStream_t stream) {
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      output == nullptr || query_tokens <= 0 || key_tokens != query_tokens ||
      key_capacity < key_tokens || kv_heads <= 0 || query_heads <= 0 ||
      query_heads % kv_heads != 0) {
    return -1;
  }
  int device = -1;
  int multiprocessors = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount,
                             device) != cudaSuccess) {
    return -4;
  }

  const int q_per_kv = query_heads / kv_heads;
  auto problem = cute::make_tuple(
      query_tokens, key_tokens, kHeadDim,
      cute::make_tuple(cute::make_tuple(q_per_kv, kv_heads), 1));

  const int q_token_stride = query_heads * kHeadDim;
  StrideQ q_stride = make_stride(
      q_token_stride, _1{},
      make_stride(make_stride(kHeadDim, q_per_kv * kHeadDim),
                  q_token_stride * query_tokens));
  StrideO o_stride = q_stride;
  // Head-major cache: consecutive tokens are head_dim apart, consecutive KV
  // heads are a whole capacity apart. The GQA group mode broadcasts (_0).
  const int kv_head_stride = key_capacity * kHeadDim;
  StrideK kv_stride = make_stride(
      kHeadDim, _1{},
      make_stride(make_stride(_0{}, kv_head_stride), kv_head_stride * kv_heads));

  const int rounded_query = ((query_tokens + 127) / 128) * 128;
  StrideLSE lse_stride = make_stride(
      _1{}, make_stride(make_stride(rounded_query, rounded_query * q_per_kv),
                        rounded_query * query_heads));

  typename Op::Arguments arguments{
      problem,
      {{static_cast<Element const*>(q), q_stride,
        static_cast<Element const*>(k_cache), kv_stride,
        static_cast<Element const*>(v_cache), kv_stride},
       scale,
       1.0f,
       1.0f,
       1.0f,
       1.0f},
      // No LSE: a non-null `ptr_LSE` costs a log and a global store per row.
      {static_cast<Element*>(output), o_stride, nullptr, lse_stride},
      {0, multiprocessors}};

  Op operation;
  if (operation.can_implement(arguments) != cutlass::Status::kSuccess) {
    return -1;
  }
  // The individual tile scheduler with no LSE needs no workspace; refusing a
  // non-zero size keeps this entry allocation-free (graph-capture safe).
  if (Op::get_workspace_size(arguments) != 0) return -5;
  if (operation.initialize(arguments, nullptr, stream) !=
      cutlass::Status::kSuccess) {
    return -2;
  }
  return operation.run(stream) == cutlass::Status::kSuccess ? 0 : -3;
}

}  // namespace apxinf_attention_d128_causal_sm110

extern "C" int apxinf_attention_d128_causal_head_major_sm110(
    const void* q, const void* k_cache, const void* v_cache, void* output,
    int query_tokens, int key_tokens, int key_capacity, int query_heads,
    int kv_heads, float scale, cudaStream_t stream) {
  return apxinf_attention_d128_causal_sm110::run(
      q, k_cache, v_cache, output, query_tokens, key_tokens, key_capacity,
      query_heads, kv_heads, scale, stream);
}
