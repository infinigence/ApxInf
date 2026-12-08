# Weight-only NVFP4 GEMV provenance

The generic SIMT kernel is ported from
ChenxiHe231/ApxInf Final commit `96c62086b4c12fa5ba6a477dbc7d9afab59e1fcf`,
`crates/apxinf-cuda-new/native/kernels/custom/nvfp4_a16_blackwell_gemv.cu`.
That source records NVIDIA Copyright 2026 and SPDX Apache-2.0 and identifies
TensorRT-Edge-LLM's `nvfp4A16BlackwellGemv` JIT source as its upstream origin.
The exact NVIDIA upstream commit is not recorded in Final; this port pins the
actual source used above rather than inventing a vendor revision.

Local changes: register the implementation as provider 4 / implementation 1 /
version 1 / configuration 0 under the existing GEMM semantic. Its private
launch consumes canonical checkpoint-order `[N,K/2]` weights and `[N,K/16]`
scales directly rather than exposing BLACKWELL_N128_K64_V1 to callers. The
kernel decodes each FP4/E4M3 block on read; it never expands the full weight
matrix and never quantizes the BF16 activation. Positive M is decomposed into
private row tiles up to 16; N must be a multiple of 128 and K of 64. Native
candidate/device/alignment filtering selects this implementation on SM101/110.

The pairwise dot/FMA sequence, complete-dot F32 global multiplier and one BF16
output rounding are retained. GEMM alpha and output_scale follow the global
multiplier. The exact half-bit placement conversion avoids a CUDA-13 FP4
header. The original NVIDIA SPDX header is preserved. Resources, recipes,
selection, capture and binding lifetimes belong to the ordinary GEMM execution;
there is no separate public weight-GEMV operation or C ABI.
