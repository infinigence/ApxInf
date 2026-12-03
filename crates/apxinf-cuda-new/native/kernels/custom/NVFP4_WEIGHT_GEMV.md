# Weight-only NVFP4 GEMV provenance

The generic SIMT kernel is ported from
ChenxiHe231/ApxInf Final commit `96c62086b4c12fa5ba6a477dbc7d9afab59e1fcf`,
`crates/apxinf-cuda-new/native/kernels/custom/nvfp4_a16_blackwell_gemv.cu`.
That source records NVIDIA Copyright 2026 and SPDX Apache-2.0 and identifies
TensorRT-Edge-LLM's `nvfp4A16BlackwellGemv` JIT source as its upstream origin.
The exact NVIDIA upstream commit is not recorded in Final; this port pins the
actual source used above rather than inventing a vendor revision.

Local changes: namespace/header wiring to the maintained GEMM fixed adapter;
retain the generic M=1,2,3,4,8,16 kernel only, without StageAll/WMMA dispatch;
replace the FP4 intrinsic with the existing exact half-bit placement conversion,
so this translation unit does not require a CUDA-13 FP4 header. The packed
layout, pairwise dot/FMA sequence, final F32 multiplier and BF16 rounding remain.
The C ABI and safe Rust entry validate metadata/alignment, and graph capture
retains bindings. The original NVIDIA SPDX header is preserved in the kernel.
