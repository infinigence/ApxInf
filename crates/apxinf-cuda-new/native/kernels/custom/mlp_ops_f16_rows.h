// Copyright 2026 ApxInf contributors.
#pragma once
#include <cuda_runtime_api.h>
namespace apxinf::cuda_new::mlp_ops_f16 {
// Fixed small-row specialization of the scalar FP8 projection contract.
int fp8_gemv_rows(const void*,const void*,void*,int,int,int,float,cudaStream_t);
// Residual writeback plus zero-centered RMSNorm, width 2048 and rows 1..4.
int add_rms_norm_rows(const void*,void*,const void*,void*,int,float,cudaStream_t);
// Fixed two-projection grid with one shared E4M3 [4,2048] activation.
int fp8_gemv_pair_rows(const void*,const void*,const void*,void*,void*,
                       float,float,cudaStream_t);
// Fixed triple with one shared E4M3 [4,2048] activation.
int fp8_gemv_triple_rows(const void*,const void*,const void*,const void*,
                         void*,void*,void*,float,float,float,cudaStream_t);
}
