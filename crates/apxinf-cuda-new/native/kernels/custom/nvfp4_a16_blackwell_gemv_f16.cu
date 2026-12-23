// Copyright 2026 ApxInf contributors.
// Compile the shared arithmetic with an explicit storage contract.
#define APXINF_STORAGE_NAMESPACE mlp_ops_f16
#define APXINF_STORAGE_TYPE __half
#define APXINF_CONV_STORAGE_TYPE __half
#define APXINF_STORAGE_FP16 1
#include "nvfp4_a16_blackwell_gemv_storage.cuh"
