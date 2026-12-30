// Copyright 2026 ApxInf contributors.
// Compile the shared arithmetic with an explicit storage contract.
#define APXINF_STORAGE_NAMESPACE gdn_ops
#define APXINF_STORAGE_TYPE __nv_bfloat16
#define APXINF_CONV_STORAGE_TYPE float
#define APXINF_STORAGE_FP16 0
#include "gdn_ops_storage.cuh"
