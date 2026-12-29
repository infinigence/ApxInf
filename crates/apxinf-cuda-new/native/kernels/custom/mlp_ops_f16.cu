// Copyright 2026 ApxInf contributors.
// Compile the shared arithmetic with an explicit storage contract.
#define APXINF_STORAGE_NAMESPACE mlp_ops_f16
#define APXINF_STORAGE_TYPE __half
#define APXINF_CONV_STORAGE_TYPE __half
#define APXINF_STORAGE_FP16 1
#include "mlp_ops_storage.cuh"

extern "C" int apxinf_rms_norm_static_fp8_f16(const void* input,const void* weight,void* output,void* fp8,float eps,float input_scale,cudaStream_t stream){
 if(!input||!weight||!output||!fp8||!(input_scale>0.f))return -1;
 apxinf::cuda_new::mlp_ops_f16::rms_norm_fp8_vector_kernel<<<1,128,0,stream>>>(static_cast<const __half*>(input),static_cast<const __half*>(weight),static_cast<__half*>(output),eps,static_cast<uint8_t*>(fp8),1.f/input_scale);
 return static_cast<int>(cudaGetLastError());
}
