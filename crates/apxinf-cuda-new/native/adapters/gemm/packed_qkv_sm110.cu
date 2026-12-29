#include "../../kernels/gemm/packed_qkv_sm110.cuh"

using apxinf::cuda_new::packed_qkv::BF;

extern "C" cudaError_t apxinf_packed_qkv_sm110(
    const BF* input, const uint4* weight, const BF* bias, BF* q, BF* k, BF* v,
    cudaStream_t stream) {
    if (!input || !weight || !bias || !q || !k || !v || !stream) {
        return cudaErrorInvalidValue;
    }
    apxinf::cuda_new::packed_qkv::qkv_reg<<<72, 64, 0, stream>>>(
        {input, weight}, bias, q, k, v);
    return cudaGetLastError();
}
