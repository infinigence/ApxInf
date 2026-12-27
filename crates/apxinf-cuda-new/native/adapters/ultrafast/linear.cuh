// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../framework/runtime_internal.h"
#include <cublasLt.h>

namespace uf {
// Match the checkpoint's original FP32 bias epilogue and reduced-precision
// split-K choices. All matrices are contiguous and weights are output-major.
struct Linear {
  cublasLtHandle_t handle{};
  cublasLtMatmulDesc_t desc{};
  cublasLtMatrixLayout_t weight{}, input{}, output{};
  cublasLtMatmulPreference_t pref{};
  cublasLtMatmulHeuristicResult_t choice{};
  size_t limit = 0;
  bool biased = false;

  ~Linear() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (output) cublasLtMatrixLayoutDestroy(output);
    if (input) cublasLtMatrixLayoutDestroy(input);
    if (weight) cublasLtMatrixLayoutDestroy(weight);
    if (desc) cublasLtMatmulDescDestroy(desc);
    if (handle) cublasLtDestroy(handle);
  }

  static void require(cublasStatus_t result) {
    if (result != CUBLAS_STATUS_SUCCESS)
      throw apxinf::framework::Failure(APXINF_STATUS_PROVIDER_ERROR,
                                       "UltraFast BF16 cuBLASLt status " + std::to_string(result));
  }

  void prepare(int m, int n, int k, bool bias) {
    biased = bias;
    limit = biased ? 1024 * 1024 : 8519680;
    require(cublasLtCreate(&handle));
    require(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t op = CUBLAS_OP_T;
    require(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)));
    if (biased) {
      const cublasLtEpilogue_t mode = CUBLASLT_EPILOGUE_BIAS;
      require(
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &mode, sizeof(mode)));
    }
    require(cublasLtMatrixLayoutCreate(&weight, CUDA_R_16BF, k, n, k));
    require(cublasLtMatrixLayoutCreate(&input, CUDA_R_16BF, k, m, k));
    require(cublasLtMatrixLayoutCreate(&output, CUDA_R_16BF, n, m, n));
    require(cublasLtMatmulPreferenceCreate(&pref));
    require(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &limit, sizeof(limit)));
    const uint32_t alignment = 16;
    for (auto attr :
         {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
          CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
      require(cublasLtMatmulPreferenceSetAttribute(pref, attr, &alignment, sizeof(alignment)));
    int count = 0;
    require(cublasLtMatmulAlgoGetHeuristic(handle, desc, weight, input, output, output, pref, 1,
                                           &choice, &count));
    if (!count || choice.workspaceSize > limit)
      throw apxinf::framework::Failure(APXINF_STATUS_UNSUPPORTED, "no SM89 BF16 cuBLASLt choice");
    require(choice.state);
  }

  void launch(void* const* a, void* scratch, size_t bytes, cudaStream_t stream) {
    if (!scratch || bytes < limit)
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "missing UltraFast provider scratch");
    if (biased) {
      require(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, a + 2,
                                             sizeof(void*)));
    }
    float alpha = 1.f, beta = 0.f;
    auto y = a[biased ? 3 : 2];
    require(cublasLtMatmul(handle, desc, &alpha, a[1], weight, a[0], input, &beta, y, output, y,
                           output, &choice.algo, scratch, limit, stream));
  }
};
}  // namespace uf
