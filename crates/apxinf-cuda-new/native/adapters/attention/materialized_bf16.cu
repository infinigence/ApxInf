#include "../../include/apxinf_cuda/attention.h"
#include "../../framework/runtime_internal.h"
#include "../../kernels/attention/materialized_bf16.cuh"
#include <algorithm>
#include <cmath>
#include <memory>

namespace {
using apxinf::framework::check_cuda;
using apxinf::framework::check_cublas;
using apxinf::framework::Failure;
namespace kernels = apxinf::attention::kernels;

struct Execution {
  cublasHandle_t handle = nullptr;
  cudaStream_t stream = nullptr;
  int device = 0;
  ~Execution() {
    if (handle) {
      cudaSetDevice(device);
      cublasDestroy(handle);
    }
  }
};

void require(bool valid, const char* message) {
  if (!valid) throw Failure(APXINF_STATUS_INVALID_ARGUMENT, message);
}
}  // namespace

extern "C" apxinf_status_t apxinf_materialized_bf16_attention_prepare(
    apxinf_runtime_t runtime, void* stream, void* workspace, size_t bytes, void** execution) {
  return apxinf::framework::abi_boundary([&] {
    require(runtime && workspace && bytes && execution, "invalid BF16 attention preparation");
    *execution = nullptr;
    auto state = std::make_unique<Execution>();
    state->device = runtime->device;
    state->stream = static_cast<cudaStream_t>(stream);
    check_cuda(cudaSetDevice(state->device));
    cudaStreamCaptureStatus capture;
    check_cuda(cudaStreamIsCapturing(state->stream, &capture));
    require(capture == cudaStreamCaptureStatusNone, "BF16 attention preparation during capture");
    check_cublas(cublasCreate(&state->handle));
    check_cublas(cublasSetStream(state->handle, state->stream));
    check_cublas(cublasSetWorkspace(state->handle, workspace, bytes));
    *execution = state.release();
  });
}

extern "C" void apxinf_materialized_bf16_attention_destroy(void* execution) {
  delete static_cast<Execution*>(execution);
}

extern "C" apxinf_status_t apxinf_materialized_bf16_attention_enqueue(
    void* execution, const void* q, const void* k, const void* v, void* output,
    void* scores, void* probabilities, void* weighted, int tokens, int heads,
    int dim, int value_stride, float scale) {
  return apxinf::framework::abi_boundary([&] {
    require(execution && q && k && v && output && scores && probabilities && weighted &&
        tokens > 0 && heads > 0 && dim > 0 && value_stride > 0 &&
        scale > 0 && std::isfinite(scale), "invalid BF16 attention binding");
    auto& state = *static_cast<Execution*>(execution);
    check_cuda(cudaSetDevice(state.device));
    const auto* query = static_cast<const __nv_bfloat16*>(q);
    auto* result = static_cast<__nv_bfloat16*>(output);
    const int width = heads * dim;
    const float one = 1.0f, zero = 0.0f;
    // Tile query rows, never split the dot or the softmax reduction.
    const int tile_limit = 128;
    for (int64_t start = 0; start < tokens; start += tile_limit) {
      const int tile = std::min<int64_t>(tile_limit, tokens - start);
      const int64_t score_stride = int64_t(tile) * tokens;
      check_cublas(cublasGemmStridedBatchedEx(state.handle, CUBLAS_OP_T, CUBLAS_OP_N,
          tokens, tile, dim, &one, k, CUDA_R_16BF, width, dim,
          query + start * width, CUDA_R_16BF, width, dim, &zero,
          scores, CUDA_R_16BF, tokens, score_stride, heads,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      auto* logits = static_cast<const __nv_bfloat16*>(scores);
      auto* probs = static_cast<__nv_bfloat16*>(probabilities);
      if (tokens <= 2048) {
        int padded = 32;
        while (padded < tokens) padded *= 2;
        kernels::scaled_softmax_warp_bf16<<<tile * heads,32,0,state.stream>>>(
            logits, probs, tokens, padded, scale);
      } else {
        kernels::scaled_softmax_block_bf16<<<tile * heads,1024,0,state.stream>>>(
            logits, probs, tokens, scale);
      }
      check_cuda(cudaGetLastError());
      check_cublas(cublasGemmStridedBatchedEx(state.handle, CUBLAS_OP_N, CUBLAS_OP_N,
          dim, tile, tokens, &one, v, CUDA_R_16BF, value_stride, dim,
          probs, CUDA_R_16BF, tokens, score_stride, &zero,
          weighted, CUDA_R_16BF, dim, int64_t(tile) * dim, heads,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      const int elements = tile * width;
      kernels::transpose_attention_heads_bf16<<<(elements-1)/256+1,256,0,state.stream>>>(
          static_cast<const __nv_bfloat16*>(weighted), result + start * width, tile, heads, dim);
      check_cuda(cudaGetLastError());
    }
  });
}
