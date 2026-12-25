// C ABI for the Rust Iluvatar CoreX context. No SDK structs cross the boundary.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#ifdef APXINF_ILUVATAR_CUINFER
#include <ixinfer.h>
#endif
#include <climits>
#include <cstdint>
#include <cstdio>

namespace {
constexpr int kBlas = 100000;
constexpr int kInvalidArgument = 200000;
constexpr int kInfer = 300000;

int blas_status(cublasStatus_t status) {
  return status == CUBLAS_STATUS_SUCCESS ? 0 : kBlas + static_cast<int>(status);
}

#ifdef APXINF_ILUVATAR_CUINFER
int infer_status(cuinferStatus_t status) {
  return status == CUINFER_STATUS_SUCCESS ? 0 : kInfer + static_cast<int>(status);
}
#endif

cudaStream_t stream(void* p) { return static_cast<cudaStream_t>(p); }

// Host buffers are borrowed only for the duration of the call.
int host_copy(void* dst, const void* src, uint64_t bytes, cudaMemcpyKind kind, void* s) {
  if (!bytes) return 0;
  auto status = cudaMemcpyAsync(dst, src, bytes, kind, stream(s));
  return status == cudaSuccess ? cudaStreamSynchronize(stream(s)) : status;
}
}  // namespace

extern "C" {
int apxinf_iluvatar_device_count(int* count) { return cudaGetDeviceCount(count); }
int apxinf_iluvatar_set_device(int device) { return cudaSetDevice(device); }

int apxinf_iluvatar_stream_create(void** out) {
  cudaStream_t raw = nullptr;
  auto status = cudaStreamCreate(&raw);
  *out = raw;
  return status;
}
int apxinf_iluvatar_stream_destroy(void* s) { return cudaStreamDestroy(stream(s)); }
int apxinf_iluvatar_stream_synchronize(void* s) { return cudaStreamSynchronize(stream(s)); }

int apxinf_iluvatar_malloc(void** ptr, uint64_t bytes, int, void*) {
  *ptr = nullptr;
  return bytes ? cudaMalloc(ptr, bytes) : cudaSuccess;
}
int apxinf_iluvatar_free(void* ptr, int, void* s) {
  if (!ptr) return 0;
  auto status = cudaStreamSynchronize(stream(s));
  auto freed = cudaFree(ptr);
  return status == cudaSuccess ? freed : status;
}
int apxinf_iluvatar_memcpy_htod(void* dst, const void* src, uint64_t bytes, void* s) {
  return host_copy(dst, src, bytes, cudaMemcpyHostToDevice, s);
}
int apxinf_iluvatar_memcpy_dtoh(void* dst, const void* src, uint64_t bytes, void* s) {
  return host_copy(dst, src, bytes, cudaMemcpyDeviceToHost, s);
}
int apxinf_iluvatar_memcpy_dtod(void* dst, const void* src, uint64_t bytes, void* s) {
  return bytes ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream(s))
               : cudaSuccess;
}
int apxinf_iluvatar_error_string(int code, char* buf, int len) {
  if (len <= 0) return kInvalidArgument;
  if (code >= kInfer) {
#ifdef APXINF_ILUVATAR_CUINFER
    const char* msg = cuinferGetErrorString(static_cast<cuinferStatus_t>(code - kInfer));
    snprintf(buf, len, "cuinfer: %s", msg ? msg : "unknown error");
#else
    snprintf(buf, len, "cuinfer status %d", code - kInfer);
#endif
    return 0;
  }
  const char* message;
  if (code >= kInvalidArgument)
    message = "invalid argument to Iluvatar operator";
  else if (code >= kBlas)
    message = cublasGetStatusString(static_cast<cublasStatus_t>(code - kBlas));
  else
    message = cudaGetErrorString(static_cast<cudaError_t>(code));
  snprintf(buf, len, "%s", message ? message : "unknown Iluvatar error");
  return 0;
}

int apxinf_iluvatar_blas_create(void** handle, void* s) {
  *handle = nullptr;
  cublasHandle_t raw = nullptr;
  auto status = cublasCreate(&raw);
  if (status != CUBLAS_STATUS_SUCCESS) return blas_status(status);
  status = cublasSetStream(raw, stream(s));
  if (status == CUBLAS_STATUS_SUCCESS)
    *handle = raw;
  else
    cublasDestroy(raw);
  return blas_status(status);
}
int apxinf_iluvatar_blas_destroy(void* handle) {
  return blas_status(cublasDestroy(static_cast<cublasHandle_t>(handle)));
}

int apxinf_iluvatar_infer_create(void** handle, void* s) {
  *handle = nullptr;
#ifdef APXINF_ILUVATAR_CUINFER
  cuinferHandle_t raw = nullptr;
  auto status = cuinferCreate(&raw);
  if (status != CUINFER_STATUS_SUCCESS) return infer_status(status);
  status = cuinferSetStream(raw, stream(s));
  if (status == CUINFER_STATUS_SUCCESS)
    *handle = raw;
  else
    cuinferDestroy(raw);
  return infer_status(status);
#else
  (void)s;
  return 0;
#endif
}
int apxinf_iluvatar_infer_destroy(void* handle) {
#ifdef APXINF_ILUVATAR_CUINFER
  if (!handle) return 0;
  return infer_status(cuinferDestroy(static_cast<cuinferHandle_t>(handle)));
#else
  (void)handle;
  return 0;
#endif
}

int apxinf_iluvatar_gemm(void* handle, int dtype, int m, int n, int k, const void* a,
                         const void* b, void* c) {
  if (dtype != 1) return kInvalidArgument;
  // Row-major C = A B is column-major C^T = B^T A^T. Keep BF16 storage and FP32 sums.
  // CoreX ixblasGemmEx takes cudaDataType_t (CUDA_R_32F) for computeType.
  const float alpha = 1.0f, beta = 0.0f;
  return blas_status(cublasGemmEx(static_cast<cublasHandle_t>(handle), CUBLAS_OP_N, CUBLAS_OP_N,
                                  n, m, k, &alpha, b, CUDA_R_16BF, n, a, CUDA_R_16BF, k, &beta, c,
                                  CUDA_R_16BF, n, CUDA_R_32F, CUBLAS_GEMM_DEFAULT));
}

int apxinf_iluvatar_graph_capture_begin(void* s) {
  return cudaStreamBeginCapture(stream(s), cudaStreamCaptureModeThreadLocal);
}
int apxinf_iluvatar_graph_capture_end(void* s, void** exec, int* nodes) {
  *exec = nullptr;
  *nodes = 0;
  cudaGraph_t graph = nullptr;
  auto status = cudaStreamEndCapture(stream(s), &graph);
  if (status != cudaSuccess) return status;
  if (!graph) return kInvalidArgument;
  size_t count = 0;
  status = cudaGraphGetNodes(graph, nullptr, &count);
  if (status == cudaSuccess && (!count || count > INT_MAX)) status = cudaErrorInvalidValue;
  cudaGraphExec_t instance = nullptr;
  if (status == cudaSuccess) status = cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0);
  cudaGraphDestroy(graph);
  if (status != cudaSuccess) return status;
  *nodes = static_cast<int>(count);
  *exec = instance;
  return 0;
}
int apxinf_iluvatar_graph_launch(void* exec, void* s) {
  return cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), stream(s));
}
int apxinf_iluvatar_graph_destroy(void* exec) {
  return cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
}
}  // extern "C"
