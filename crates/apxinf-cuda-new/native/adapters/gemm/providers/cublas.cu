#include "vendor.h"
#include "../../../kernels/custom/gemm.cuh"
#include "../../../kernels/elementwise/broadcast_bf16_f32.cuh"

#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>

namespace apxinf::gemm {
namespace {

// Serving executions share one cuBLAS handle and workspace for the same
// (device, stream, thread, math mode). A handle is a heavyweight object (on
// Thor each one cost on the order of 60 MB of device memory, measured with the
// MolmoAct2 whole-model prepare of ~3000 executions). The math mode is fixed
// per handle when it is created (never changed afterwards, in particular not
// while a CUDA graph is being captured: toggling it per launch made capture
// fail with cuBLAS status 14), so legacy and pedantic executions use two
// separate shared handles. Stream and workspace are applied again at every
// launch below. Rust Execution is thread-confined (!Send and !Sync); native
// callers must also prepare, enqueue and destroy on the same host thread.
// GPU ordering on the bound stream protects reuse of scratch, not host setters.
constexpr size_t kCublasWorkspaceBytes = 4 * 1024 * 1024;

struct SharedHandle {
  cublasHandle_t handle = nullptr;
  void* workspace = nullptr;
  SharedHandle() = default;
  SharedHandle(const SharedHandle&) = delete;
  SharedHandle& operator=(const SharedHandle&) = delete;
  ~SharedHandle() {
    if (handle != nullptr) cublasDestroy(handle);
    if (workspace != nullptr) cudaFree(workspace);
  }
};

std::shared_ptr<SharedHandle> create_handle(bool legacy_math) {
  auto created = std::make_shared<SharedHandle>();
  check_cublas(cublasCreate(&created->handle));
  check_cublas(cublasSetMathMode(
      created->handle, legacy_math ? CUBLAS_DEFAULT_MATH : CUBLAS_PEDANTIC_MATH));
  check_cuda(cudaMalloc(&created->workspace, kCublasWorkspaceBytes));
  return created;
}

std::shared_ptr<SharedHandle> acquire_shared_handle(int device,
                                                    cudaStream_t stream,
                                                    bool legacy_math) {
  static std::mutex mutex;
  // The registry does not own handles. Graph replay does not call cuBLAS
  // on the host; safe Rust graphs retain the executions that own device scratch.
  static std::map<std::tuple<int, void*, std::thread::id, bool>,
                  std::weak_ptr<SharedHandle>>
      registry;
  std::lock_guard<std::mutex> lock(mutex);
  for (auto it = registry.begin(); it != registry.end();) {
    it = it->second.expired() ? registry.erase(it) : std::next(it);
  }
  const auto key = std::make_tuple(device, static_cast<void*>(stream),
                                   std::this_thread::get_id(), legacy_math);
  if (const auto found = registry.find(key); found != registry.end()) {
    if (auto existing = found->second.lock()) return existing;
  }
  auto created = create_handle(legacy_math);
  registry[key] = created;
  return created;
}

struct CublasState {
  vendor::CommonResources common;
  std::shared_ptr<SharedHandle> shared;
  cublasHandle_t handle = nullptr;  // borrowed from `shared`
  void* workspace = nullptr;       // shared default or the current session's slice
  void* dequant_a = nullptr;
  void* dequant_b = nullptr;

  ~CublasState() {
    release_resources();
    handle = nullptr;  // `shared` destroys the handle with its last user
  }

  void release_resources() noexcept {
    // Execution::scratch owns these buffers (or borrows the session pool).
    dequant_a = nullptr;
    dequant_b = nullptr;
    common.release();
  }
};

CublasState& provider(Execution& state) {
  return *static_cast<CublasState*>(state.provider_state);
}

bool needs_safe_dequantization(const Spec& spec) {
  // Layout 4 (CANONICAL) means the same physical bytes as KN: the caller owns
  // a canonical weight and forbids in-place packing.
  return spec.quantization == APXINF_GEMM_QUANT_W8A8_ROW_CHANNEL &&
         (spec.b_layout == APXINF_GEMM_LAYOUT_KN ||
          spec.b_layout == APXINF_GEMM_LAYOUT_CANONICAL);
}

bool uses_checkpoint_bias_numerics(const Spec& spec) {
  return spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS &&
         spec.quantization == APXINF_GEMM_QUANT_NONE &&
         spec.b_layout == APXINF_GEMM_LAYOUT_NK &&
         spec.a_dtype == APXINF_DTYPE_BF16 &&
         spec.b_dtype == APXINF_DTYPE_BF16 &&
         spec.output_dtype == APXINF_DTYPE_BF16 &&
         spec.accumulation_dtype == APXINF_DTYPE_F32;
}

bool uses_legacy_cublas_numerics(const Spec& spec) {
  return uses_checkpoint_bias_numerics(spec) ||
         spec.numerics == APXINF_GEMM_NUMERICS_LEGACY_CUBLAS;
}

cudaDataType_t input_cuda_dtype(uint32_t dtype) {
  switch (dtype) {
    case APXINF_DTYPE_F32: return CUDA_R_32F;
    case APXINF_DTYPE_F16: return CUDA_R_16F;
    case APXINF_DTYPE_BF16: return CUDA_R_16BF;
    case APXINF_DTYPE_E4M3: return CUDA_R_8F_E4M3;
    case APXINF_DTYPE_I8: return CUDA_R_8I;
    default:
      throw Failure(APXINF_STATUS_UNSUPPORTED,
                    "cuBLAS GEMM input dtype is unsupported");
  }
}

Spec cublas_compute_spec(const Spec& spec) {
  Spec compute = spec;
  // FP8 unpack and INT8 dequantization restore canonical logical columns.
  if (spec.a_dtype == APXINF_DTYPE_E4M3 || needs_safe_dequantization(spec)) {
    compute.b_layout = 0;
  }
  if (needs_safe_dequantization(spec)) {
    // Some devices accept an INT8 cuBLAS plan but reject this row/channel
    // scaled W8A8 combination at enqueue. BF16 is the portable cuBLAS
    // baseline; apply the L3 scales while converting both operands.
    compute.a_dtype = APXINF_DTYPE_BF16;
    compute.b_dtype = APXINF_DTYPE_BF16;
    compute.accumulation_dtype = APXINF_DTYPE_F32;
    compute.quantization = APXINF_GEMM_QUANT_NONE;
  }
  return compute;
}

size_t dequantization_resource_requirements(const Spec& spec) {
  if (!needs_safe_dequantization(spec)) return 0;
  return static_cast<size_t>(spec.m * spec.k + spec.k * spec.n) *
         dtype_bytes(APXINF_DTYPE_BF16);
}

}  // namespace

size_t cublas_resource_requirements(const Spec& spec) {
  return dequantization_resource_requirements(spec) +
         vendor::common_resource_requirements(cublas_compute_spec(spec), false) +
         kCublasWorkspaceBytes;
}

void prepare_cublas(Execution& state) {
  auto resources = std::make_unique<CublasState>();
  const Spec compute_spec = cublas_compute_spec(state.spec);
  vendor::allocate_common_resources(state, compute_spec, resources->common, false);
  if (needs_safe_dequantization(state.spec)) {
    const size_t a_bytes = static_cast<size_t>(state.spec.m * state.spec.k) *
                           dtype_bytes(APXINF_DTYPE_BF16);
    const size_t b_bytes = static_cast<size_t>(state.spec.k * state.spec.n) *
                           dtype_bytes(APXINF_DTYPE_BF16);
    state.scratch.allocate(&resources->dequant_a, a_bytes);
    state.scratch.allocate(&resources->dequant_b, b_bytes);
  }
  const bool legacy_math = uses_legacy_cublas_numerics(state.spec);
  // The handle owns default scratch for calls without an execution session.
  // Trials use a private handle and workspace.
  resources->shared = state.candidate_trial
      ? create_handle(legacy_math)
      : acquire_shared_handle(state.device,
                              static_cast<cudaStream_t>(state.bindings.stream),
                              legacy_math);
  resources->handle = resources->shared->handle;
  resources->workspace = resources->shared->workspace;
  // A graph can overlap children captured on the same stream. Use a per-session
  // slice for serving executions so their captured GEMMs cannot share this scratch.
  state.scratch.rebind_borrowed(&resources->workspace, kCublasWorkspaceBytes);
  // Charge the same per-execution budget even when physical scratch is shared.
  state.resource_bytes =
      resources->common.resource_bytes + kCublasWorkspaceBytes +
      dequantization_resource_requirements(state.spec);
  state.provider_state = resources.release();
}

void destroy_cublas(Execution& state) noexcept {
  delete static_cast<CublasState*>(state.provider_state);
  state.provider_state = nullptr;
}

cudaError_t launch_cublas(Execution& state) {
  const auto& bindings = state.bindings;
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  const auto& spec = state.spec;
  const Spec compute_spec = cublas_compute_spec(spec);
  auto& resources = provider(state);
  const void* activation = bindings.a;
  const void* weight = bindings.b;
  if (needs_safe_dequantization(spec)) {
    check_cuda(apxinf::cuda_new::custom::dequantize_i8_gemm(
        activation, resources.dequant_a, bindings.a_scales, spec.m, spec.k,
        true, stream));
    check_cuda(apxinf::cuda_new::custom::dequantize_i8_gemm(
        weight, resources.dequant_b, bindings.b_scales, spec.k, spec.n, false,
        stream, spec.b_layout));
    activation = resources.dequant_a;
    weight = resources.dequant_b;
  } else if (resources.common.unpack_a != nullptr) {
    check_cuda(apxinf::cuda_new::custom::unpack_gemm(
        activation, resources.common.unpack_a,
        resources.common.projection_dtype, compute_spec.a_dtype, compute_spec.m,
        compute_spec.k, APXINF_GEMM_LAYOUT_KN, stream));
    check_cuda(apxinf::cuda_new::custom::unpack_gemm(
        weight, resources.common.unpack_b,
        resources.common.projection_dtype, compute_spec.b_dtype, compute_spec.k,
        compute_spec.n, spec.b_layout, stream));
    activation = resources.common.unpack_a;
    weight = resources.common.unpack_b;
  }

  void* projection = resources.common.projection != nullptr
                         ? resources.common.projection
                         : bindings.output;
  const bool checkpoint_bias = uses_checkpoint_bias_numerics(compute_spec);
  if (checkpoint_bias) {
    const int64_t count = compute_spec.m * compute_spec.n;
    const int blocks = static_cast<int>(
        std::min<int64_t>((count + 255) / 256, 4096));
    broadcast_bf16_f32_rows_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(bindings.bias),
        static_cast<float*>(projection), count,
        static_cast<int>(compute_spec.n));
    check_cuda(cudaGetLastError());
  }
  const float alpha =
      has_row_channel_scales(compute_spec) ? 1.0F : bindings.alpha;
  const float beta = checkpoint_bias ? 1.0F : 0.0F;
  const int32_t integer_alpha = 1;
  const int32_t integer_beta = 0;
  const void* alpha_pointer = compute_spec.a_dtype == APXINF_DTYPE_I8
                                  ? static_cast<const void*>(&integer_alpha)
                                  : static_cast<const void*>(&alpha);
  const void* beta_pointer = compute_spec.a_dtype == APXINF_DTYPE_I8
                                 ? static_cast<const void*>(&integer_beta)
                                 : static_cast<const void*>(&beta);
  const cudaDataType_t data_type =
      resources.common.projection_dtype == 5
          ? CUDA_R_32I
          : resources.common.projection_dtype == APXINF_DTYPE_F32
                ? CUDA_R_32F
                : resources.common.projection_dtype == APXINF_DTYPE_F16
                      ? CUDA_R_16F
                      : CUDA_R_16BF;
  const cudaDataType_t input_type =
      resources.common.unpack_a != nullptr
          ? data_type
          : input_cuda_dtype(compute_spec.a_dtype);
  check_cublas(cublasSetStream(resources.handle, stream));
  // SetStream resets the binding. The execution retains its workspace during capture.
  check_cublas(cublasSetWorkspace(resources.handle, resources.workspace,
                                  kCublasWorkspaceBytes));
  const bool output_major_weight =
      compute_spec.b_layout == APXINF_GEMM_LAYOUT_NK;
  const auto gemm_status = cublasGemmEx(
      resources.handle,
      output_major_weight ? CUBLAS_OP_T : CUBLAS_OP_N,
      CUBLAS_OP_N, compute_spec.n, compute_spec.m, compute_spec.k,
      alpha_pointer, weight,
      compute_spec.a_dtype == APXINF_DTYPE_I8 ? CUDA_R_8I : input_type,
      output_major_weight ? compute_spec.k : compute_spec.n, activation,
      compute_spec.a_dtype == APXINF_DTYPE_I8 ? CUDA_R_8I : input_type,
      compute_spec.k, beta_pointer, projection, data_type, compute_spec.n,
      compute_spec.a_dtype == APXINF_DTYPE_I8 ? CUBLAS_COMPUTE_32I
                                              : CUBLAS_COMPUTE_32F,
      output_major_weight &&
              compute_spec.quantization == APXINF_GEMM_QUANT_W8A8_ROW_CHANNEL
          ? CUBLAS_GEMM_DEFAULT_TENSOR_OP
          : CUBLAS_GEMM_DEFAULT);
  // Keep the handle's default binding independent of the session's lifetime.
  const auto reset_status = resources.workspace == resources.shared->workspace
      ? CUBLAS_STATUS_SUCCESS
      : cublasSetWorkspace(resources.handle, resources.shared->workspace,
                           kCublasWorkspaceBytes);
  check_cublas(gemm_status);
  check_cublas(reset_status);
  auto postprocess_bindings = bindings;
  if (checkpoint_bias) postprocess_bindings.bias = nullptr;
  return vendor::launch_postprocess(compute_spec, resources.common,
                                    postprocess_bindings, projection);
}

}  // namespace apxinf::gemm
