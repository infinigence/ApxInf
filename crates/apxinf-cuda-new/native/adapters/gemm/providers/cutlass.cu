#include "../internal.h"
#include "../../../kernels/custom/gemm.cuh"

#ifdef APXINF_GEMM_CUTLASS
#include "../../../kernels/cutlass/ops/gemm/gemm_bf16_sm100.h"
#include "../../../kernels/cutlass/ops/gemm/gemm_e4m3_sm100.h"
#include "../../../kernels/cutlass/ops/gemm/gemm_nvfp4_sm100.h"
#include "../../../kernels/cutlass/ops/gemm/gemm_nvfp4_f16_sm100.h"
#endif
#ifdef APXINF_GEMM_CUTLASS_SM89
#include "../../../kernels/cutlass/ops/gemm/gemm_bf16_sm89.h"
#endif
#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
#include "../../../kernels/cutlass/ops/gemm/gemm_i8_bf16_sm80.h"
#endif

namespace apxinf::gemm {
namespace {

#include "../../../kernels/gemm/provider_transforms.cuh"

struct CutlassNvfp4State {
#ifdef APXINF_GEMM_CUTLASS
  apxinf::cuda_new::cutlass_ops::Nvfp4GemmExecution* nvfp4_execution = nullptr;
  apxinf::cuda_new::cutlass_ops_f16::Nvfp4GemmExecution* nvfp4_f16_execution = nullptr;
#endif
  // Provider-cached prepacked copy for canonical (layout 0) callers.
  bool owns_packed_weight = true;
  void* packed_weight = nullptr;
  void* padded_output = nullptr;
  size_t packed_weight_bytes = 0;
  const void* packed_weight_source = nullptr;
  uint64_t packed_weight_version = 0;
  uint64_t prepack_count = 0;
  bool packed_weight_ready = false;

  ~CutlassNvfp4State() { release_resources(); }

  void release_resources() noexcept {
#ifdef APXINF_GEMM_CUTLASS
    if (nvfp4_execution != nullptr) {
      apxinf::cuda_new::cutlass_ops::nvfp4_gemm_destroy(nvfp4_execution);
    }
    nvfp4_execution = nullptr;
    if(nvfp4_f16_execution) apxinf::cuda_new::cutlass_ops_f16::nvfp4_gemm_destroy(nvfp4_f16_execution);
    nvfp4_f16_execution=nullptr;
#endif
    if (owns_packed_weight && packed_weight != nullptr) cudaFree(packed_weight);
    if (padded_output != nullptr) cudaFree(padded_output);
    packed_weight = nullptr;
    padded_output = nullptr;
    packed_weight_source = nullptr;
    packed_weight_version = 0;
    packed_weight_ready = false;
  }
};

CutlassNvfp4State& provider(Execution& state) {
  return *static_cast<CutlassNvfp4State*>(state.provider_state);
}

void pack_geglu_weight(Execution& state,
                       const apxinf_gemm_bindings_t& bindings) {
  auto& resources = provider(state);
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  const auto& spec = state.spec;
  const int blocks = static_cast<int>(
      std::min<int64_t>((spec.k * spec.n + 255) / 256, 4096));
  apxinf::cuda_new::custom::pack_gate_up<<<blocks, 256, 0, stream>>>(
      bindings.b, resources.packed_weight, spec.b_dtype, spec.k, spec.n);
  check_cuda(cudaGetLastError());
  ++resources.prepack_count;
}

#ifdef APXINF_GEMM_CUTLASS_SM89
void pack_geglu_weight_sm89(Execution& state,
                             const apxinf_gemm_bindings_t& bindings) {
  auto& resources = provider(state);
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  const auto& spec = state.spec;
  const int blocks = static_cast<int>(
      std::min<int64_t>((spec.k * spec.n + 255) / 256, 4096));
  pack_adjacent_bf16<<<blocks, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(bindings.b),
      static_cast<__nv_bfloat16*>(resources.packed_weight), spec.k, spec.n);
  check_cuda(cudaGetLastError());
  ++resources.prepack_count;
}
#endif

#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
void pack_w8a8_weight(Execution& state,
                      const apxinf_gemm_bindings_t& bindings) {
  auto& resources = provider(state);
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  const auto& spec = state.spec;
  const int blocks = static_cast<int>(
      std::min<int64_t>((spec.k * spec.n + 255) / 256, 4096));
  transpose_w8a8_weight<<<blocks, 256, 0, stream>>>(
      static_cast<const int8_t*>(bindings.b),
      static_cast<int8_t*>(resources.packed_weight), spec.k, spec.n);
  check_cuda(cudaGetLastError());
  ++resources.prepack_count;
}
#endif

void check_cutlass_status(int status) {
  if (status != 0) {
    throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                  "CUTLASS launch status " + std::to_string(status));
  }
}

}  // namespace

size_t cutlass_fp8_resource_requirements(const Spec&) { return 0; }

size_t cutlass_w8a8_resource_requirements(const Spec& spec) {
  if (spec.b_layout != 0) return 0;
  return static_cast<size_t>(spec.k * spec.n) * dtype_bytes(spec.b_dtype);
}

size_t cutlass_geglu_resource_requirements(const Spec& spec) {
  if (spec.b_layout != 0) return 0;
  return static_cast<size_t>(spec.k * spec.n) * dtype_bytes(spec.b_dtype);
}

size_t cutlass_bf16_swiglu_resource_requirements(const Spec& spec) {
  // Tile-aligned M is written in place by the epilogue (see
  // SwigluMiniCpm5Contract), so neither the staging buffer nor its D2D copy
  // exists for those shapes.
  if (spec.m > 0 && spec.m % kCutlassBf16SwiGluTileM == 0) return 0;
  constexpr size_t kPaddedRows = 3584;
  return kPaddedRows * static_cast<size_t>(spec.n / 2) * sizeof(uint16_t);
}

// Shared by provider preparation (canonical callers) and the model-owned
// in-place commit path in `repack_weight_inplace`.
void pack_weight(const Spec& spec, const apxinf_gemm_bindings_t& bindings,
                 void* destination, uint32_t layout) {
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  const int blocks = static_cast<int>(
      std::min<int64_t>((spec.k * spec.n + 255) / 256, 4096));
  switch (layout) {
    case APXINF_GEMM_LAYOUT_GATE_UP_INTERLEAVED_256:
      apxinf::cuda_new::custom::pack_gate_up<<<blocks, 256, 0, stream>>>(
          bindings.b, destination, spec.b_dtype, spec.k, spec.n);
      break;
#ifdef APXINF_GEMM_CUTLASS_SM89
    case APXINF_GEMM_LAYOUT_GATE_UP_ADJACENT:
      pack_adjacent_bf16<<<blocks, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(bindings.b),
          static_cast<__nv_bfloat16*>(destination), spec.k, spec.n);
      break;
#endif
#if defined(APXINF_GEMM_CUTLASS_SM87_W8A8)
    case APXINF_GEMM_LAYOUT_NK:
      if (spec.b_dtype == APXINF_DTYPE_I8) {
        transpose_w8a8_weight<<<blocks, 256, 0, stream>>>(
            static_cast<const int8_t*>(bindings.b),
            static_cast<int8_t*>(destination), spec.k, spec.n);
        break;
      }
      if (spec.b_dtype == APXINF_DTYPE_BF16) {
        apxinf::cuda_new::custom::relayout_weight_bits<<<blocks, 256, 0, stream>>>(
            static_cast<const uint16_t*>(bindings.b),
            static_cast<uint16_t*>(destination), spec.k, spec.n,
            APXINF_GEMM_LAYOUT_CANONICAL, APXINF_GEMM_LAYOUT_NK);
        break;
      }
      throw Failure(APXINF_STATUS_UNSUPPORTED,
                    "NK packing supports only I8 and BF16");
#else
    case APXINF_GEMM_LAYOUT_NK:
      if (spec.b_dtype == APXINF_DTYPE_BF16) {
        apxinf::cuda_new::custom::relayout_weight_bits<<<blocks, 256, 0, stream>>>(
            static_cast<const uint16_t*>(bindings.b),
            static_cast<uint16_t*>(destination), spec.k, spec.n,
            APXINF_GEMM_LAYOUT_CANONICAL, APXINF_GEMM_LAYOUT_NK);
        break;
      }
      throw Failure(APXINF_STATUS_UNSUPPORTED,
                    "NK packing supports only BF16 in this build");
#endif
    default:
      throw Failure(APXINF_STATUS_UNSUPPORTED, "unsupported weight packing");
  }
  check_cuda(cudaGetLastError());
}

// Layouts 1..3 mean the model already committed B to that physical layout;
// providers bind it directly instead of preparing another temporary copy.
bool bind_committed_weight(Execution& state) {
  if (state.spec.b_layout == 0) return false;
  auto resources = std::make_unique<CutlassNvfp4State>();
  resources->owns_packed_weight = false;
  resources->packed_weight = const_cast<void*>(state.bindings.b);
  resources->packed_weight_source = state.bindings.b;
  resources->packed_weight_version = state.bindings.b_version;
  resources->packed_weight_ready = true;
  state.provider_state = resources.release();
  state.resource_bytes = 0;
  return true;
}

void repack_weight_inplace(const Spec& spec,
                           const apxinf_gemm_bindings_t& bindings,
                           uint32_t target_layout, uint32_t& layout) {
  if (target_layout != APXINF_GEMM_LAYOUT_CANONICAL) {
    const size_t bytes =
        static_cast<size_t>(spec.k * spec.n) * dtype_bytes(spec.b_dtype);
    TemporaryWeight temporary(bytes);
    pack_weight(spec, bindings, temporary.pointer, target_layout);
    const auto stream = static_cast<cudaStream_t>(bindings.stream);
    // Establish that packing succeeded before overwriting the source.
    check_cuda(cudaStreamSynchronize(stream));
    // A failed writeback must never be retried as canonical bytes.
    layout = APXINF_GEMM_LAYOUT_INVALID;
    check_cuda(cudaMemcpyAsync(const_cast<void*>(bindings.b), temporary.pointer,
                              bytes, cudaMemcpyDeviceToDevice, stream));
    check_cuda(cudaStreamSynchronize(stream));
  }  // temporary is freed here, never owned by an Execution.
  layout = target_layout;
}

void prepare_cutlass_fp8_gemm(Execution&) {}

void prepare_cutlass_w8a8(Execution& state) {
  if (bind_committed_weight(state)) return;
#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
  auto owned_resources = std::make_unique<CutlassNvfp4State>();
  const auto& bindings = state.bindings;
  if (bindings.b_is_immutable == 0) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "CUTLASS W8A8 requires an immutable weight");
  }
  owned_resources->packed_weight_bytes =
      cutlass_w8a8_resource_requirements(state.spec);
  if (owned_resources->packed_weight_bytes != 0) {
    check_cuda(cudaMalloc(&owned_resources->packed_weight,
                          owned_resources->packed_weight_bytes));
  }
  state.resource_bytes = owned_resources->packed_weight_bytes;
  state.provider_state = owned_resources.release();
  if (state.spec.b_layout == APXINF_GEMM_LAYOUT_KN) {
    pack_w8a8_weight(state, bindings);
  }
  auto& resources = provider(state);
  resources.packed_weight_source = bindings.b;
  resources.packed_weight_version = bindings.b_version;
  resources.packed_weight_ready = true;
#else
  (void)state;
#endif
}

void prepare_cutlass_geglu(Execution& state) {
  if (bind_committed_weight(state)) return;
  auto owned_resources = std::make_unique<CutlassNvfp4State>();
  owned_resources->packed_weight_bytes =
      state.spec.k * state.spec.n * dtype_bytes(state.spec.b_dtype);
  check_cuda(cudaMalloc(&owned_resources->packed_weight,
                        owned_resources->packed_weight_bytes));
  state.resource_bytes = owned_resources->packed_weight_bytes;
  state.provider_state = owned_resources.release();
  const auto& bindings = state.bindings;
  if (bindings.b_is_immutable == 0) return;
  auto& resources = provider(state);
  if (resources.packed_weight_ready) {
    if (resources.packed_weight_source != bindings.b ||
        resources.packed_weight_version != bindings.b_version) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "prepared CUTLASS weight identity changed");
    }
    return;
  }
  pack_geglu_weight(state, bindings);
  resources.packed_weight_source = bindings.b;
  resources.packed_weight_version = bindings.b_version;
  resources.packed_weight_ready = true;
}

void prepare_cutlass_geglu_sm89(Execution& state) {
  if (bind_committed_weight(state)) return;
#ifdef APXINF_GEMM_CUTLASS_SM89
  auto owned_resources = std::make_unique<CutlassNvfp4State>();
  owned_resources->packed_weight_bytes =
      state.spec.k * state.spec.n * dtype_bytes(state.spec.b_dtype);
  check_cuda(cudaMalloc(&owned_resources->packed_weight,
                        owned_resources->packed_weight_bytes));
  state.resource_bytes = owned_resources->packed_weight_bytes;
  state.provider_state = owned_resources.release();
  const auto& bindings = state.bindings;
  if (bindings.b_is_immutable == 0) return;
  auto& resources = provider(state);
  pack_geglu_weight_sm89(state, bindings);
  resources.packed_weight_source = bindings.b;
  resources.packed_weight_version = bindings.b_version;
  resources.packed_weight_ready = true;
#else
  (void)state;
#endif
}

void prepare_cutlass_bf16_swiglu(Execution& state) {
#if defined(APXINF_GEMM_CUTLASS) && defined(APXINF_SEGMENTED_ATTENTION_SM110)
  auto owned_resources = std::make_unique<CutlassNvfp4State>();
  state.resource_bytes = cutlass_bf16_swiglu_resource_requirements(state.spec);
  if (state.resource_bytes > 0) {
    check_cuda(cudaMalloc(&owned_resources->padded_output,
                          state.resource_bytes));
  }
  state.provider_state = owned_resources.release();
#else
  (void)state;
#endif
}
void destroy_cutlass(Execution& state) noexcept {
  delete static_cast<CutlassNvfp4State*>(state.provider_state);
  state.provider_state = nullptr;
}

cudaError_t launch_cutlass_fp8_gemm(Execution& state) {
  const auto& bindings = state.bindings;
#ifdef APXINF_GEMM_CUTLASS
  const auto& spec = state.spec;
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  using namespace apxinf::cuda_new::cutlass_ops;
  // supports_cutlass_fp8 admits exactly these two output dtypes.
  const auto entry = spec.output_dtype == APXINF_DTYPE_BF16 ? fp8_gemm_bf16
                                                            : fp8_gemm_f16;
  check_cutlass_status(entry(
      bindings.a, bindings.b, bindings.output, spec.m, spec.n, spec.k,
      bindings.alpha, state.configuration, stream));
  return cudaSuccess;
#else
  (void)state;
  (void)bindings;
  return cudaErrorNotSupported;
#endif
}

cudaError_t launch_cutlass_fp8_rowwise_gemm(Execution& state) {
  const auto& bindings = state.bindings;
#ifdef APXINF_GEMM_CUTLASS
  const auto& spec = state.spec;
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  check_cutlass_status(
      apxinf::cuda_new::cutlass_ops::fp8_rowwise_gemm_bf16(
          bindings.a, bindings.b,
          static_cast<const float*>(bindings.a_scales),
          static_cast<const float*>(bindings.b_scales), bindings.bias,
          bindings.output, static_cast<int>(spec.m),
          static_cast<int>(spec.n), static_cast<int>(spec.k),
          state.configuration, stream));
  return cudaSuccess;
#else
  (void)state;
  (void)bindings;
  return cudaErrorNotSupported;
#endif
}

cudaError_t launch_cutlass_w8a8(Execution& state) {
#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
  const auto& bindings = state.bindings;
  const auto& spec = state.spec;
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  auto& resources = provider(state);
  if (!resources.packed_weight_ready ||
      resources.packed_weight_source != bindings.b ||
      resources.packed_weight_version != bindings.b_version) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "CUTLASS W8A8 immutable weight was not prepared for these bindings");
  }
  const void* weight = spec.b_layout == APXINF_GEMM_LAYOUT_NK
                           ? bindings.b
                           : resources.packed_weight;
  return apxinf::cuda_new::cutlass_ops::w8a8_gemm_bf16(
      bindings.a, weight, bindings.a_scales, bindings.b_scales,
      bindings.output, static_cast<int>(spec.m), static_cast<int>(spec.n),
      static_cast<int>(spec.k), stream);
#else
  (void)state;
  return cudaErrorNotSupported;
#endif
}

cudaError_t launch_cutlass_w8a8_m41_n6144_k1536(Execution& state) {
#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
  const auto& bindings = state.bindings;
  const auto& spec = state.spec;
  auto& resources = provider(state);
  if (!resources.packed_weight_ready ||
      resources.packed_weight_source != bindings.b ||
      resources.packed_weight_version != bindings.b_version) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "CUTLASS W8A8 immutable weight was not prepared for these bindings");
  }
  return apxinf::cuda_new::cutlass_ops::w8a8_gemm_bf16_m41_n6144_k1536(
      bindings.a, bindings.b, bindings.a_scales, bindings.b_scales,
      bindings.output, static_cast<int>(spec.m), static_cast<int>(spec.n),
      static_cast<int>(spec.k), static_cast<cudaStream_t>(bindings.stream));
#else
  (void)state;
  return cudaErrorNotSupported;
#endif
}

cudaError_t launch_cutlass_w8a8_bias_m41_n4608_k1536(Execution& state) {
#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
  const auto& bindings = state.bindings;
  const auto& spec = state.spec;
  auto& resources = provider(state);
  if (!resources.packed_weight_ready ||
      resources.packed_weight_source != bindings.b ||
      resources.packed_weight_version != bindings.b_version) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "CUTLASS W8A8 immutable weight was not prepared for these bindings");
  }
  return apxinf::cuda_new::cutlass_ops::w8a8_gemm_bias_bf16_m41_n4608_k1536(
      bindings.a, bindings.b, bindings.a_scales, bindings.b_scales,
      bindings.bias, bindings.output, static_cast<int>(spec.m),
      static_cast<int>(spec.n), static_cast<int>(spec.k),
      static_cast<cudaStream_t>(bindings.stream));
#else
  (void)state;
  return cudaErrorNotSupported;
#endif
}

cudaError_t launch_cutlass_w8a8_bias_gelu_m41_n6144_k1536(
    Execution& state) {
#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
  const auto& bindings = state.bindings;
  const auto& spec = state.spec;
  auto& resources = provider(state);
  if (!resources.packed_weight_ready ||
      resources.packed_weight_source != bindings.b ||
      resources.packed_weight_version != bindings.b_version) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "CUTLASS W8A8 immutable weight was not prepared for these bindings");
  }
  return apxinf::cuda_new::cutlass_ops::
      w8a8_gemm_bias_gelu_bf16_m41_n6144_k1536(
          bindings.a, bindings.b, bindings.a_scales, bindings.b_scales,
          bindings.bias, bindings.output, static_cast<int>(spec.m),
          static_cast<int>(spec.n), static_cast<int>(spec.k),
          static_cast<cudaStream_t>(bindings.stream));
#else
  (void)state;
  return cudaErrorNotSupported;
#endif
}

// A committed layout (1..3) is bound directly. A canonical (layout 0) weight is
// packed into the provider-owned buffer by prepare when immutable, or here on
// each launch when the caller did not promise immutability.
const void* cutlass_geglu_weight(
    Execution& state,
    void (*pack)(Execution&, const apxinf_gemm_bindings_t&)) {
  const auto& bindings = state.bindings;
  if (state.spec.b_layout != 0) return bindings.b;
  auto& resources = provider(state);
  if (bindings.b_is_immutable != 0) {
    if (!resources.packed_weight_ready ||
        resources.packed_weight_source != bindings.b ||
        resources.packed_weight_version != bindings.b_version) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "CUTLASS immutable weight was not prepared for these bindings");
    }
  } else {
    pack(state, bindings);
  }
  return resources.packed_weight;
}

cudaError_t launch_cutlass_fp8_geglu(Execution& state) {
  const auto& bindings = state.bindings;
#ifdef APXINF_GEMM_CUTLASS
  const auto& spec = state.spec;
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  const void* weight = cutlass_geglu_weight(state, pack_geglu_weight);
  check_cutlass_status(
      apxinf::cuda_new::cutlass_ops::fp8_dual_geglu_detail::production_dual_geglu(
          bindings.a, weight, bindings.output, spec.m, spec.n / 2, spec.k,
          spec.n, bindings.alpha, bindings.output_scale, stream));
  return cudaSuccess;
#else
  (void)state;
  (void)bindings;
  return cudaErrorNotSupported;
#endif
}

cudaError_t launch_cutlass_bf16_geglu(Execution& state) {
  const auto& bindings = state.bindings;
#ifdef APXINF_GEMM_CUTLASS
  const auto& spec = state.spec;
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  const void* weight = cutlass_geglu_weight(state, pack_geglu_weight);
  check_cutlass_status(apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail::
                           production_dual_geglu_bf16(
                               bindings.a, weight, bindings.output, spec.m,
                               spec.n / 2, spec.k, spec.n, stream));
  return cudaSuccess;
#else
  (void)state;
  (void)bindings;
  return cudaErrorNotSupported;
#endif
}

cudaError_t launch_cutlass_bf16_swiglu(Execution& state) {
#if defined(APXINF_GEMM_CUTLASS) && defined(APXINF_SEGMENTED_ATTENTION_SM110)
  const auto& bindings = state.bindings;
  const auto& spec = state.spec;
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  auto& resources = provider(state);
  // A tile-aligned M is written in place; only the padded shapes need staging
  // and the full D2D copy that follows it.
  void* const destination = resources.padded_output != nullptr
                                ? resources.padded_output
                                : bindings.output;
  check_cutlass_status(
      apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail::
          production_dual_swiglu_bf16(
              bindings.a, bindings.b, destination,
              static_cast<int>(spec.m), static_cast<int>(spec.n / 2),
              static_cast<int>(spec.k), static_cast<int>(spec.n), stream));
  if (resources.padded_output == nullptr) return cudaSuccess;
  return cudaMemcpyAsync(
      bindings.output, resources.padded_output,
      static_cast<size_t>(spec.m * (spec.n / 2)) * sizeof(uint16_t),
      cudaMemcpyDeviceToDevice, stream);
#else
  (void)state;
  return cudaErrorNotSupported;
#endif
}

cudaError_t launch_cutlass_bf16_geglu_sm89(Execution& state) {
  const auto& bindings = state.bindings;
#ifdef APXINF_GEMM_CUTLASS_SM89
  const auto& spec = state.spec;
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  const void* weight = cutlass_geglu_weight(state, pack_geglu_weight_sm89);
  check_cutlass_status(
      apxinf::cuda_new::cutlass_ops::bf16_sm89_detail::interleaved_geglu(
          bindings.a, weight, bindings.output, spec.m,
          spec.n / 2, spec.k, spec.n, 0, stream));
  return cudaSuccess;
#else
  (void)state;
  (void)bindings;
  return cudaErrorNotSupported;
#endif
}


uint64_t cutlass_weight_prepack_count(const Execution& state) {
  if (state.provider_state == nullptr) return 0;
  return static_cast<const CutlassNvfp4State*>(state.provider_state)
      ->prepack_count;
}

size_t cutlass_nvfp4_resource_requirements(const Spec& spec) {
#ifdef APXINF_GEMM_CUTLASS
  // Report the largest requirement across tactics so the workspace budget can
  // prefilter this candidate before any tactic has been chosen.
  size_t worst = 0;
  const int tactics = apxinf::cuda_new::cutlass_ops::nvfp4_gemm_tactic_count();
  for (int tactic = 0; tactic < tactics; ++tactic) {
    worst = std::max(worst, (spec.output_dtype==APXINF_DTYPE_F16 ? apxinf::cuda_new::cutlass_ops_f16::nvfp4_gemm_workspace_bytes : apxinf::cuda_new::cutlass_ops::nvfp4_gemm_workspace_bytes)(
                                static_cast<int>(spec.m), static_cast<int>(spec.n),
                                static_cast<int>(spec.k),
                                static_cast<int>(spec.sf_vec_size), tactic));
  }
  return worst;
#else
  (void)spec;
  return 0;
#endif
}

void prepare_cutlass_nvfp4(Execution& state) {
#ifdef APXINF_GEMM_CUTLASS
  const auto& bindings = state.bindings;
  const auto& spec = state.spec;
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  auto owned = std::make_unique<CutlassNvfp4State>();
  size_t bytes=0;
  if(spec.output_dtype==APXINF_DTYPE_F16) {
  owned->nvfp4_f16_execution = apxinf::cuda_new::cutlass_ops_f16::nvfp4_gemm_prepare(
      bindings.a, bindings.a_block_scales, bindings.b, bindings.b_block_scales,
      bindings.output, static_cast<int>(spec.m), static_cast<int>(spec.n),
      static_cast<int>(spec.k), static_cast<int>(spec.sf_vec_size),
      bindings.alpha / bindings.output_scale, state.configuration, stream);
  if (owned->nvfp4_f16_execution == nullptr) {
    throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                  "CUTLASS NVFP4 persistent prepare failed");
  }
  bytes =
      apxinf::cuda_new::cutlass_ops_f16::nvfp4_gemm_execution_workspace_bytes(
          owned->nvfp4_f16_execution);
  } else {
  owned->nvfp4_execution = apxinf::cuda_new::cutlass_ops::nvfp4_gemm_prepare(
      bindings.a, bindings.a_block_scales, bindings.b, bindings.b_block_scales,
      bindings.output, static_cast<int>(spec.m), static_cast<int>(spec.n),
      static_cast<int>(spec.k), static_cast<int>(spec.sf_vec_size),
      bindings.alpha / bindings.output_scale, state.configuration, stream);
  if (owned->nvfp4_execution == nullptr) {
    throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                  "CUTLASS NVFP4 persistent prepare failed");
  }
  bytes =
      apxinf::cuda_new::cutlass_ops::nvfp4_gemm_execution_workspace_bytes(
          owned->nvfp4_execution);
  }
  if (bytes > state.resource_limit) {
    owned->release_resources();
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "NVFP4 GEMM workspace exceeds the policy limit");
  }
  state.resource_bytes = bytes;
  state.provider_state = owned.release();
#else
  (void)state;
  throw Failure(APXINF_STATUS_PROVIDER_ERROR, "CUTLASS support is not built");
#endif
}

cudaError_t launch_cutlass_nvfp4(Execution& state) {
  const auto& bindings = state.bindings;
#ifdef APXINF_GEMM_CUTLASS
  const auto& spec = state.spec;
  auto& resources = provider(state);
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  if(spec.output_dtype==APXINF_DTYPE_F16) {
    if(!resources.nvfp4_f16_execution) return cudaErrorInvalidResourceHandle;
    check_cutlass_status(apxinf::cuda_new::cutlass_ops_f16::nvfp4_gemm_launch(resources.nvfp4_f16_execution));
    return cudaSuccess;
  }
  if (resources.nvfp4_execution == nullptr) return cudaErrorInvalidResourceHandle;
  check_cutlass_status(apxinf::cuda_new::cutlass_ops::nvfp4_gemm_launch(
      resources.nvfp4_execution));
  return cudaSuccess;

#else
  (void)state;
  (void)bindings;
  return cudaErrorNotSupported;
#endif
}

#ifdef APXINF_GEMM_CUTLASS
size_t exact_gelu_resource_requirements(const Spec&) {
  return apxinf::cuda_new::cutlass_ops::exact_gelu_workspace();
}
void prepare_exact_gelu(Execution& state) {
  const auto& b=state.bindings;
  state.resource_bytes=exact_gelu_resource_requirements(state.spec);
  state.provider_state=apxinf::cuda_new::cutlass_ops::prepare_exact_gelu(
      b.a,b.b,b.output,state.configuration,state.resource_limit,static_cast<cudaStream_t>(b.stream));
}
size_t exact_gelu_lut_resource_requirements(const Spec&) {
  return apxinf::cuda_new::cutlass_ops::exact_gelu_lut_workspace();
}
void prepare_exact_gelu_lut(Execution& state) {
  const auto& b = state.bindings;
  state.resource_bytes = exact_gelu_lut_resource_requirements(state.spec);
  state.provider_state = apxinf::cuda_new::cutlass_ops::prepare_exact_gelu_lut(
      b.a, b.b, b.output, state.configuration, state.resource_limit,
      static_cast<cudaStream_t>(b.stream));
}
cudaError_t launch_exact_gelu(Execution& state) {
  using namespace apxinf::cuda_new::cutlass_ops;
  check_cutlass_status(enqueue_exact_gelu(static_cast<ExactGeluExecution*>(state.provider_state),
      static_cast<cudaStream_t>(state.bindings.stream)));
  return cudaGetLastError();
}
void destroy_exact_gelu(Execution& state) noexcept {
  apxinf::cuda_new::cutlass_ops::destroy_exact_gelu(
      static_cast<apxinf::cuda_new::cutlass_ops::ExactGeluExecution*>(state.provider_state));
  state.provider_state=nullptr;
}
size_t relu2_resource_requirements(const Spec& spec) {
  return apxinf::cuda_new::cutlass_ops::relu2_workspace();
}
void prepare_relu2(Execution& state) {
  const auto& b = state.bindings;
  state.resource_bytes = relu2_resource_requirements(state.spec);
  state.provider_state = apxinf::cuda_new::cutlass_ops::prepare_relu2(
      b.a, b.b, b.output, state.configuration, state.resource_limit,
      static_cast<cudaStream_t>(b.stream));
}
cudaError_t launch_relu2(Execution& state) {
  using namespace apxinf::cuda_new::cutlass_ops;
  check_cutlass_status(enqueue_relu2(static_cast<Relu2Execution*>(state.provider_state),
      static_cast<cudaStream_t>(state.bindings.stream)));
  return cudaGetLastError();
}
void destroy_relu2(Execution& state) noexcept {
  apxinf::cuda_new::cutlass_ops::destroy_relu2(
      static_cast<apxinf::cuda_new::cutlass_ops::Relu2Execution*>(state.provider_state));
  state.provider_state=nullptr;
}
// K-major B UP candidate (kernels/upkmajor). The caller commits the NK weight,
// so this provider binds it as-is: no transpose, no second allocation.
extern "C" void* task_k_prepare(const void*, const void*, void*, size_t,
                                cudaStream_t);
extern "C" int task_k_run(void*, cudaStream_t);
extern "C" void task_k_destroy(void*);
struct KMajorRelu2State {
  void* plan = nullptr;
};
size_t relu2_kmajor_resource_requirements(const Spec&) { return 0; }
void prepare_relu2_kmajor(Execution& state) {
  const auto& b = state.bindings;
  if (state.spec.b_layout != APXINF_GEMM_LAYOUT_NK) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "K-major UP requires a committed NK weight");
  }
  auto* st = new KMajorRelu2State();
  st->plan = task_k_prepare(b.a, b.b, b.output,
                            static_cast<size_t>(state.resource_limit),
                            static_cast<cudaStream_t>(b.stream));
  if (st->plan == nullptr) {
    delete st;
    throw Failure(APXINF_STATUS_INTERNAL_ERROR,
                  "K-major UP preparation failed; requires an SM20 device");
  }
  state.resource_bytes = 0;
  state.provider_state = st;
}
cudaError_t launch_relu2_kmajor(Execution& state) {
  auto* st = static_cast<KMajorRelu2State*>(state.provider_state);
  if (st == nullptr ||
      task_k_run(st->plan, static_cast<cudaStream_t>(state.bindings.stream)) != 0) {
    return cudaErrorUnknown;
  }
  return cudaGetLastError();
}
void destroy_relu2_kmajor(Execution& state) noexcept {
  auto* st = static_cast<KMajorRelu2State*>(state.provider_state);
  if (st == nullptr) return;
  if (st->plan) task_k_destroy(st->plan);
  delete st;
  state.provider_state = nullptr;
}
#endif
}  // namespace apxinf::gemm

extern "C" apxinf_status_t apxinf_gemm_relayout_weight(
    const void* source, void* destination, int64_t k, int64_t n,
    uint32_t dtype, uint32_t from, uint32_t to, apxinf_cuda_stream_t handle) {
  return apxinf::gemm::abi_boundary([&] {
    if (source == nullptr || destination == nullptr || k <= 0 || n <= 0 ||
        k > INT64_MAX / n / 4 || from < 1 || from > 4 || to < 1 || to > 4 ||
        dtype > APXINF_DTYPE_I32 ||
        ((from == 2 || to == 2) && n % 512 != 0) ||
        ((from == 3 || to == 3) && n % 2 != 0)) {
      throw apxinf::gemm::Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid weight relayout");
    }
    const size_t bytes = size_t(k*n) * apxinf::gemm::dtype_bytes(dtype);
    const auto a = reinterpret_cast<uintptr_t>(source), b = reinterpret_cast<uintptr_t>(destination);
    if (a > UINTPTR_MAX-bytes || b > UINTPTR_MAX-bytes || (a < b+bytes && b < a+bytes)) {
      throw apxinf::gemm::Failure(APXINF_STATUS_INVALID_ARGUMENT, "weight relayout buffers overlap");
    }
    const auto stream = static_cast<cudaStream_t>(handle);
    cudaStreamCaptureStatus capture;
    apxinf::gemm::check_cuda(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
      throw apxinf::gemm::Failure(APXINF_STATUS_INVALID_ARGUMENT, "relayout weights before capture");
    }
    if (from == to) {
      apxinf::gemm::check_cuda(cudaMemcpyAsync(
          destination, source, bytes, cudaMemcpyDeviceToDevice, stream));
      apxinf::gemm::check_cuda(cudaStreamSynchronize(stream));
      return;
    }
    const int blocks = int(std::min<int64_t>((k*n+255)/256,4096));
    switch (apxinf::gemm::dtype_bytes(dtype)) {
      case 1: apxinf::cuda_new::custom::relayout_weight_bits<<<blocks,256,0,stream>>>(static_cast<const uint8_t*>(source),static_cast<uint8_t*>(destination),k,n,from,to); break;
      case 2: apxinf::cuda_new::custom::relayout_weight_bits<<<blocks,256,0,stream>>>(static_cast<const uint16_t*>(source),static_cast<uint16_t*>(destination),k,n,from,to); break;
      case 4: apxinf::cuda_new::custom::relayout_weight_bits<<<blocks,256,0,stream>>>(static_cast<const uint32_t*>(source),static_cast<uint32_t*>(destination),k,n,from,to); break;
    }
    apxinf::gemm::check_cuda(cudaGetLastError());
    apxinf::gemm::check_cuda(cudaStreamSynchronize(stream));
  });
}
