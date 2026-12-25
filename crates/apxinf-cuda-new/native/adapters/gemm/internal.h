#pragma once
#include "../../framework/scratch.h"

#include "../../include/apxinf_cuda/gemm.h"
#include "../../framework/registry.h"
#include "../../framework/runtime_internal.h"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include "apxinf_cuda_arches.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace apxinf::gemm {

struct Spec : apxinf_gemm_spec_t {};

using apxinf::framework::Failure;
using apxinf::framework::abi_boundary;
using apxinf::framework::check_cublas;
using apxinf::framework::check_cuda;

inline size_t dtype_bytes(uint32_t dtype) {
  if (dtype == APXINF_DTYPE_F32 || dtype == APXINF_DTYPE_I32) {
    return 4;
  }
  if (dtype == APXINF_DTYPE_E4M3 || dtype == APXINF_DTYPE_I8 ||
      dtype == APXINF_DTYPE_E2M1_PAIR) {
    // E2M1_PAIR counts one byte per *stored* element; the element is the pair,
    // so a K-wide operand occupies K/2 of them.
    return 1;
  }
  return 2;
}

inline bool has_row_channel_scales(const Spec& spec) {
  return spec.quantization == APXINF_GEMM_QUANT_FP8_ROW_CHANNEL ||
         spec.quantization == APXINF_GEMM_QUANT_W8A8_ROW_CHANNEL;
}

inline bool has_block_scales(const Spec& spec) {
  return spec.quantization == APXINF_GEMM_QUANT_NVFP4_BLOCK ||
         spec.quantization == APXINF_GEMM_QUANT_BLOCK_SCALED_WEIGHT;
}

struct Execution;
using PrepareExecutionFn = void (*)(Execution&);
using EnqueueFn = cudaError_t (*)(Execution&);
using DestroyExecutionFn = void (*)(Execution&) noexcept;

struct AlignmentRequirements {
  uint32_t a = 1;
  uint32_t b = 1;
  uint32_t bias = 1;
  uint32_t residual = 1;
  uint32_t a_scales = 1;
  uint32_t b_scales = 1;
  uint32_t output = 1;
  uint32_t a_block_scales = 1;
  uint32_t b_block_scales = 1;
};

using AlignmentFn = AlignmentRequirements (*)(const Spec&);
using ResourceRequirementsFn = size_t (*)(const Spec&);

enum class WeightLayout : uint32_t {
  Canonical = APXINF_GEMM_LAYOUT_CANONICAL,
  NK = APXINF_GEMM_LAYOUT_NK,
  Nvfp4N128K64 = APXINF_GEMM_LAYOUT_NVFP4_N128_K64,
  GateUpInterleaved256 = APXINF_GEMM_LAYOUT_GATE_UP_INTERLEAVED_256,
  GateUpAdjacent = APXINF_GEMM_LAYOUT_GATE_UP_ADJACENT,
};

struct Implementation {
  uint32_t provider_id;
  uint32_t implementation_id;
  uint32_t implementation_version;
  const char* name;
  WeightLayout weight_layout;
  uint64_t required_device_features;
  bool graph_safe;
  bool deterministic;
  bool fallback;
  bool (*supports)(const Spec&);
  AlignmentFn alignment_requirements;
  ResourceRequirementsFn resource_requirements;
  void (*enumerate_configs)(const Spec&, std::vector<int>&);
  PrepareExecutionFn prepare;
  EnqueueFn enqueue;
  DestroyExecutionFn destroy;
};

bool supports_weight_layout(const Implementation& implementation, const Spec& spec);
struct TemporaryWeight {
  void* pointer = nullptr;
  explicit TemporaryWeight(size_t bytes) {
    if (bytes != 0) check_cuda(cudaMalloc(&pointer, bytes));
  }
  ~TemporaryWeight() { if (pointer != nullptr) cudaFree(pointer); }
  TemporaryWeight(const TemporaryWeight&) = delete;
  TemporaryWeight& operator=(const TemporaryWeight&) = delete;
};

void pack_weight(const Spec&, const apxinf_gemm_bindings_t&, void*, uint32_t);
void repack_weight_inplace(const Spec&, const apxinf_gemm_bindings_t&,
                          uint32_t target_layout, uint32_t& layout);

bool supports_device(const Implementation& implementation,
                     int device,
                     std::string* reason = nullptr);

inline bool supports_alignment(const Implementation& implementation,
                               const Spec& spec) {
  const auto required = implementation.alignment_requirements(spec);
  const bool has_bias =
      spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS ||
      spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS_GELU ||
      (spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS_RESIDUAL &&
       spec.bias_alignment != 0);
  const bool has_residual =
      spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS_RESIDUAL;
  return spec.a_alignment >= required.a &&
         spec.b_alignment >= required.b &&
         spec.bias_alignment >= (has_bias ? required.bias : 0) &&
         spec.residual_alignment >=
             (has_residual ? required.residual : 0) &&
         spec.a_scales_alignment >=
             (has_row_channel_scales(spec) ? required.a_scales : 0) &&
         spec.b_scales_alignment >=
             ((has_row_channel_scales(spec) || spec.quantization == APXINF_GEMM_QUANT_BLOCK_SCALED_WEIGHT) ? required.b_scales : 0) &&
         spec.a_block_scales_alignment >=
             (spec.quantization == APXINF_GEMM_QUANT_NVFP4_BLOCK ? required.a_block_scales : 0) &&
         spec.b_block_scales_alignment >=
             (has_block_scales(spec) ? required.b_block_scales : 0) &&
         spec.output_alignment >= required.output;
}

using Recipe = apxinf::framework::Recipe;

struct TuningKeys {
  // A recipe under this key is fully tuned for one exact equivalence class.
  std::string key;
  // Present only for a source-verified compatible Thor-U provider build.
  std::string legacy_key;
  // Exact parent build accepted only for the reviewed scratch-only port.
  std::string parent_key;
};

struct AccuracyMetrics {
  bool finite = false;
  bool valid = false;
  double max_absolute_error = 0.0;
  double max_scaled_element_error = 0.0;
  double relative_l2 = 0.0;
  double cosine = 0.0;
};

struct Execution {
  apxinf::framework::Scratch scratch;
  Spec spec{};
  apxinf_gemm_bindings_t bindings{};
  int configuration = 0;
  int device = 0;
  const Implementation* implementation = nullptr;
  bool candidate_trial = false;
  // Opaque provider-owned state. The common execution framework never knows which
  // handles, descriptors or algorithms a provider needs. Temporary buffer
  // bindings register with scratch for runner-owned storage after selection.
  void* provider_state = nullptr;
  size_t resource_bytes = 0;
  // Upper bound for provider-owned device scratch. Providers may query
  // algorithms and construct descriptors first, but must not allocate device
  // memory beyond this limit.
  size_t resource_limit = 0;
  std::string summary;

  ~Execution();
};

// Only the autotuner/validator owns a private packed trial weight.
// Member order destroys the execution before its temporary input allocation.
struct CandidateTrial {
  TemporaryWeight weight;
  std::unique_ptr<Execution> execution;
  const Implementation* implementation;
  int configuration;
  explicit CandidateTrial(size_t bytes) : weight(bytes) {}
};
std::unique_ptr<CandidateTrial> prepare_trial(
    const Implementation&, int configuration, const Spec&,
    const apxinf_gemm_policy_t&, const apxinf_gemm_bindings_t&, int device);

using ImplementationRegistry = apxinf::framework::Registry<Implementation>;
const ImplementationRegistry& registry(uint32_t semantic);
bool supports_pairwise_bf16_bias(const Spec&);
size_t pairwise_bf16_resource_requirements(const Spec&);
void prepare_pairwise_bf16(Execution&);
void destroy_pairwise_bf16(Execution&) noexcept;
cudaError_t launch_pairwise_bf16(Execution&);
void prepare_weight_only(Execution& execution);
cudaError_t launch_weight_only(Execution& execution);
cudaError_t launch_weight_only_tiled(Execution& execution);
void destroy_weight_only(Execution& execution) noexcept;
void prepare_cublas(Execution& execution);
size_t cublas_resource_requirements(const Spec& spec);
void destroy_cublas(Execution& execution) noexcept;
cudaError_t launch_cublas(Execution& execution);
void prepare_cublaslt(Execution& execution);
void prepare_cublaslt_native_fp8(Execution& execution);
void prepare_cublaslt_f16_bias(Execution& execution);
void prepare_cublaslt_native_fp4(Execution& execution);
void prepare_cublaslt_native_fp8_gelu(Execution& execution);
void prepare_cublaslt_split_geglu(Execution& execution);
cudaError_t launch_cublaslt_split_geglu(Execution& execution);
size_t cublaslt_split_geglu_resource_requirements(const Spec& spec);
size_t cublaslt_resource_requirements(const Spec& spec);
size_t cublaslt_native_fp8_resource_requirements(const Spec& spec);
size_t cublaslt_f16_bias_resource_requirements(const Spec& spec);
size_t cublaslt_native_fp4_resource_requirements(const Spec& spec);
size_t cublaslt_native_fp8_gelu_resource_requirements(const Spec& spec);
void destroy_cublaslt(Execution& execution) noexcept;
cudaError_t launch_cublaslt(Execution& execution);
void prepare_cutlass_fp8_gemm(Execution& execution);
void prepare_cutlass_w8a8(Execution& execution);
void prepare_cutlass_geglu(Execution& execution);
void prepare_cutlass_geglu_sm89(Execution& execution);
// M tile shared by the BF16 SwiGLU dual-GEMM contracts
// (gemm_bf16_geglu_interleaved_sm100.cu :: SwigluContract::kTileM and
// ::SwigluMiniCpm5Contract::kTileM). A problem whose M is a multiple of it is
// written in place by the epilogue, so it needs neither a padded staging
// buffer nor the device-to-device copy that follows one.
inline constexpr int64_t kCutlassBf16SwiGluTileM = 256;
void prepare_cutlass_bf16_swiglu(Execution& execution);
size_t cutlass_fp8_resource_requirements(const Spec& spec);
size_t cutlass_w8a8_resource_requirements(const Spec& spec);
size_t cutlass_geglu_resource_requirements(const Spec& spec);
size_t cutlass_bf16_swiglu_resource_requirements(const Spec& spec);
void destroy_cutlass(Execution& execution) noexcept;
cudaError_t launch_cutlass_fp8_gemm(Execution& execution);
cudaError_t launch_cutlass_fp8_rowwise_gemm(Execution& execution);
cudaError_t launch_cutlass_w8a8(Execution& execution);
cudaError_t launch_cutlass_w8a8_m41_n6144_k1536(Execution& execution);
cudaError_t launch_cutlass_w8a8_bias_m41_n4608_k1536(Execution& execution);
cudaError_t launch_cutlass_w8a8_bias_gelu_m41_n6144_k1536(
    Execution& execution);
cudaError_t launch_cutlass_fp8_geglu(Execution& execution);
cudaError_t launch_cutlass_bf16_geglu(Execution& execution);
cudaError_t launch_cutlass_bf16_swiglu(Execution& execution);
void prepare_cutlass_nvfp4(Execution& execution);
size_t cutlass_nvfp4_resource_requirements(const Spec& spec);
cudaError_t launch_cutlass_nvfp4(Execution& execution);
cudaError_t launch_cutlass_bf16_geglu_sm89(Execution& execution);
uint64_t cutlass_weight_prepack_count(const Execution& execution);


TuningKeys tuning_keys(const Spec& spec,
                       const apxinf_gemm_policy_t& policy,
                       int device);
using apxinf::framework::read_recipe;
using apxinf::framework::write_recipe;
std::unique_ptr<Execution> prepare(const Implementation& implementation,
                                   int configuration, const Spec& spec,
                                   const apxinf_gemm_policy_t& policy,
                                   const apxinf_gemm_bindings_t& bindings,
                                   int device, bool candidate_trial = false);
Recipe tune(
    const Spec& spec, const apxinf_gemm_policy_t& policy,
    const apxinf_gemm_bindings_t& bindings, int device,
    std::string& report);
AccuracyMetrics compare_reference(const std::vector<float>& expected,
                                  const std::vector<float>& actual);
std::string format_accuracy(const AccuracyMetrics& metrics);
void validate_candidates(const Spec& spec,
                         const apxinf_gemm_policy_t& policy,
                         const apxinf_gemm_bindings_t& bindings, int device,
                         const float* expected, size_t expected_len);

size_t exact_gelu_resource_requirements(const Spec&);
size_t exact_gelu_lut_resource_requirements(const Spec&);
void prepare_exact_gelu_lut(Execution&);
void prepare_exact_gelu(Execution&);
cudaError_t launch_exact_gelu(Execution&);
void destroy_exact_gelu(Execution&) noexcept;

size_t relu2_resource_requirements(const Spec&);
void prepare_relu2(Execution&);
cudaError_t launch_relu2(Execution&);
void destroy_relu2(Execution&) noexcept;
bool supports_relu2_kmajor(const Spec&);
size_t relu2_kmajor_resource_requirements(const Spec&);
void prepare_relu2_kmajor(Execution&);
cudaError_t launch_relu2_kmajor(Execution&);
void destroy_relu2_kmajor(Execution&) noexcept;

}  // namespace apxinf::gemm
