#pragma once
#include "../../framework/scratch.h"

#include "../../framework/autotune.h"
#include "../../framework/registry.h"
#include "../../framework/runtime_internal.h"
#include "../../include/apxinf_cuda/attention.h"
#include "apxinf_cuda_arches.h"

#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace apxinf::attention {

using apxinf::framework::Failure;
using apxinf::framework::Recipe;
using apxinf::framework::abi_boundary;
using apxinf::framework::check_cuda;

struct Spec : apxinf_attention_spec_t {};

inline size_t dtype_bytes(uint32_t dtype) {
  if (dtype == APXINF_DTYPE_F32) return 4;
  if (dtype == APXINF_DTYPE_E4M3 || dtype == APXINF_DTYPE_I8) return 1;
  return 2;
}

struct Execution;
using PrepareExecutionFn = void (*)(Execution&);
using EnqueueFn = cudaError_t (*)(Execution&);
using DestroyExecutionFn = void (*)(Execution&) noexcept;

struct AlignmentRequirements {
  uint32_t query = 1;
  uint32_t key = 1;
  uint32_t value = 1;
  uint32_t output = 1;
};

struct Implementation {
  uint32_t provider_id;
  uint32_t implementation_id;
  uint32_t implementation_version;
  const char* name;
  uint64_t required_device_features;
  bool graph_safe;
  bool deterministic;
  bool fallback;
  bool (*supports)(const Spec&);
  AlignmentRequirements (*alignment_requirements)(const Spec&);
  size_t (*resource_requirements)(const Spec&, int configuration);
  void (*enumerate_configs)(const Spec&, std::vector<int>&);
  PrepareExecutionFn prepare;
  EnqueueFn enqueue;
  DestroyExecutionFn destroy;
};

using ImplementationRegistry = apxinf::framework::Registry<Implementation>;

struct TuningKeys {
  std::string key;
  std::string legacy_key;
  // Exact parent build accepted only for the reviewed scratch-only port.
  std::string parent_key;
};

struct Execution {
  apxinf::framework::Scratch scratch;
  Spec spec{};
  apxinf_attention_bindings_t bindings{};
  int configuration = 0;
  int device = 0;
  const Implementation* implementation = nullptr;
  void* provider_state = nullptr;
  size_t resource_bytes = 0;
  size_t resource_limit = 0;
  std::string summary;

  ~Execution();
};

const ImplementationRegistry& registry(uint32_t semantic);
bool supports_device(const Implementation& implementation, int device,
                     std::string* reason = nullptr);
bool supports_alignment(const Implementation& implementation, const Spec& spec);
std::unique_ptr<Execution> prepare(const Implementation& implementation,
                                   int configuration, const Spec& spec,
                                   const apxinf_attention_policy_t& policy,
                                   const apxinf_attention_bindings_t& bindings,
                                   int device);
Recipe tune(const Spec& spec, const apxinf_attention_policy_t& policy,
            const apxinf_attention_bindings_t& bindings, int device,
            std::string& report);
TuningKeys tuning_keys(const Spec& spec,
                       const apxinf_attention_policy_t& policy, int device);

size_t custom_resource_requirements(const Spec& spec, int configuration);
inline constexpr int kStagedQueryChunkRows = 128;
bool supports_staged_tiled(const Spec& spec);
void prepare_custom(Execution& execution);
cudaError_t launch_custom(Execution& execution);
void destroy_custom(Execution& execution) noexcept;

cudaError_t launch_output_gate_projection(void* data, const void* projection,
                                          int rows, int heads, int head_dim,
                                          int64_t source_row_width,
                                          cudaStream_t stream);
cudaError_t launch_output_gate_tensor_rounded(void* data, const void* gate,
                                              int64_t elements,
                                              cudaStream_t stream);

size_t wide_bf16_resource_requirements(const Spec&, int);
void prepare_wide_bf16(Execution&);
cudaError_t launch_wide_bf16(Execution&);
void destroy_wide_bf16(Execution&) noexcept;

size_t cublas_f16_resource_requirements(const Spec& spec,
                                        int configuration);
void prepare_cublas_f16(Execution& execution);
cudaError_t launch_cublas_f16(Execution& execution);
void destroy_cublas_f16(Execution& execution) noexcept;

#if defined(APXINF_ATTENTION_FA2)
bool fa2_packed_gqa_requested(const Spec& spec);
size_t fa2_packed_gqa_resource_requirements(const Spec&, int);
void prepare_fa2_packed_gqa(Execution&);
cudaError_t launch_fa2_packed_gqa(Execution&);
void destroy_fa2_packed_gqa(Execution&) noexcept;
size_t fa2_resource_requirements(const Spec& spec, int configuration);
void prepare_fa2(Execution& execution);
cudaError_t launch_fa2(Execution& execution);
void destroy_fa2(Execution& execution) noexcept;
size_t fa2_splitkv_resource_requirements(const Spec& spec,
                                         int configuration);
void prepare_fa2_splitkv(Execution& execution);
cudaError_t launch_fa2_splitkv(Execution& execution);
void destroy_fa2_splitkv(Execution& execution) noexcept;
size_t fa2_segmented_resource_requirements(const Spec& spec,
                                           int configuration);
void prepare_fa2_segmented(Execution& execution);
cudaError_t launch_fa2_segmented(Execution& execution);
void destroy_fa2_segmented(Execution& execution) noexcept;
#endif

#if defined(APXINF_ATTENTION_CUTLASS)
size_t cutlass_resource_requirements(const Spec& spec, int configuration);
size_t cutlass_persistent_resource_requirements(const Spec&, int);
void prepare_cutlass_persistent(Execution&);
cudaError_t launch_cutlass_persistent(Execution&);
void destroy_cutlass_persistent(Execution&) noexcept;
void prepare_cutlass(Execution& execution);
cudaError_t launch_cutlass(Execution& execution);
void destroy_cutlass(Execution& execution) noexcept;
#endif

#if defined(APXINF_SEGMENTED_ATTENTION_SM110)
size_t d256_causal_sm110_resource_requirements(const Spec& spec,
                                                int configuration);
void prepare_d256_causal_sm110(Execution& execution);
cudaError_t launch_d256_causal_sm110(Execution& execution);
void destroy_d256_causal_sm110(Execution& execution) noexcept;

size_t d256_kv_split_sm110_resource_requirements(const Spec& spec,
                                                  int configuration);
void prepare_d256_kv_split_sm110(Execution& execution);
cudaError_t launch_d256_kv_split_sm110(Execution& execution);
void destroy_d256_kv_split_sm110(Execution& execution) noexcept;

size_t segmented_vision_sm110_resource_requirements(const Spec& spec,
                                                     int configuration);
void prepare_segmented_vision_sm110(Execution& execution);
cudaError_t launch_segmented_vision_sm110(Execution& execution);
void destroy_segmented_vision_sm110(Execution& execution) noexcept;
#endif

}  // namespace apxinf::attention

struct apxinf_attention_execution {
  std::unique_ptr<apxinf::attention::Execution> state;
};
