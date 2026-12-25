#include "internal.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(APXINF_ATTENTION_FA2)
namespace apxinf::cuda_new::cutlass_ops {
int fa2_bf16_decode_splitkv(const void* q, const void* k, const void* v,
                           void* output, void* workspace, int key_tokens,
                           float softmax_scale, cudaStream_t stream);
int fa2_bf16_causal_head_major(
    const void* q, const void* k_cache, const void* v_cache, void* output,
    void* softmax_lse, int batch, int query_tokens, int key_tokens,
    int key_capacity, int query_heads, int kv_heads, int head_dim,
    float softmax_scale, cudaStream_t stream);
int fa2_bf16_decode_splitkv_dynamic(const void* q, const void* k, const void* v,
                                    void* output, void* workspace,
                                    const void* seqused_device,
                                    int key_capacity, float softmax_scale,
                                    cudaStream_t stream);
}
#endif

#if defined(APXINF_SEGMENTED_ATTENTION_SM110)
extern "C" int apxinf_attention_d128_causal_head_major_sm110(
    const void* q, const void* k_cache, const void* v_cache, void* output,
    int query_tokens, int key_tokens, int key_capacity, int query_heads,
    int kv_heads, float scale, cudaStream_t stream);
#endif

namespace {

using apxinf::attention::Execution;
using apxinf::attention::Failure;
using apxinf::attention::Recipe;
using apxinf::attention::Spec;

bool valid_alignment(uint32_t alignment) {
  return alignment <= 256 && alignment != 0 &&
         (alignment & (alignment - 1)) == 0;
}

void validate_spec(const Spec& spec) {
  const bool native_output = spec.output_dtype == spec.dtype;
  const bool static_e4m3_output =
      spec.semantic == APXINF_ATTENTION_SEMANTIC_DENSE &&
      spec.qkv_layout == APXINF_ATTENTION_QKV_LAYOUT_SEPARATE &&
      spec.dtype == APXINF_DTYPE_F16 &&
      spec.output_dtype == APXINF_DTYPE_E4M3;
  if (spec.version != 6 ||
      spec.semantic > APXINF_ATTENTION_SEMANTIC_SEGMENTED ||
      (spec.dtype != APXINF_DTYPE_F16 && spec.dtype != APXINF_DTYPE_BF16) ||
      (!native_output && !static_e4m3_output) ||
      spec.mask > APXINF_ATTENTION_MASK_CAUSAL || spec.batch <= 0 ||
      spec.qkv_layout > APXINF_ATTENTION_QKV_LAYOUT_PACKED_TOKEN ||
      spec.query_tokens <= 0 || spec.key_tokens <= 0 ||
      spec.key_capacity < spec.key_tokens ||
      spec.query_heads <= 0 || spec.kv_heads <= 0 || spec.head_dim <= 0 ||
      spec.query_heads % spec.kv_heads != 0 ||
      spec.batch > INT32_MAX || spec.query_tokens > INT32_MAX ||
      spec.key_tokens > INT32_MAX || spec.key_capacity > INT32_MAX ||
      spec.query_heads > INT32_MAX || spec.kv_heads > INT32_MAX ||
      spec.head_dim > INT32_MAX || spec.query_start > INT32_MAX ||
      spec.segments > INT32_MAX || spec.max_segment_tokens > INT32_MAX ||
      spec.scale_is_default > 1 || spec.dynamic_decode > 1 ||
      spec.numerics > APXINF_ATTENTION_NUMERICS_STAGED_BF16) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid Attention Spec");
  }
  if (spec.numerics == APXINF_ATTENTION_NUMERICS_STAGED_BF16 &&
      (spec.semantic != APXINF_ATTENTION_SEMANTIC_SEGMENTED ||
       spec.dtype != APXINF_DTYPE_BF16)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "staged BF16 numerics require segmented BF16 Attention");
  }
  if (spec.semantic == APXINF_ATTENTION_SEMANTIC_DENSE &&
      (spec.key_capacity != spec.key_tokens ||
       spec.query_start !=
           (spec.mask == APXINF_ATTENTION_MASK_CAUSAL
                ? spec.key_tokens - spec.query_tokens
                : 0) ||
       spec.segments != 0 || spec.max_segment_tokens != 0 ||
       spec.offsets_hash != 0 || spec.offsets_alignment != 0 ||
       spec.dynamic_decode != 0)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid dense Attention semantic fields");
  }
  if (spec.qkv_layout == APXINF_ATTENTION_QKV_LAYOUT_PACKED_TOKEN &&
      (spec.semantic != APXINF_ATTENTION_SEMANTIC_DENSE ||
      (spec.key_tokens != spec.query_tokens ||
        spec.key_capacity != spec.query_tokens ||
        spec.query_heads != spec.kv_heads ||
        spec.mask != APXINF_ATTENTION_MASK_NONE || spec.query_start != 0 ||
        spec.segments != 0 || spec.max_segment_tokens != 0 ||
        spec.offsets_hash != 0 || spec.offsets_alignment != 0 ||
        spec.output_dtype != spec.dtype))) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid packed-QKV Attention layout fields");
  }
  if (spec.semantic != APXINF_ATTENTION_SEMANTIC_DENSE &&
      spec.qkv_layout != APXINF_ATTENTION_QKV_LAYOUT_SEPARATE) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "non-dense Attention requires separate Q/K/V layout");
  }
  if (spec.semantic == APXINF_ATTENTION_SEMANTIC_KV_CACHE &&
      ((spec.dynamic_decode != 0 &&
        (spec.batch != 1 || spec.key_tokens != spec.key_capacity ||
         spec.query_start != 0 ||
         spec.query_tokens != 1 ||
         spec.mask != APXINF_ATTENTION_MASK_CAUSAL)) ||
       (spec.dynamic_decode == 0 &&
        (spec.query_start < 0 || spec.query_start > spec.key_tokens ||
         (spec.mask == APXINF_ATTENTION_MASK_NONE && spec.query_start != 0))) ||
       spec.segments != 0 || spec.max_segment_tokens != 0 ||
       spec.offsets_hash != 0 || spec.offsets_alignment != 0)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid KV-cache Attention semantic fields");
  }
  if (spec.semantic == APXINF_ATTENTION_SEMANTIC_SEGMENTED &&
      (spec.batch != 1 || spec.query_tokens != spec.key_tokens ||
       spec.key_capacity != spec.key_tokens || spec.query_heads != spec.kv_heads ||
       spec.mask != APXINF_ATTENTION_MASK_NONE || spec.query_start != 0 ||
       spec.segments <= 0 || spec.max_segment_tokens <= 0 ||
       spec.dynamic_decode != 0 ||
       spec.max_segment_tokens > spec.query_tokens)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid segmented Attention semantic fields");
  }
  if ((spec.semantic != APXINF_ATTENTION_SEMANTIC_KV_CACHE ||
       spec.dynamic_decode == 0) &&
      spec.mask == APXINF_ATTENTION_MASK_CAUSAL &&
      (spec.query_start < 0 ||
       spec.query_start + spec.query_tokens > spec.key_tokens)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "causal Attention query positions exceed valid keys");
  }
  for (uint32_t alignment : {spec.q_alignment, spec.k_alignment,
                             spec.v_alignment}) {
    if (!valid_alignment(alignment) ||
        alignment < apxinf::attention::dtype_bytes(spec.dtype)) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid Attention binding alignment");
    }
  }
  if (!valid_alignment(spec.output_alignment) ||
      spec.output_alignment <
          apxinf::attention::dtype_bytes(spec.output_dtype)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid Attention output binding alignment");
  }
  if (spec.semantic == APXINF_ATTENTION_SEMANTIC_SEGMENTED &&
      (!valid_alignment(spec.offsets_alignment) || spec.offsets_alignment < 4)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid segmented Attention offsets alignment");
  }
}

void validate_policy(const apxinf_attention_policy_t& policy) {
  if (policy.online_tune > 1 || policy.allow_fallback > 1 ||
      policy.graph_safe > 1 || policy.deterministic > 1) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid Attention Policy");
  }
}

void validate_bindings(const Spec& spec,
                       const apxinf_attention_bindings_t& bindings) {
  if (bindings.query == nullptr || bindings.key == nullptr ||
      bindings.value == nullptr || bindings.output == nullptr ||
      !std::isfinite(bindings.scale) || bindings.scale <= 0.0F ||
      !std::isfinite(bindings.output_scale) ||
      bindings.output_scale <= 0.0F ||
      (spec.output_dtype != APXINF_DTYPE_E4M3 &&
       bindings.output_scale != 1.0F) ||
      ((bindings.scale == 1.0F / std::sqrt(static_cast<float>(spec.head_dim))) !=
       (spec.scale_is_default != 0)) ||
      ((spec.semantic == APXINF_ATTENTION_SEMANTIC_SEGMENTED) !=
       (bindings.offsets != nullptr)) ||
      ((spec.dynamic_decode != 0) !=
       (bindings.decode_meta != nullptr))) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid Attention bindings");
  }
  if (bindings.offsets != nullptr &&
      reinterpret_cast<uintptr_t>(bindings.offsets) % spec.offsets_alignment != 0) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "Attention offsets pointer contradicts recorded alignment");
  }
  if (bindings.decode_meta != nullptr &&
      reinterpret_cast<uintptr_t>(bindings.decode_meta) % alignof(uint32_t) !=
          0) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "Attention decode metadata is not uint32-aligned");
  }
  for (const auto [pointer, alignment] : {
           std::pair{bindings.query, spec.q_alignment},
           std::pair{bindings.key, spec.k_alignment},
           std::pair{bindings.value, spec.v_alignment},
           std::pair{static_cast<const void*>(bindings.output),
                     spec.output_alignment}}) {
    if (reinterpret_cast<uintptr_t>(pointer) % alignment != 0) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "Attention pointer contradicts recorded alignment");
    }
  }
}

const apxinf::attention::Implementation* find_implementation(
    const Recipe& recipe, const Spec& spec, int device) {
  const auto* implementation = apxinf::attention::registry(spec.semantic).find(
      recipe.provider_id, recipe.implementation_id,
      recipe.implementation_version);
  if (implementation == nullptr ||
      !apxinf::attention::supports_device(*implementation, device) ||
      !implementation->supports(spec)) {
    return nullptr;
  }
  std::vector<int> configurations;
  implementation->enumerate_configs(spec, configurations);
  return std::find(configurations.begin(), configurations.end(),
                   recipe.configuration) != configurations.end()
             ? implementation
             : nullptr;
}

std::unique_ptr<Execution> fallback(
    const Spec& spec, const apxinf_attention_policy_t& policy,
    const apxinf_attention_bindings_t& bindings, int device) {
  constexpr uint32_t kProviderFa2 = 2;
  const auto& implementations = apxinf::attention::registry(spec.semantic);
  auto prepare_first_supported = [&](uint32_t provider_id,
                                     bool exclude_provider)
      -> std::unique_ptr<Execution> {
    for (const auto& implementation : implementations) {
      if ((provider_id != 0 &&
           (implementation.provider_id == provider_id) == exclude_provider) ||
          !apxinf::attention::supports_device(implementation, device) ||
          !implementation.supports(spec) ||
          (policy.graph_safe && !implementation.graph_safe) ||
          (policy.deterministic && !implementation.deterministic)) {
        continue;
      }
      std::vector<int> configurations;
      implementation.enumerate_configs(spec, configurations);
      for (int configuration : configurations) {
        try {
          return apxinf::attention::prepare(
              implementation, configuration, spec, policy, bindings, device);
        } catch (const Failure&) {
          cudaGetLastError();
        }
      }
    }
    return nullptr;
  };

  // FA2 is the portable, production-scale no-timing baseline.  Trying an
  // exact specialization first made a clean PI0.5 run materially slower than
  // the tuned recipe even though FA2 was the winner for the same Spec.
  if (auto execution = prepare_first_supported(kProviderFa2, false)) {
    return execution;
  }
  // Continue with the remaining specializations and finally the portable
  // cuBLAS/custom implementations. Preparation neither benchmarks candidates
  // nor persists a recipe.
  if (auto execution = prepare_first_supported(kProviderFa2, true)) {
    return execution;
  }
  throw Failure(APXINF_STATUS_UNSUPPORTED,
                "no Attention fallback satisfies the Spec and Policy");
}

std::string serialize(const Recipe& recipe) {
  std::ostringstream output;
  output << recipe.provider_id << ' ' << recipe.implementation_id << ' '
         << recipe.implementation_version << ' ' << recipe.configuration;
  return output.str();
}

bool parse(const std::string& value, Recipe& recipe) {
  std::istringstream input(value);
  if (!(input >> recipe.provider_id >> recipe.implementation_id >>
        recipe.implementation_version >> recipe.configuration)) {
    return false;
  }
  input >> std::ws;
  return input.eof();
}

std::vector<float> read_output(const Spec& spec,
                               const apxinf_attention_bindings_t& bindings,
                               size_t count) {
  const auto stream = static_cast<cudaStream_t>(bindings.stream);
  if (spec.output_dtype == APXINF_DTYPE_E4M3) {
    std::vector<uint8_t> storage(count);
    apxinf::attention::check_cuda(cudaMemcpyAsync(
        storage.data(), bindings.output, count, cudaMemcpyDeviceToHost,
        stream));
    apxinf::attention::check_cuda(cudaStreamSynchronize(stream));
    std::vector<float> values;
    values.reserve(count);
    for (uint8_t bits : storage) {
      __nv_fp8_e4m3 value{};
      std::memcpy(&value, &bits, sizeof(bits));
      values.push_back(static_cast<float>(value) * bindings.output_scale);
    }
    return values;
  }
  std::vector<uint16_t> storage(count);
  apxinf::attention::check_cuda(cudaMemcpyAsync(
      storage.data(), bindings.output, count * sizeof(uint16_t),
      cudaMemcpyDeviceToHost, stream));
  apxinf::attention::check_cuda(cudaStreamSynchronize(stream));
  std::vector<float> values;
  values.reserve(count);
  for (uint16_t bits : storage) {
    if (spec.output_dtype == APXINF_DTYPE_BF16) {
      const uint32_t word = static_cast<uint32_t>(bits) << 16;
      float value = 0.0F;
      std::memcpy(&value, &word, sizeof(value));
      values.push_back(value);
    } else {
      __half value{};
      std::memcpy(&value, &bits, sizeof(value));
      values.push_back(__half2float(value));
    }
  }
  return values;
}

void check_output(const std::vector<float>& actual, const float* expected,
                  const std::string& label) {
  for (size_t index = 0; index < actual.size(); ++index) {
    const float tolerance = 0.03F + 0.02F * std::abs(expected[index]);
    if (!std::isfinite(actual[index]) ||
        std::abs(actual[index] - expected[index]) > tolerance) {
      throw Failure(
          APXINF_STATUS_PROVIDER_ERROR,
          label + " failed precision at element " + std::to_string(index) +
              ": actual=" + std::to_string(actual[index]) +
              " expected=" + std::to_string(expected[index]));
    }
  }
}

struct CandidateGraph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;

  CandidateGraph() = default;
  CandidateGraph(const CandidateGraph&) = delete;
  CandidateGraph& operator=(const CandidateGraph&) = delete;
  CandidateGraph(CandidateGraph&& other) noexcept
      : graph(other.graph), executable(other.executable) {
    other.graph = nullptr;
    other.executable = nullptr;
  }

  ~CandidateGraph() {
    if (executable != nullptr) cudaGraphExecDestroy(executable);
    if (graph != nullptr) cudaGraphDestroy(graph);
  }
};

CandidateGraph capture_candidate(
    const apxinf::attention::Implementation& implementation,
    Execution& candidate, cudaStream_t stream) {
  CandidateGraph captured;
  apxinf::attention::check_cuda(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  try {
    apxinf::attention::check_cuda(implementation.enqueue(candidate));
  } catch (...) {
    cudaStreamEndCapture(stream, &captured.graph);
    throw;
  }
  apxinf::attention::check_cuda(cudaStreamEndCapture(stream, &captured.graph));
  apxinf::attention::check_cuda(cudaGraphInstantiate(
      &captured.executable, captured.graph, nullptr, nullptr, 0));
  return captured;
}

}  // namespace

extern "C" apxinf_status_t apxinf_attention_prepare(
    apxinf_runtime_t runtime, const apxinf_attention_spec_t* spec,
    const apxinf_attention_policy_t* policy,
    const apxinf_attention_bindings_t* bindings,
    apxinf_attention_execution_t* output) {
  if (output != nullptr) *output = nullptr;
  return apxinf::attention::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || policy == nullptr ||
        bindings == nullptr || output == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null Attention execution argument");
    }
    Spec normalized{};
    static_cast<apxinf_attention_spec_t&>(normalized) = *spec;
    validate_spec(normalized);
    validate_policy(*policy);
    validate_bindings(normalized, *bindings);
    cudaStreamCaptureStatus capture_status;
    apxinf::attention::check_cuda(cudaStreamIsCapturing(
        static_cast<cudaStream_t>(bindings->stream), &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "prepare Attention executions before graph capture");
    }
    apxinf::attention::check_cuda(cudaSetDevice(runtime->device));
    const auto keys =
        apxinf::attention::tuning_keys(normalized, *policy, runtime->device);
    const std::string& key = keys.key;
    std::lock_guard<std::mutex> lock(runtime->attention_mutex);
    const std::string cache_dir = policy->cache_dir != nullptr
        ? policy->cache_dir : runtime->default_cache_dir;

    Recipe recipe{};
    bool recipe_found = false;
    std::string source = "recipe";
    if (const auto cached = runtime->attention_recipes.find(key);
        cached != runtime->attention_recipes.end()) {
      recipe = cached->second;
      recipe_found = true;
      source = "memory-recipe";
    } else {
      recipe_found = parse(
          apxinf::framework::read_recipe(
              cache_dir, key),
          recipe);
    }

    std::unique_ptr<Execution> execution;
    if (recipe_found) {
      if (const auto* implementation =
              find_implementation(recipe, normalized, runtime->device)) {
        try {
          execution = apxinf::attention::prepare(
              *implementation, recipe.configuration, normalized, *policy,
              *bindings, runtime->device);
        } catch (const Failure&) {
          execution.reset();
          cudaGetLastError();
        }
        if (execution != nullptr) {
          runtime->attention_recipes[key] = recipe;
        }
      }
    }

    bool persist = false;
    if (execution == nullptr && runtime->allow_online_tune && policy->online_tune) {
      recipe = apxinf::attention::tune(normalized, *policy, *bindings,
                                       runtime->device, source);
      const auto* implementation =
          find_implementation(recipe, normalized, runtime->device);
      if (implementation == nullptr) {
        throw Failure(APXINF_STATUS_INTERNAL_ERROR,
                      "tuned Attention Recipe is not restorable");
      }
      try {
        execution = apxinf::attention::prepare(
            *implementation, recipe.configuration, normalized, *policy,
            *bindings, runtime->device);
        persist = true;
      } catch (const Failure&) {
        execution.reset();
        cudaGetLastError();
        if (!policy->allow_fallback) throw;
        execution = fallback(normalized, *policy, *bindings, runtime->device);
        recipe = {execution->implementation->provider_id,
                  execution->implementation->implementation_id,
                  execution->implementation->implementation_version,
                  execution->configuration};
        source = "fallback-after-tune";
      }
    }
    if (execution == nullptr && policy->allow_fallback) {
      execution = fallback(normalized, *policy, *bindings, runtime->device);
      recipe = {execution->implementation->provider_id,
                execution->implementation->implementation_id,
                execution->implementation->implementation_version,
                execution->configuration};
      source = "fallback";
    }
    if (execution == nullptr) {
      throw Failure(APXINF_STATUS_CACHE_MISS,
                    "Attention Recipe miss and fallback is disabled");
    }

    if (persist) {
      runtime->attention_recipes[key] = recipe;
      const std::string encoded = serialize(recipe);
      apxinf::framework::write_recipe(cache_dir, key, encoded);
    }
    execution->summary =
        std::string(execution->implementation->name) +
        " config=" + std::to_string(recipe.configuration) +
        " workspace=" + std::to_string(execution->resource_bytes) +
        " source=" + source;
    // Preparation-only diagnostics, matching APXINF_GEMM_REPORT. Graph replay
    // does not perform selection or emit reports.
    static const bool report = std::getenv("APXINF_ATTENTION_REPORT") != nullptr;
    if (report) {
      std::fprintf(stderr,
                   "[apxinf-attention] sem=%u batch=%lld q=%lld kv=%lld "
                   "heads=%lld/%lld d=%lld | %s\n",
                   normalized.semantic,
                   static_cast<long long>(normalized.batch),
                   static_cast<long long>(normalized.query_tokens),
                   static_cast<long long>(normalized.key_tokens),
                   static_cast<long long>(normalized.query_heads),
                   static_cast<long long>(normalized.kv_heads),
                   static_cast<long long>(normalized.head_dim),
                   execution->summary.c_str());
    }
    auto wrapper = std::make_unique<apxinf_attention_execution>();
    wrapper->state = std::move(execution);
    *output = wrapper.release();
  });
}

extern "C" apxinf_status_t apxinf_attention_enqueue(
    apxinf_attention_execution_t execution) {
  return apxinf::attention::abi_boundary([&] {
    if (execution == nullptr || execution->state == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null Attention execution");
    }
    apxinf::attention::check_cuda(cudaSetDevice(execution->state->device));
    apxinf::attention::check_cuda(
        execution->state->implementation->enqueue(*execution->state));
  });
}

extern "C" void apxinf_attention_destroy(
    apxinf_attention_execution_t execution) {
  delete execution;
}

extern "C" const char* apxinf_attention_summary(
    apxinf_attention_execution_t execution) {
  return execution == nullptr || execution->state == nullptr
             ? ""
             : execution->state->summary.c_str();
}

extern "C" apxinf_status_t apxinf_attention_test_validate_candidates(
    apxinf_runtime_t runtime, const apxinf_attention_spec_t* spec,
    const apxinf_attention_policy_t* policy,
    const apxinf_attention_bindings_t* bindings,
    const float* expected_output, uint64_t expected_output_len) {
  return apxinf::attention::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || policy == nullptr ||
        bindings == nullptr || expected_output == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid Attention candidate validation arguments");
    }
    Spec normalized{};
    static_cast<apxinf_attention_spec_t&>(normalized) = *spec;
    validate_spec(normalized);
    validate_policy(*policy);
    validate_bindings(normalized, *bindings);
    const uint64_t count = static_cast<uint64_t>(normalized.batch) *
                           normalized.query_tokens * normalized.query_heads *
                           normalized.head_dim;
    const size_t output_element_bytes =
        apxinf::attention::dtype_bytes(normalized.output_dtype);
    if (count != expected_output_len ||
        count > SIZE_MAX / output_element_bytes) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid Attention candidate validation output");
    }
    apxinf::attention::check_cuda(cudaSetDevice(runtime->device));
    size_t implementations_checked = 0;
    for (const auto& implementation :
         apxinf::attention::registry(normalized.semantic)) {
      if (!apxinf::attention::supports_device(implementation, runtime->device) ||
          !implementation.supports(normalized) ||
          !apxinf::attention::supports_alignment(implementation, normalized) ||
          (policy->graph_safe && !implementation.graph_safe) ||
          (policy->deterministic && !implementation.deterministic)) {
        continue;
      }
      std::vector<int> configurations;
      implementation.enumerate_configs(normalized, configurations);
      if (configurations.empty()) {
        throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                      std::string(implementation.name) +
                          " has no Attention configuration");
      }
      for (int configuration : configurations) {
        auto candidate = apxinf::attention::prepare(
            implementation, configuration, normalized, *policy, *bindings,
            runtime->device);
        const size_t bytes =
            static_cast<size_t>(count) * output_element_bytes;
        const auto stream = static_cast<cudaStream_t>(bindings->stream);
        apxinf::attention::check_cuda(
            cudaMemsetAsync(bindings->output, 0xff, bytes, stream));
        apxinf::attention::check_cuda(implementation.enqueue(*candidate));
        check_output(read_output(normalized, *bindings, count), expected_output,
                     std::string(implementation.name) + "#" +
                         std::to_string(configuration));
        if (policy->graph_safe) {
          auto graph = capture_candidate(implementation, *candidate, stream);
          apxinf::attention::check_cuda(
              cudaMemsetAsync(bindings->output, 0xff, bytes, stream));
          apxinf::attention::check_cuda(
              cudaGraphLaunch(graph.executable, stream));
          check_output(
              read_output(normalized, *bindings, count), expected_output,
              std::string(implementation.name) + "#" +
                  std::to_string(configuration) + " graph");
        }
      }
      ++implementations_checked;
    }
    if (implementations_checked == 0) {
      throw Failure(APXINF_STATUS_UNSUPPORTED,
                    "no registered Attention candidate applies to the validation Spec");
    }
  });
}

extern "C" int64_t apxinf_decode_attention_dynamic_workspace_bytes(void) {
  // softmax_lse + five split accumulators for 16 heads x (lse + 128 values).
  return static_cast<int64_t>((16 + 5 * 16 * (1 + 128)) * sizeof(float));
}

extern "C" int64_t apxinf_decode_attention_workspace_bytes(void) {
  // softmax_lse + five split accumulators for 24 heads x (lse + 256 values).
  return static_cast<int64_t>((24 + 5 * 24 * (1 + 256)) * sizeof(float));
}

extern "C" apxinf_status_t apxinf_decode_attention(
    apxinf_runtime_t runtime, const void* query, const void* key_cache,
    const void* value_cache, void* output, void* workspace,
    int64_t workspace_bytes, int64_t key_tokens, float scale,
    apxinf_cuda_stream_t stream) {
  return apxinf::attention::abi_boundary([&] {
    if (runtime == nullptr || query == nullptr || key_cache == nullptr ||
        value_cache == nullptr || output == nullptr || workspace == nullptr ||
        workspace_bytes < apxinf_decode_attention_workspace_bytes() ||
        key_tokens < 128 || key_tokens > INT32_MAX || !std::isfinite(scale) ||
        scale <= 0.0F || stream == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid allocation-free FA2 decode arguments");
    }
#if defined(APXINF_ATTENTION_FA2)
    apxinf::attention::check_cuda(cudaSetDevice(runtime->device));
    apxinf::attention::check_cuda(static_cast<cudaError_t>(
        apxinf::cuda_new::cutlass_ops::fa2_bf16_decode_splitkv(
            query, key_cache, value_cache, output, workspace,
            static_cast<int>(key_tokens), scale,
            static_cast<cudaStream_t>(stream))));
#else
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "allocation-free FA2 decode is not compiled");
#endif
  });
}

extern "C" apxinf_status_t apxinf_prefill_head_major_attention(
    apxinf_runtime_t runtime, const void* query, const void* key_cache,
    const void* value_cache, void* output, void* softmax_lse,
    int64_t lse_bytes, int64_t query_tokens, int64_t key_tokens,
    int64_t key_capacity, int64_t query_heads, int64_t kv_heads,
    int64_t head_dim, float scale, apxinf_cuda_stream_t stream) {
  return apxinf::attention::abi_boundary([&] {
    if (runtime == nullptr || query == nullptr || key_cache == nullptr ||
        value_cache == nullptr || output == nullptr || softmax_lse == nullptr ||
        query_tokens <= 0 || query_tokens > INT32_MAX ||
        key_tokens < query_tokens || key_tokens > key_capacity ||
        key_capacity > INT32_MAX || query_heads <= 0 ||
        query_heads > INT32_MAX || kv_heads <= 0 ||
        query_heads % kv_heads != 0 || head_dim <= 0 || head_dim > 256 ||
        head_dim % 8 != 0 || !std::isfinite(scale) || scale <= 0.0F ||
        stream == nullptr ||
        reinterpret_cast<uintptr_t>(query) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(key_cache) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(value_cache) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(output) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(softmax_lse) % alignof(float) != 0) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid head-major FA2 prefill arguments");
    }
    const int64_t required_lse =
        query_heads * query_tokens * static_cast<int64_t>(sizeof(float));
    if (lse_bytes < required_lse) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "head-major FA2 prefill LSE buffer too small");
    }
#if defined(APXINF_SEGMENTED_ATTENTION_SM110)
    // Thor (SM110): full causal d128 prefill runs the CUTLASS SM100 FMHA,
    // reading the same head-major cache through TMA strides. Other devices in
    // a multi-arch build, partial prefills (query_tokens < key_tokens) and
    // other head sizes keep the FA2 path below. APXINF_PREFILL_FMHA_SM110=0
    // forces FA2 for A/B.
    const char* fmha_env = std::getenv("APXINF_PREFILL_FMHA_SM110");
    if (runtime->compute_major == 11 && runtime->compute_minor == 0 &&
        head_dim == 128 && query_tokens == key_tokens &&
        !(fmha_env != nullptr && fmha_env[0] == '0')) {
      apxinf::attention::check_cuda(cudaSetDevice(runtime->device));
      const int rc = apxinf_attention_d128_causal_head_major_sm110(
          query, key_cache, value_cache, output,
          static_cast<int>(query_tokens), static_cast<int>(key_tokens),
          static_cast<int>(key_capacity), static_cast<int>(query_heads),
          static_cast<int>(kv_heads), scale,
          static_cast<cudaStream_t>(stream));
      if (rc == 0) {
        apxinf::attention::check_cuda(cudaGetLastError());
        return;
      }
      if (rc != -1) {
        throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                      "SM110 d128 head-major FMHA failed with status " +
                          std::to_string(rc));
      }
      // rc == -1: CUTLASS rejected the geometry; FA2 below covers it.
    }
#endif
#if defined(APXINF_ATTENTION_FA2)
    apxinf::attention::check_cuda(cudaSetDevice(runtime->device));
    apxinf::attention::check_cuda(static_cast<cudaError_t>(
        apxinf::cuda_new::cutlass_ops::fa2_bf16_causal_head_major(
            query, key_cache, value_cache, output, softmax_lse, 1,
            static_cast<int>(query_tokens), static_cast<int>(key_tokens),
            static_cast<int>(key_capacity), static_cast<int>(query_heads),
            static_cast<int>(kv_heads), static_cast<int>(head_dim), scale,
            static_cast<cudaStream_t>(stream))));
#else
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "head-major FA2 prefill is not compiled");
#endif
  });
}

extern "C" uint64_t apxinf_attention_scratch_bytes(apxinf_attention_execution_t handle) {
  return handle == nullptr ? 0 : handle->state->scratch.bytes();
}
extern "C" apxinf_status_t apxinf_attention_bind_scratch(
    apxinf_attention_execution_t handle, void* buffer, uint64_t bytes) {
  return apxinf::framework::abi_boundary([&] {
    if (handle == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null scratch execution");
    }
    handle->state->scratch.bind(buffer, bytes);
  });
}

extern "C" apxinf_status_t apxinf_decode_attention_dynamic(
    apxinf_runtime_t runtime, const void* query, const void* key_cache,
    const void* value_cache, void* output, void* workspace,
    int64_t workspace_bytes, const void* seqused_device, int64_t key_capacity,
    float scale, apxinf_cuda_stream_t stream) {
  return apxinf::attention::abi_boundary([&] {
    if (runtime == nullptr || query == nullptr || key_cache == nullptr ||
        value_cache == nullptr || output == nullptr || workspace == nullptr ||
        seqused_device == nullptr ||
        workspace_bytes < apxinf_decode_attention_dynamic_workspace_bytes() ||
        key_capacity <= 0 || key_capacity > INT32_MAX ||
        !std::isfinite(scale) || scale <= 0.0F || stream == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid dynamic FA2 decode arguments");
    }
#if defined(APXINF_ATTENTION_FA2)
    apxinf::attention::check_cuda(cudaSetDevice(runtime->device));
    apxinf::attention::check_cuda(static_cast<cudaError_t>(
        apxinf::cuda_new::cutlass_ops::fa2_bf16_decode_splitkv_dynamic(
            query, key_cache, value_cache, output, workspace, seqused_device,
            static_cast<int>(key_capacity), scale,
            static_cast<cudaStream_t>(stream))));
#else
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "dynamic FA2 decode is not compiled");
#endif
  });
}
