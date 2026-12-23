#include "internal.h"
#include "../../framework/strict_recipe.h"

#ifdef APXINF_GEMM_CUTLASS
#include "../../kernels/cutlass/ops/gemm/gemm_bf16_sm100.h"
#include "../../kernels/cutlass/ops/gemm/gemm_nvfp4_sm100.h"
#endif

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>

namespace {

using apxinf::gemm::Failure;
using apxinf::gemm::Recipe;
using apxinf::gemm::Execution;
bool valid_alignment_class(uint32_t alignment) {
  return alignment <= 256 &&
         (alignment == 0 || (alignment & (alignment - 1)) == 0);
}

void validate_recorded_alignment(const void* pointer, uint32_t alignment,
                                 const char* name) {
  if (pointer != nullptr &&
      (alignment == 0 ||
       reinterpret_cast<uintptr_t>(pointer) % alignment != 0)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  std::string(name) + " does not satisfy execution alignment");
  }
}

void validate_spec(const apxinf::gemm::Spec& spec) {
  if (spec.version != 10 ||
      spec.semantic > APXINF_GEMM_SEMANTIC_GEMM_RELU2 ||
      spec.a_dtype > APXINF_DTYPE_E2M1_PAIR ||
      spec.b_dtype > APXINF_DTYPE_E2M1_PAIR ||
      spec.accumulation_dtype > APXINF_DTYPE_I32 ||
      spec.output_dtype > APXINF_DTYPE_E4M3 ||
      spec.quantization > APXINF_GEMM_QUANT_BLOCK_SCALED_WEIGHT ||
      spec.numerics > APXINF_GEMM_NUMERICS_PAIRWISE_BF16_ODD || spec.m <= 0 ||
      spec.n <= 0 || spec.k <= 0 || spec.m > INT32_MAX ||
      spec.n > INT32_MAX || spec.k > INT32_MAX ||
      spec.alpha_is_unit > 1 || spec.output_scale_is_unit > 1 ||
      spec.b_is_immutable > 1 || (spec.b_layout > 6 || spec.b_layout == APXINF_GEMM_LAYOUT_INVALID)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid GEMM Spec");
  }
  if (spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_GELU_EXACT &&
      (spec.a_dtype != APXINF_DTYPE_BF16 || spec.b_dtype != APXINF_DTYPE_BF16 ||
       spec.output_dtype != APXINF_DTYPE_BF16 || spec.accumulation_dtype != APXINF_DTYPE_F32 ||
       spec.quantization != APXINF_GEMM_QUANT_NONE || spec.b_layout != APXINF_GEMM_LAYOUT_KN ||
       !spec.alpha_is_unit || !spec.output_scale_is_unit || spec.bias_alignment || spec.residual_alignment)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid staged exact GELU GEMM contract");
  }
  if (spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_RELU2 &&
      (spec.a_dtype != APXINF_DTYPE_BF16 || spec.b_dtype != APXINF_DTYPE_BF16 ||
       spec.output_dtype != APXINF_DTYPE_BF16 || spec.accumulation_dtype != APXINF_DTYPE_F32 ||
       spec.quantization != APXINF_GEMM_QUANT_NONE ||
       (spec.b_layout != APXINF_GEMM_LAYOUT_KN &&
        spec.b_layout != APXINF_GEMM_LAYOUT_NK) ||
       !spec.alpha_is_unit || !spec.output_scale_is_unit || spec.bias_alignment || spec.residual_alignment)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid staged relu2 GEMM contract");
  }
  if (spec.b_layout == APXINF_GEMM_LAYOUT_NVFP4_N128_K64 &&
      spec.quantization != APXINF_GEMM_QUANT_BLOCK_SCALED_WEIGHT) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "tiled NVFP4 layout requires weight-only GEMM");
  }
  if ((spec.b_layout == 2 &&
       (spec.n % 512 != 0 ||
        (spec.b_dtype != APXINF_DTYPE_BF16 && spec.b_dtype != APXINF_DTYPE_E4M3))) ||
      (spec.b_layout == 3 &&
       (spec.n % 2 != 0 || spec.b_dtype != APXINF_DTYPE_BF16))) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid committed GEMM weight layout");
  }
  for (uint32_t alignment : {
           spec.a_alignment, spec.b_alignment, spec.bias_alignment,
           spec.residual_alignment,
           spec.a_scales_alignment, spec.b_scales_alignment,
           spec.a_block_scales_alignment, spec.b_block_scales_alignment,
           spec.output_alignment}) {
    if (!valid_alignment_class(alignment)) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid GEMM binding alignment class");
    }
  }
  if (spec.a_alignment < apxinf::gemm::dtype_bytes(spec.a_dtype) ||
      spec.b_alignment < apxinf::gemm::dtype_bytes(spec.b_dtype) ||
      spec.output_alignment < apxinf::gemm::dtype_bytes(spec.output_dtype)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "GEMM binding violates dtype alignment");
  }
  if ((spec.a_dtype == APXINF_DTYPE_I8 ||
       spec.b_dtype == APXINF_DTYPE_I8) &&
      (spec.a_dtype != APXINF_DTYPE_I8 ||
       spec.b_dtype != APXINF_DTYPE_I8 ||
       spec.accumulation_dtype != APXINF_DTYPE_I32 ||
       spec.quantization != APXINF_GEMM_QUANT_W8A8_ROW_CHANNEL ||
       spec.output_dtype != APXINF_DTYPE_BF16 || spec.k > 131071 ||
       (spec.semantic != APXINF_GEMM_SEMANTIC_GEMM &&
        spec.semantic != APXINF_GEMM_SEMANTIC_GEMM_BIAS &&
        spec.semantic != APXINF_GEMM_SEMANTIC_GEMM_BIAS_GELU))) {
    throw Failure(APXINF_STATUS_UNSUPPORTED, "invalid INT8 GEMM contract");
  }
  if (spec.b_layout == APXINF_GEMM_LAYOUT_NK &&
      spec.quantization != APXINF_GEMM_QUANT_NONE &&
      spec.quantization != APXINF_GEMM_QUANT_W8A8_ROW_CHANNEL &&
      spec.quantization != APXINF_GEMM_QUANT_NVFP4_BLOCK &&
      spec.quantization != APXINF_GEMM_QUANT_BLOCK_SCALED_WEIGHT) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "output-major B requires plain, W8A8, or NVFP4 operands");
  }
  const bool swiglu =
      spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_SWIGLU;
  const bool gate_up_pairs =
      spec.b_layout == APXINF_GEMM_LAYOUT_GATE_UP_INTERLEAVED_256;
  // Layout 0 is an unprepared canonical weight; preparation selects and
  // commits the required encoding before the execution is bound. A committed
  // gate/up encoding may also feed a plain GEMM: the layout-aware cuBLAS
  // baseline decodes it, which is how one model weight crosses semantic
  // profiles.
  if (spec.b_layout != 0 && swiglu && !gate_up_pairs) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "GEMM+SwiGLU requires the gate/up-pair B layout");
  }
  if (spec.a_dtype != APXINF_DTYPE_I8 &&
      spec.accumulation_dtype != APXINF_DTYPE_F32) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "floating-point GEMM requires F32 accumulation");
  }
  if (spec.numerics == APXINF_GEMM_NUMERICS_PAIRWISE_BF16_ODD &&
      !apxinf::gemm::supports_pairwise_bf16_bias(spec)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid pairwise BF16 GEMM contract");
  }
  if (spec.numerics == APXINF_GEMM_NUMERICS_LEGACY_CUBLAS &&
      (spec.semantic != APXINF_GEMM_SEMANTIC_GEMM ||
       spec.quantization != APXINF_GEMM_QUANT_NONE ||
       (spec.b_layout != 0 && spec.b_layout != APXINF_GEMM_LAYOUT_KN &&
        spec.b_layout != APXINF_GEMM_LAYOUT_CANONICAL) ||
       spec.a_dtype != APXINF_DTYPE_BF16 ||
       spec.b_dtype != APXINF_DTYPE_BF16 ||
       spec.output_dtype != APXINF_DTYPE_BF16 ||
       spec.alpha_is_unit == 0 || spec.output_scale_is_unit == 0)) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "legacy cuBLAS numerics require unit-scale canonical BF16 GEMM");
  }
  if ((spec.quantization == APXINF_GEMM_QUANT_FP8_UNIT_SCALE ||
       spec.quantization == APXINF_GEMM_QUANT_FP8_ROW_CHANNEL) &&
      (spec.a_dtype != APXINF_DTYPE_E4M3 ||
       spec.b_dtype != APXINF_DTYPE_E4M3)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "FP8 quantization requires two E4M3 inputs");
  }
  if (spec.quantization == APXINF_GEMM_QUANT_NONE &&
      (spec.a_dtype == APXINF_DTYPE_E4M3 ||
       spec.a_dtype == APXINF_DTYPE_I8 ||
       spec.a_dtype == APXINF_DTYPE_E2M1_PAIR ||
       spec.a_dtype != spec.b_dtype)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "plain GEMM requires matching non-quantized inputs");
  }
  if (spec.quantization == APXINF_GEMM_QUANT_NVFP4_BLOCK) {
    if (spec.a_dtype != APXINF_DTYPE_E2M1_PAIR ||
        spec.b_dtype != APXINF_DTYPE_E2M1_PAIR ||
        spec.semantic != APXINF_GEMM_SEMANTIC_GEMM ||
        (spec.b_layout != 0 &&
         spec.b_layout != APXINF_GEMM_LAYOUT_NK)) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "NVFP4 quantization requires two packed E2M1 inputs");
    }
    if (spec.sf_vec_size == 0 || spec.k % spec.sf_vec_size != 0) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "NVFP4 K must be a multiple of the block size");
    }
  } else if (spec.quantization == APXINF_GEMM_QUANT_BLOCK_SCALED_WEIGHT) {
    if ((spec.a_dtype != APXINF_DTYPE_BF16 && spec.a_dtype != APXINF_DTYPE_F16) || spec.b_dtype != APXINF_DTYPE_E2M1_PAIR ||
        spec.output_dtype != spec.a_dtype || spec.accumulation_dtype != APXINF_DTYPE_F32 ||
        spec.semantic != APXINF_GEMM_SEMANTIC_GEMM ||
        (spec.b_layout != APXINF_GEMM_LAYOUT_NK && spec.b_layout != APXINF_GEMM_LAYOUT_NVFP4_N128_K64) ||
        spec.sf_vec_size != 16 || spec.k % 16 != 0 ||
        spec.a_scales_alignment != 0 || spec.a_block_scales_alignment != 0) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid weight-only block GEMM contract");
    }
  } else if (spec.a_dtype == APXINF_DTYPE_E2M1_PAIR ||
             spec.b_dtype == APXINF_DTYPE_E2M1_PAIR ||
             spec.sf_vec_size != 0) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "packed E2M1 operands require the NVFP4 contract");
  }
  if ((spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_GEGLU ||
       spec.semantic ==
           APXINF_GEMM_SEMANTIC_GEMM_SWIGLU) &&
      spec.n % 2 != 0) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "gated GEMM requires an even projection width");
  }
  if (spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_SWIGLU &&
      (spec.a_dtype != APXINF_DTYPE_BF16 ||
       spec.b_dtype != APXINF_DTYPE_BF16 ||
       spec.output_dtype != APXINF_DTYPE_BF16 || spec.n % 512 != 0 ||
       spec.alpha_is_unit == 0 || spec.output_scale_is_unit == 0 ||
       spec.quantization != APXINF_GEMM_QUANT_NONE)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid pair-interleaved BF16 SwiGLU contract");
  }
  if (apxinf::gemm::has_row_channel_scales(spec) &&
      (spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_GEGLU ||
       spec.semantic ==
           APXINF_GEMM_SEMANTIC_GEMM_SWIGLU)) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "rowwise gated GEMM is not implemented");
  }
  if (spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS_RESIDUAL &&
      (spec.quantization != APXINF_GEMM_QUANT_FP8_UNIT_SCALE ||
       spec.output_dtype != APXINF_DTYPE_F16)) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "GEMM+bias+residual requires unit-scale FP8 inputs "
                  "and F16 output");
  }
  constexpr int64_t kMaximumElementBytes = 4;
  if (spec.m > INT64_MAX / spec.n / kMaximumElementBytes ||
      spec.m > INT64_MAX / spec.k / kMaximumElementBytes ||
      spec.k > INT64_MAX / spec.n / kMaximumElementBytes) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "GEMM size overflow");
  }
}

void validate_policy(const apxinf_gemm_policy_t& policy) {
  if (policy.online_tune > 1 || policy.allow_fallback > 1 ||
      policy.graph_safe > 1 || policy.deterministic > 1) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid GEMM Policy");
  }
}

void validate_bindings(const apxinf::gemm::Spec& spec,
                       const apxinf_gemm_bindings_t& bindings,
                       bool require_output) {
  const bool needs_bias =
      spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS ||
      spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS_GELU;
  const bool allows_bias =
      needs_bias ||
      spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS_RESIDUAL;
  const bool needs_residual =
      spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS_RESIDUAL;
  const bool needs_scales =
      apxinf::gemm::has_row_channel_scales(spec);
  const bool needs_block_scales = apxinf::gemm::has_block_scales(spec);
  const bool weight_only = spec.quantization == APXINF_GEMM_QUANT_BLOCK_SCALED_WEIGHT;
  if (bindings.a == nullptr || bindings.b == nullptr ||
      (require_output && bindings.output == nullptr) ||
      (needs_bias && bindings.bias == nullptr) ||
      (needs_residual && bindings.residual == nullptr) ||
      (needs_scales &&
       (bindings.a_scales == nullptr || bindings.b_scales == nullptr)) ||
      (needs_block_scales && ((!weight_only && bindings.a_block_scales == nullptr) ||
                              bindings.b_block_scales == nullptr)) ||
      (weight_only && (bindings.b_scales == nullptr || bindings.a_scales != nullptr || bindings.a_block_scales != nullptr))) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "missing required GEMM bindings");
  }
  if (!needs_block_scales && (bindings.a_block_scales != nullptr ||
                              bindings.b_block_scales != nullptr)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "unexpected GEMM block scales");
  }
  if (!allows_bias && bindings.bias != nullptr) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "unexpected GEMM bias");
  }
  if (!needs_residual && bindings.residual != nullptr) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "unexpected GEMM residual");
  }
  if (!std::isfinite(bindings.alpha) ||
      !std::isfinite(bindings.output_scale) ||
      bindings.output_scale <= 0.0F) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid GEMM scale binding");
  }
  // The Spec only records whether each scale is unit. A binding that
  // contradicts that predicate would silently execute on a candidate selected
  // for the other case, so it is rejected instead.
  if ((bindings.alpha == 1.0F) != (spec.alpha_is_unit != 0) ||
      (bindings.output_scale == 1.0F) != (spec.output_scale_is_unit != 0)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "GEMM scale binding contradicts the Spec scale predicate");
  }
  if (bindings.b_is_immutable > 1 ||
      bindings.b_is_immutable != spec.b_is_immutable ||
      (bindings.b_is_immutable == 0 && bindings.b_version != 0)) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid GEMM immutable-weight identity");
  }
  validate_recorded_alignment(bindings.a, spec.a_alignment, "GEMM A binding");
  validate_recorded_alignment(bindings.b, spec.b_alignment, "GEMM B binding");
  validate_recorded_alignment(bindings.bias, spec.bias_alignment,
                              "GEMM bias binding");
  validate_recorded_alignment(bindings.residual, spec.residual_alignment,
                              "GEMM residual binding");
  validate_recorded_alignment(bindings.a_scales, spec.a_scales_alignment,
                              "GEMM A scales binding");
  validate_recorded_alignment(bindings.b_scales, spec.b_scales_alignment,
                              "GEMM B scales binding");
  validate_recorded_alignment(bindings.a_block_scales,
                              spec.a_block_scales_alignment,
                              "GEMM A block scales binding");
  validate_recorded_alignment(bindings.b_block_scales,
                              spec.b_block_scales_alignment,
                              "GEMM B block scales binding");
  validate_recorded_alignment(bindings.output, spec.output_alignment,
                              "GEMM output binding");
}

const apxinf::gemm::Implementation* find_implementation(const Recipe& recipe,
                                                        const apxinf::gemm::Spec& spec,
                                                        int device) {
  for (const auto& implementation :
       apxinf::gemm::registry(spec.semantic)) {
    if (implementation.provider_id == recipe.provider_id &&
        implementation.implementation_id == recipe.implementation_id &&
        implementation.implementation_version ==
            recipe.implementation_version &&
        apxinf::gemm::supports_device(implementation, device) &&
        implementation.supports(spec) &&
        apxinf::gemm::supports_weight_layout(implementation, spec)) {
      std::vector<int> configurations;
      implementation.enumerate_configs(spec, configurations);
      if (std::find(configurations.begin(), configurations.end(),
                    recipe.configuration) != configurations.end()) {
        return &implementation;
      }
    }
  }
  return nullptr;
}

// Exact recipes retain precedence. On a serving miss, only the M field may
// vary: the rest of the key still pins the build, hardware, dtypes, geometry,
// alignment and execution policy. The donor file is re-read through the normal
// hash/key validation before its configuration is tried on the actual M.
bool range_family(const std::string& key, std::string& family, int64_t& m) {
  if (key.rfind("gemm-recipe-v11|", 0) != 0) return false;
  const auto op = key.find("|op|");
  if (op == std::string::npos) return false;
  auto cursor = op + 4;
  for (int field = 0; field != 2; ++field) {
    cursor = key.find('|', cursor);
    if (cursor == std::string::npos) return false;
    ++cursor;
  }
  const auto end = key.find('|', cursor);
  if (end == std::string::npos || end == cursor) return false;
  const auto parsed = std::from_chars(key.data() + cursor, key.data() + end, m);
  if (parsed.ec != std::errc{} || parsed.ptr != key.data() + end || m <= 0)
    return false;
  family = key.substr(0, cursor) + key.substr(end);
  return true;
}

bool parse_recipe(const std::string& serialized, Recipe& recipe) {
  std::istringstream input(serialized);
  if (!(input >> recipe.provider_id >> recipe.implementation_id >>
        recipe.implementation_version >> recipe.configuration))
    return false;
  input >> std::ws;
  return input.eof();
}

void index_range_recipes(apxinf_runtime* runtime, const std::string& directory) {
  if (directory.empty() || runtime->gemm_range_recipes.count(directory) != 0)
    return;
  std::error_code error;
  if (!std::filesystem::is_directory(directory, error) || error) return;
  auto& index = runtime->gemm_range_recipes[directory];
  const auto add_key = [&index](std::string donor_key) {
    std::string family;
    int64_t donor_m = 0;
    if (range_family(donor_key, family, donor_m))
      index[family].emplace_back(donor_m, std::move(donor_key));
  };
  // Bundles may ship a sequential index so the first unusual prompt does not
  // have to open thousands of tiny files. Each chosen key is still validated
  // against its hashed recipe file before use.
  std::ifstream manifest(directory + "/gemm-range-index-v1.txt");
  if (manifest) {
    std::string donor_key;
    while (std::getline(manifest, donor_key)) add_key(std::move(donor_key));
    return;
  }
  std::filesystem::directory_iterator files(directory, error);
  if (error) return;
  for (auto it = files; it != std::filesystem::directory_iterator{};
       it.increment(error)) {
    if (error) break;
    const auto& file = *it;
    if (!file.is_regular_file(error) || error ||
        file.path().extension() != ".recipe") {
      error.clear();
      continue;
    }
    std::ifstream input(file.path());
    std::string donor_key;
    if (std::getline(input, donor_key)) add_key(std::move(donor_key));
  }
}

bool try_range_recipe(apxinf_runtime* runtime, const std::string& directory,
                      const std::string& key, const apxinf::gemm::Spec& spec,
                      const apxinf_gemm_policy_t& policy,
                      const apxinf_gemm_bindings_t& bindings, Recipe& selected,
                      std::unique_ptr<Execution>& execution,
                      std::string& source) {
  std::string family;
  int64_t requested_m = 0;
  if (!range_family(key, family, requested_m)) return false;
  index_range_recipes(runtime, directory);
  const auto directory_it = runtime->gemm_range_recipes.find(directory);
  if (directory_it == runtime->gemm_range_recipes.end()) return false;
  const auto family_it = directory_it->second.find(family);
  if (family_it == directory_it->second.end()) return false;

  std::vector<std::pair<int64_t, std::string>> donors = family_it->second;
  std::sort(donors.begin(), donors.end(), [requested_m](const auto& a,
                                                       const auto& b) {
    const auto da = std::llabs(a.first - requested_m);
    const auto db = std::llabs(b.first - requested_m);
    return da == db ? a.first < b.first : da < db;
  });
  const auto limit = std::max<int64_t>(256, requested_m / 8);
  size_t attempts = 0;
  for (const auto& [donor_m, donor_key] : donors) {
    if (donor_m == requested_m ||
        std::llabs(donor_m - requested_m) > limit || attempts++ >= 16)
      continue;
    const std::string serialized = apxinf::gemm::read_recipe(directory, donor_key);
    Recipe candidate{};
    if (!parse_recipe(serialized, candidate)) continue;
    const auto* implementation =
        find_implementation(candidate, spec, runtime->device);
    if (implementation == nullptr) continue;
    try {
      execution = apxinf::gemm::prepare(*implementation,
                                        candidate.configuration, spec, policy,
                                        bindings, runtime->device);
    } catch (const Failure&) {
      execution.reset();
      cudaGetLastError();
    }
    if (execution != nullptr) {
      selected = candidate;
      source = "range-recipe:M=" + std::to_string(donor_m);
      return true;
    }
  }
  return false;
}

std::unique_ptr<Execution> fallback(
    const apxinf::gemm::Spec& spec, const apxinf_gemm_policy_t& policy,
    const apxinf_gemm_bindings_t& bindings, int device, bool select_layout) {
  constexpr uint32_t kProviderCublasLt = 2;
  constexpr uint32_t kProviderCutlass = 3;
  const auto& implementations = apxinf::gemm::registry(spec.semantic);
  auto prepare_first_supported = [&](bool designated_only,
                                     uint32_t provider_id,
                                     const char* implementation_name = nullptr)
      -> std::unique_ptr<Execution> {
    for (const auto& implementation : implementations) {
      if ((designated_only && !implementation.fallback) ||
          (!designated_only && implementation.fallback) ||
          (provider_id != 0 && implementation.provider_id != provider_id) ||
          (implementation_name != nullptr &&
           std::strcmp(implementation.name, implementation_name) != 0) ||
          !apxinf::gemm::supports_device(implementation, device) ||
          (policy.graph_safe && !implementation.graph_safe) ||
          (policy.deterministic && !implementation.deterministic)) {
        continue;
      }
      auto prepared_spec = spec;
      if (select_layout && prepared_spec.b_layout == 0) {
        prepared_spec.b_layout =
            static_cast<uint32_t>(implementation.weight_layout);
      }
      if (!implementation.supports(prepared_spec) ||
          !apxinf::gemm::supports_weight_layout(implementation,
                                                prepared_spec)) {
        continue;
      }
      std::vector<int> configurations;
      implementation.enumerate_configs(prepared_spec, configurations);
      for (int configuration : configurations) {
        try {
          return apxinf::gemm::prepare(
              implementation, configuration, prepared_spec, policy, bindings,
              device);
        } catch (const Failure&) {
          cudaGetLastError();
        }
      }
    }
    return nullptr;
  };

  // Dynamic row/channel quantization needs the provider that consumes its
  // scale tensors in the mainloop/epilogue.  The generic cuBLAS baseline is
  // correct but several times slower, which makes a missing recipe a silent
  // model-level regression.
  // The validated Orin W8A8 baseline is cuBLASLt.  The fixed-shape CUTLASS
  // implementations remain regular candidates (and may be restored from an
  // exact recipe), but choosing them merely because a recipe is absent changes
  // GR00T's accumulated action numerics beyond its migration reference gate.
  if (spec.quantization == APXINF_GEMM_QUANT_W8A8_ROW_CHANNEL) {
    if (auto execution =
            prepare_first_supported(false, kProviderCublasLt)) {
      return execution;
    }
  }

  // FP16 bias GEMMs: the staged baseline path materializes an F32 projection
  // and then runs a second elementwise kernel per projection. Decode-shaped
  // projections pay that launch cost per layer, per step. The native cuBLASLt
  // bias epilogue has the same numerical contract (FP32 accumulate, bias added
  // before the single F16 rounding) and removes the second kernel; the F16
  // operator-level precision gate covers the numerics.
  if (spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS &&
      spec.a_dtype == APXINF_DTYPE_F16 && spec.b_dtype == APXINF_DTYPE_F16 &&
      spec.output_dtype == APXINF_DTYPE_F16 &&
      spec.quantization == APXINF_GEMM_QUANT_NONE) {
    if (auto execution = prepare_first_supported(
            false, kProviderCublasLt, "cublasLt-native-f16-bias")) {
      return execution;
    }
  }

  const bool prefer_cutlass =
      spec.quantization == APXINF_GEMM_QUANT_FP8_ROW_CHANNEL ||
      spec.quantization == APXINF_GEMM_QUANT_NVFP4_BLOCK;
  if (prefer_cutlass) {
    if (auto execution =
            prepare_first_supported(false, kProviderCutlass)) {
      return execution;
    }
  }

  if (auto execution = prepare_first_supported(true, 0)) {
    return execution;
  }
  // The designated cuBLAS baseline deliberately rejects packed formats such
  // as NVFP4. A recipe miss must still be runnable with online tuning disabled,
  // so use the first graph-safe candidate/configuration that supports the Spec
  // as the format-specific baseline. This performs no timing and persists no
  // recipe; normal warmup/autotune remains responsible for choosing the winner.
  if (auto execution = prepare_first_supported(false, 0)) {
    return execution;
  }
  throw Failure(APXINF_STATUS_UNSUPPORTED,
                "no GEMM fallback satisfies the Spec and Policy");
}

}  // namespace

extern "C" apxinf_status_t apxinf_gemm_prepare(
    apxinf_runtime_t runtime,
    const apxinf_gemm_spec_t* spec,
    const apxinf_gemm_policy_t* policy,
    const apxinf_gemm_bindings_t* bindings,
    apxinf_gemm_execution_t* output, uint32_t* weight_layout) {
  if (output != nullptr) {
    *output = nullptr;
  }
  return apxinf::gemm::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || policy == nullptr ||
        bindings == nullptr || output == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null GEMM execution argument");
    }
    apxinf::gemm::Spec normalized_spec{};
    static_cast<apxinf_gemm_spec_t&>(normalized_spec) = *spec;
    validate_spec(normalized_spec);
    if (normalized_spec.b_layout == 0 && weight_layout != nullptr &&
        bindings->b_is_immutable == 0) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "in-place weight preparation requires an immutable weight");
    }
    validate_policy(*policy);
    validate_bindings(normalized_spec, *bindings, true);
    cudaStreamCaptureStatus capture_status;
    apxinf::gemm::check_cuda(cudaStreamIsCapturing(
        static_cast<cudaStream_t>(bindings->stream),
        &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "prepare GEMM executions before graph capture");
    }

    apxinf::gemm::check_cuda(cudaSetDevice(runtime->device));
    const auto keys =
        apxinf::gemm::tuning_keys(normalized_spec, *policy, runtime->device);
    const std::string& key = keys.key;
    std::lock_guard<std::mutex> lock(runtime->gemm_mutex);
    const std::string cache_dir = policy->cache_dir != nullptr
        ? policy->cache_dir : runtime->default_cache_dir;

    Recipe recipe{};
    bool recipe_found = false;
    std::string source = "recipe";
    if (const auto cached = runtime->gemm_recipes.find(key);
        cached != runtime->gemm_recipes.end()) {
      recipe = cached->second;
      recipe_found = true;
      source = "memory-recipe";
    } else {
      const std::string serialized = apxinf::gemm::read_recipe(
          cache_dir, key);
      recipe_found = parse_recipe(serialized, recipe);
    }

    // Bind the selected layout, but do not modify model bytes until selection
    // and provider preparation have succeeded. Nothing is enqueued here.
    auto prepare_selected = [&](const apxinf::gemm::Implementation& implementation,
                                int configuration) {
      auto prepared_spec = normalized_spec;
      if (prepared_spec.b_layout == 0 && weight_layout != nullptr) {
        prepared_spec.b_layout = static_cast<uint32_t>(implementation.weight_layout);
      }
      const size_t packing_bytes =
          normalized_spec.b_layout == 0 && weight_layout != nullptr &&
                  prepared_spec.b_layout != APXINF_GEMM_LAYOUT_CANONICAL
              ? static_cast<size_t>(normalized_spec.k * normalized_spec.n) *
                    apxinf::gemm::dtype_bytes(normalized_spec.b_dtype)
              : 0;
      if (packing_bytes > policy->workspace_limit) {
        throw Failure(APXINF_STATUS_UNSUPPORTED, "weight packing exceeds workspace limit");
      }
      auto execution_policy = *policy;
      execution_policy.workspace_limit -= packing_bytes;
      return apxinf::gemm::prepare(implementation, configuration, prepared_spec,
                                  execution_policy, *bindings, runtime->device);
    };
    std::unique_ptr<Execution> execution;
    if (recipe_found) {
      if (const auto* implementation =
              find_implementation(recipe, normalized_spec, runtime->device)) {
        try {
          execution = prepare_selected(*implementation, recipe.configuration);
        } catch (const Failure&) {
          execution.reset();
          cudaGetLastError();
        }
        if (execution != nullptr) {
          runtime->gemm_recipes[key] = recipe;
        }
      }
    }

    for (const auto* compatible_key : {&keys.parent_key, &keys.legacy_key}) {
      if (execution != nullptr || compatible_key->empty()) continue;
      Recipe compatible{};
      if (parse_recipe(apxinf::gemm::read_recipe(cache_dir, *compatible_key),
                       compatible)) {
        if (const auto* implementation =
                find_implementation(compatible, normalized_spec,
                                    runtime->device)) {
          try {
            execution = apxinf::gemm::prepare(
                *implementation, compatible.configuration, normalized_spec,
                *policy, *bindings, runtime->device);
          } catch (const Failure&) {
            execution.reset();
            cudaGetLastError();
          }
          if (execution != nullptr) {
            recipe = compatible;
            source = "compatible-exact-recipe";
            runtime->gemm_recipes[key] = recipe;
          }
        }
      }
    }

    // Serving lengths vary independently of the GEMM's weight/precision
    // contract. Plain BF16 projections/router and block-scaled NVFP4 shared
    // experts may reuse an M-neighbor just like FP8 projections. Keep other
    // numerics and fused/other quantization paths out of this extension.
    const bool plain_range_contract =
        weight_layout == nullptr &&
        normalized_spec.semantic == APXINF_GEMM_SEMANTIC_GEMM &&
        normalized_spec.numerics == APXINF_GEMM_NUMERICS_DEFAULT &&
        normalized_spec.accumulation_dtype == APXINF_DTYPE_F32 &&
        ((normalized_spec.quantization == APXINF_GEMM_QUANT_NONE &&
          normalized_spec.a_dtype == APXINF_DTYPE_BF16 &&
          normalized_spec.b_dtype == APXINF_DTYPE_BF16 &&
          normalized_spec.output_dtype == APXINF_DTYPE_BF16) ||
         (normalized_spec.quantization == APXINF_GEMM_QUANT_NVFP4_BLOCK &&
          normalized_spec.output_dtype == APXINF_DTYPE_BF16 &&
          normalized_spec.sf_vec_size == 16));
    bool persist_recipe = false;
    if (execution == nullptr && !apxinf::framework::require_recipes() &&
        !runtime->allow_online_tune && policy->allow_fallback &&
        (normalized_spec.quantization == APXINF_GEMM_QUANT_FP8_UNIT_SCALE ||
         plain_range_contract)) {
      // A borrowed configuration is not an exact recipe. Recheck the cache
      // on the next prepare so a newly installed exact recipe keeps priority,
      // and a later strict request cannot consume the borrowed configuration.
      for (const auto* range_key : {&key, &keys.parent_key, &keys.legacy_key}) {
        if (execution != nullptr) break;
        if (!range_key->empty()) {
          try_range_recipe(runtime, cache_dir, *range_key, normalized_spec,
                           *policy, *bindings, recipe, execution, source);
        }
      }
    }
    if (execution == nullptr) {
      if (apxinf::framework::require_recipes()) {
        throw Failure(APXINF_STATUS_CACHE_MISS,
                      "strict recipe mode: GEMM recipe missing or not restorable: "
                      "M=" + std::to_string(normalized_spec.m) +
                      " N=" + std::to_string(normalized_spec.n) +
                      " K=" + std::to_string(normalized_spec.k) +
                      " key=" + key + " cache_dir=" + cache_dir);
      }
      if (runtime->allow_online_tune && policy->online_tune) {
        const Recipe tuned_recipe = apxinf::gemm::tune(
            normalized_spec, *policy, *bindings, runtime->device,
            source);
        const auto* implementation =
            find_implementation(tuned_recipe, normalized_spec, runtime->device);
        if (implementation == nullptr) {
          throw Failure(APXINF_STATUS_INTERNAL_ERROR,
                        "tuned GEMM Recipe is not restorable");
        }
        try {
          execution = prepare_selected(*implementation, tuned_recipe.configuration);
          recipe = tuned_recipe;
          persist_recipe = true;
        } catch (const Failure&) {
          execution.reset();
          cudaGetLastError();
          if (!policy->allow_fallback) {
            throw;
          }
          execution = fallback(normalized_spec, *policy, *bindings,
                               runtime->device, weight_layout != nullptr);
          source = "fallback-after-tune";
        }
      } else if (policy->allow_fallback) {
        execution = fallback(normalized_spec, *policy, *bindings,
                             runtime->device, weight_layout != nullptr);
        source = "fallback";
      } else {
        throw Failure(APXINF_STATUS_CACHE_MISS,
                      "GEMM recipe miss and tuning/fallback are disabled: "
                      "M=" + std::to_string(normalized_spec.m) +
                      " N=" + std::to_string(normalized_spec.n) +
                      " K=" + std::to_string(normalized_spec.k) +
                      " key=" + key + " cache_dir=" + cache_dir);
      }

      if (!persist_recipe) {
        recipe = {execution->implementation->provider_id,
                  execution->implementation->implementation_id,
                  execution->implementation->implementation_version,
                  execution->configuration};
      }
      if (persist_recipe) {
        runtime->gemm_recipes[key] = recipe;
        std::ostringstream serialized;
        serialized << recipe.provider_id << ' ' << recipe.implementation_id
                   << ' ' << recipe.implementation_version << ' '
                   << recipe.configuration;
        apxinf::gemm::write_recipe(
            cache_dir, key, serialized.str());
      }
    }

    if (normalized_spec.b_layout == 0 && weight_layout != nullptr) {
      apxinf::gemm::repack_weight_inplace(
          normalized_spec, *bindings,
          static_cast<uint32_t>(execution->implementation->weight_layout), *weight_layout);
      execution->spec.b_layout = *weight_layout;
    }

    execution->summary =
        std::string(execution->implementation->name) +
        " config=" + std::to_string(execution->configuration) +
        " workspace=" + std::to_string(execution->resource_bytes) +
        " source=" + source;
    // The per-attempt autotune report is otherwise only reachable from unit
    // tests inside the library crate, which is exactly where an integration
    // run cannot see it. APXINF_GEMM_REPORT=1 puts it on stderr.
    static const bool report = std::getenv("APXINF_GEMM_REPORT") != nullptr;
    if (report) {
      std::fprintf(stderr,
                   "[apxinf-gemm] sem=%u m=%lld n=%lld k=%lld a=%u b=%u "
                   "out=%u quant=%u alpha_unit=%u | %s\n",
                   normalized_spec.semantic,
                   static_cast<long long>(normalized_spec.m),
                   static_cast<long long>(normalized_spec.n),
                   static_cast<long long>(normalized_spec.k),
                   normalized_spec.a_dtype, normalized_spec.b_dtype,
                   normalized_spec.output_dtype, normalized_spec.quantization,
                   normalized_spec.alpha_is_unit,
                   execution->summary.c_str());
    }
    *output = reinterpret_cast<apxinf_gemm_execution_t>(execution.release());
  });
}

extern "C" apxinf_status_t apxinf_gemm_candidate_layouts(
    apxinf_runtime_t runtime, const apxinf_gemm_spec_t* spec,
    const apxinf_gemm_policy_t* policy, uint32_t* layouts) {
  if (layouts != nullptr) *layouts = 0;
  return apxinf::gemm::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || policy == nullptr || layouts == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid candidate layout query");
    }
    apxinf::gemm::Spec candidate_spec{};
    static_cast<apxinf_gemm_spec_t&>(candidate_spec) = *spec;
    candidate_spec.b_layout = 0;
    validate_spec(candidate_spec);
    validate_policy(*policy);
    for (const auto& implementation : apxinf::gemm::registry(candidate_spec.semantic)) {
      if (apxinf::gemm::supports_device(implementation, runtime->device) &&
          implementation.supports(candidate_spec) &&
          apxinf::gemm::supports_alignment(implementation, candidate_spec) &&
          (!policy->graph_safe || implementation.graph_safe) &&
          (!policy->deterministic || implementation.deterministic)) {
        *layouts |= 1u << static_cast<uint32_t>(implementation.weight_layout);
      }
    }
  });
}

extern "C" apxinf_status_t apxinf_gemm_get_choice(
    apxinf_gemm_execution_t source, apxinf_gemm_choice_t* choice) {
  return apxinf::gemm::abi_boundary([&] {
    const auto* execution = reinterpret_cast<const Execution*>(source);
    if (execution == nullptr || choice == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid GEMM choice query");
    }
    *choice = {execution->implementation->provider_id,
               execution->implementation->implementation_id,
               execution->implementation->implementation_version,
               execution->configuration, execution->spec.b_layout,
               execution->resource_limit};
  });
}

extern "C" apxinf_status_t apxinf_gemm_prepare_choice(
    apxinf_runtime_t runtime, const apxinf_gemm_spec_t* spec,
    const apxinf_gemm_policy_t* policy, const apxinf_gemm_bindings_t* bindings,
    const apxinf_gemm_choice_t* choice, apxinf_gemm_execution_t* output) {
  if (output != nullptr) *output = nullptr;
  return apxinf::gemm::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || policy == nullptr ||
        bindings == nullptr || choice == nullptr || output == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid GEMM choice binding");
    }
    apxinf::gemm::Spec normalized{};
    static_cast<apxinf_gemm_spec_t&>(normalized) = *spec;
    validate_spec(normalized);
    validate_policy(*policy);
    validate_bindings(normalized, *bindings, true);
    if (normalized.b_layout == 0 || normalized.b_layout != choice->weight_layout) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "GEMM choice layout mismatch");
    }
    apxinf::gemm::check_cuda(cudaSetDevice(runtime->device));
    cudaStreamCaptureStatus capture;
    apxinf::gemm::check_cuda(cudaStreamIsCapturing(
        static_cast<cudaStream_t>(bindings->stream), &capture));
    if (capture != cudaStreamCaptureStatusNone) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "bind GEMM choices before capture");
    }
    const Recipe recipe{choice->provider_id, choice->implementation_id,
                        choice->implementation_version, choice->configuration};
    const auto* implementation = find_implementation(recipe, normalized, runtime->device);
    if (implementation == nullptr) {
      throw Failure(APXINF_STATUS_UNSUPPORTED, "GEMM choice no longer supports the Spec");
    }
    auto binding_policy = *policy;
    binding_policy.workspace_limit = std::min<uint64_t>(
        binding_policy.workspace_limit, choice->resource_limit);
    auto execution = apxinf::gemm::prepare(*implementation, choice->configuration,
        normalized, binding_policy, *bindings, runtime->device);
    execution->summary = std::string(implementation->name) +
        " config=" + std::to_string(choice->configuration) +
        " workspace=" + std::to_string(execution->resource_bytes) +
        " source=profile-choice";
    *output = reinterpret_cast<apxinf_gemm_execution_t>(execution.release());
  });
}

extern "C" apxinf_status_t apxinf_gemm_enqueue(
    apxinf_gemm_execution_t handle) {
  return apxinf::gemm::abi_boundary([&] {
    auto* execution = reinterpret_cast<Execution*>(handle);
    if (execution == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null GEMM execution");
    }
    apxinf::gemm::check_cuda(cudaSetDevice(execution->device));
    apxinf::gemm::check_cuda(execution->implementation->enqueue(*execution));
  });
}

extern "C" void apxinf_gemm_destroy(apxinf_gemm_execution_t handle) {
  delete reinterpret_cast<Execution*>(handle);
}

extern "C" const char* apxinf_gemm_summary(
    apxinf_gemm_execution_t handle) {
  const auto* execution = reinterpret_cast<const Execution*>(handle);
  return execution != nullptr ? execution->summary.c_str()
                              : "null GEMM execution";
}

extern "C" uint64_t apxinf_gemm_nvfp4_scale_buffer_bytes(int64_t rows,
                                                         int64_t k,
                                                         uint32_t sf_vec_size) {
#ifdef APXINF_GEMM_CUTLASS
  if (rows <= 0 || k <= 0 || rows > INT32_MAX || k > INT32_MAX) return 0;
  return apxinf::cuda_new::cutlass_ops::nvfp4_scale_buffer_bytes(
      static_cast<int>(rows), static_cast<int>(k),
      static_cast<int>(sf_vec_size));
#else
  (void)rows;
  (void)k;
  (void)sf_vec_size;
  return 0;
#endif
}

extern "C" apxinf_status_t apxinf_gemm_nvfp4_pack_block_scales(
    const void* source_row_major, void* destination, int64_t rows, int64_t k,
    uint32_t sf_vec_size, apxinf_cuda_stream_t stream) {
#ifdef APXINF_GEMM_CUTLASS
  return apxinf::framework::abi_boundary([&] {
    if (source_row_major == nullptr || destination == nullptr || rows <= 0 ||
        k <= 0 || rows > INT32_MAX || k > INT32_MAX) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid NVFP4 block-scale packing arguments");
    }
    const int status = apxinf::cuda_new::cutlass_ops::nvfp4_scatter_block_scales(
        source_row_major, destination, static_cast<int>(rows),
        static_cast<int>(k), static_cast<int>(sf_vec_size),
        static_cast<cudaStream_t>(stream));
    if (status != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                    "NVFP4 block-scale packing failed with status " +
                        std::to_string(status));
    }
  });
#else
  (void)source_row_major;
  (void)destination;
  (void)rows;
  (void)k;
  (void)sf_vec_size;
  (void)stream;
  return APXINF_STATUS_UNSUPPORTED;
#endif
}

extern "C" apxinf_status_t apxinf_gemm_nvfp4_quantize_activation(
    const void* source_bf16, void* destination_packed,
    void* destination_scales, int64_t rows, int64_t k, uint32_t sf_vec_size,
    float input_scale, int32_t row_major_scales,
    apxinf_cuda_stream_t stream) {
#ifdef APXINF_GEMM_CUTLASS
  return apxinf::framework::abi_boundary([&] {
    if (source_bf16 == nullptr || destination_packed == nullptr ||
        destination_scales == nullptr || rows <= 0 || k <= 0 ||
        rows > INT32_MAX || k > INT32_MAX) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid NVFP4 activation quantization arguments");
    }
    const int status = apxinf::cuda_new::cutlass_ops::nvfp4_quantize_activation(
        source_bf16, destination_packed, destination_scales,
        static_cast<int>(rows), static_cast<int>(k),
        static_cast<int>(sf_vec_size), input_scale, row_major_scales,
        static_cast<cudaStream_t>(stream));
    if (status != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                    "NVFP4 activation quantization failed with status " +
                        std::to_string(status));
    }
  });
#else
  (void)source_bf16;
  (void)destination_packed;
  (void)destination_scales;
  (void)rows;
  (void)k;
  (void)sf_vec_size;
  (void)input_scale;
  (void)row_major_scales;
  (void)stream;
  return APXINF_STATUS_UNSUPPORTED;
#endif
}

extern "C" apxinf_status_t apxinf_gemm_nvfp4_quantize_rms_norm(
    const void* source_bf16, const void* norm_weight,
    void* destination_packed, void* destination_scales, int64_t rows,
    int64_t k, uint32_t sf_vec_size, float epsilon, float input_scale,
    int32_t row_major_scales, apxinf_cuda_stream_t stream) {
#ifdef APXINF_GEMM_CUTLASS
  return apxinf::framework::abi_boundary([&] {
    if (source_bf16 == nullptr || norm_weight == nullptr ||
        destination_packed == nullptr || destination_scales == nullptr ||
        rows <= 0 || k <= 0 || rows > INT32_MAX || k > INT32_MAX) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid fused RMSNorm quantization arguments");
    }
    const int status = apxinf::cuda_new::cutlass_ops::nvfp4_quantize_rms_norm(
        source_bf16, norm_weight, destination_packed, destination_scales,
        static_cast<int>(rows), static_cast<int>(k),
        static_cast<int>(sf_vec_size), epsilon, input_scale, row_major_scales,
        static_cast<cudaStream_t>(stream));
    if (status != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                    "fused RMSNorm quantization failed with status " +
                        std::to_string(status));
    }
  });
#else
  (void)source_bf16; (void)norm_weight; (void)destination_packed;
  (void)destination_scales; (void)rows; (void)k; (void)sf_vec_size;
  (void)epsilon; (void)input_scale; (void)row_major_scales; (void)stream;
  return APXINF_STATUS_UNSUPPORTED;
#endif
}

extern "C" apxinf_status_t apxinf_gemm_nvfp4_quantize_swiglu(
    const void* source_bf16, void* destination_packed,
    void* destination_scales, int64_t rows, int64_t k, uint32_t sf_vec_size,
    float input_scale, int32_t row_major_scales,
    apxinf_cuda_stream_t stream) {
#ifdef APXINF_GEMM_CUTLASS
  return apxinf::framework::abi_boundary([&] {
    if (source_bf16 == nullptr || destination_packed == nullptr ||
        destination_scales == nullptr || rows <= 0 || k <= 0 ||
        rows > INT32_MAX || k > INT32_MAX) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid fused SwiGLU quantization arguments");
    }
    const int status = apxinf::cuda_new::cutlass_ops::nvfp4_quantize_swiglu(
        source_bf16, destination_packed, destination_scales,
        static_cast<int>(rows), static_cast<int>(k),
        static_cast<int>(sf_vec_size), input_scale, row_major_scales,
        static_cast<cudaStream_t>(stream));
    if (status != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                    "fused SwiGLU quantization failed with status " +
                        std::to_string(status));
    }
  });
#else
  (void)source_bf16; (void)destination_packed; (void)destination_scales;
  (void)rows; (void)k; (void)sf_vec_size; (void)input_scale;
  (void)row_major_scales; (void)stream;
  return APXINF_STATUS_UNSUPPORTED;
#endif
}

extern "C" apxinf_status_t apxinf_gemm_nvfp4_swiglu(
    const void* activation, const void* weight,
    const void* activation_scales, const void* weight_scales,
    void* output, void* output_scales, const void* alpha,
    const void* input_global_scale, const void* down_inverse_global_scale,
    int64_t rows, int64_t n, int64_t k, apxinf_cuda_stream_t stream) {
#if defined(APXINF_GEMM_CUTLASS) && defined(APXINF_NVFP4_GEMM_SWIGLU)
  return apxinf::framework::abi_boundary([&] {
    if (activation == nullptr || weight == nullptr ||
        activation_scales == nullptr || weight_scales == nullptr ||
        output == nullptr || output_scales == nullptr || alpha == nullptr ||
        input_global_scale == nullptr || down_inverse_global_scale == nullptr ||
        rows != 2048 || n != 17408 || k != 5120 ||
        rows > INT32_MAX || n > INT32_MAX || k > INT32_MAX) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid fused NVFP4 dense SwiGLU arguments");
    }
    const int status = apxinf::cuda_new::cutlass_ops::nvfp4_gemm_swiglu(
        activation, weight, activation_scales, weight_scales, output,
        output_scales, alpha, input_global_scale, down_inverse_global_scale,
        /*workspace=*/nullptr, /*workspace_bytes=*/0, static_cast<int>(rows),
        static_cast<int>(n), static_cast<int>(k),
        static_cast<cudaStream_t>(stream));
    if (status != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                    "NVFP4 GEMM SwiGLU failed with status " +
                        std::to_string(status));
    }
  });
#else
  (void)activation; (void)weight; (void)activation_scales;
  (void)weight_scales; (void)output; (void)output_scales; (void)alpha;
  (void)input_global_scale; (void)down_inverse_global_scale;
  (void)rows; (void)n; (void)k; (void)stream;
  return APXINF_STATUS_UNSUPPORTED;
#endif
}

extern "C" uint64_t apxinf_gemm_execution_weight_prepack_count(
    apxinf_gemm_execution_t handle) {
  const auto* execution = reinterpret_cast<const Execution*>(handle);
  if (execution == nullptr || execution->implementation->provider_id != 3) {
    return 0;
  }
  return apxinf::gemm::cutlass_weight_prepack_count(*execution);
}

extern "C" apxinf_status_t apxinf_gemm_test_validate_candidates(
    apxinf_runtime_t runtime, const apxinf_gemm_spec_t* spec,
    const apxinf_gemm_policy_t* policy,
    const apxinf_gemm_bindings_t* bindings, const float* expected_output,
    uint64_t expected_output_len) {
  return apxinf::gemm::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || policy == nullptr ||
        bindings == nullptr || expected_output == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid candidate validation arguments");
    }
    apxinf::gemm::Spec normalized{};
    static_cast<apxinf_gemm_spec_t&>(normalized) = *spec;
    validate_spec(normalized);
    validate_policy(*policy);
    validate_bindings(normalized, *bindings, true);
    apxinf::gemm::check_cuda(cudaSetDevice(runtime->device));
    apxinf::gemm::validate_candidates(normalized, *policy, *bindings,
                                      runtime->device, expected_output,
                                      expected_output_len);
  });
}

// Private test hook used to select a provider for focused lifecycle tests.
extern "C" apxinf_status_t apxinf_gemm_test_seed_recipe(
    const apxinf_gemm_spec_t* spec,
    const apxinf_gemm_policy_t* policy,
    int device,
    uint32_t provider_id,
    uint32_t implementation_id,
    uint32_t implementation_version,
    int32_t configuration) {
  return apxinf::gemm::abi_boundary([&] {
    if (spec == nullptr || policy == nullptr || policy->cache_dir == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "invalid test recipe seed arguments");
    }
    apxinf::gemm::Spec normalized{};
    static_cast<apxinf_gemm_spec_t&>(normalized) = *spec;
    validate_spec(normalized);
    const Recipe recipe{provider_id, implementation_id,
                        implementation_version, configuration};
    if (find_implementation(recipe, normalized, device) == nullptr) {
      throw Failure(APXINF_STATUS_UNSUPPORTED,
                    "test recipe candidate is unavailable");
    }
    const auto keys =
        apxinf::gemm::tuning_keys(normalized, *policy, device);
    std::ostringstream serialized;
    serialized << provider_id << ' ' << implementation_id << ' '
               << implementation_version << ' ' << configuration;
    apxinf::gemm::write_recipe(policy->cache_dir, keys.key,
                               serialized.str());
  });
}

extern "C" uint64_t apxinf_gemm_scratch_bytes(apxinf_gemm_execution_t handle) {
  return handle == nullptr ? 0 : reinterpret_cast<Execution*>(handle)->scratch.bytes();
}
extern "C" apxinf_status_t apxinf_gemm_bind_scratch(
    apxinf_gemm_execution_t handle, void* buffer, uint64_t bytes) {
  return apxinf::framework::abi_boundary([&] {
    if (handle == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null scratch execution");
    }
    reinterpret_cast<Execution*>(handle)->scratch.bind(buffer, bytes);
  });
}
