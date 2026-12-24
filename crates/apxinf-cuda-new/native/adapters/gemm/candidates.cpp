#include "internal.h"

#include <cstdlib>

#ifdef APXINF_GEMM_CUTLASS
#include "../../kernels/cutlass/ops/gemm/gemm_nvfp4_sm100.h"
#endif

namespace apxinf::gemm {
namespace {

constexpr uint32_t kProviderCublas = 1;
constexpr uint32_t kProviderCublasLt = 2;
constexpr uint32_t kProviderCutlass = 3;
constexpr uint32_t kProviderCustom = 4;

bool supports_weight_only(const Spec& s) {
  return s.semantic == APXINF_GEMM_SEMANTIC_GEMM &&
      s.quantization == APXINF_GEMM_QUANT_BLOCK_SCALED_WEIGHT &&
      (s.a_dtype == APXINF_DTYPE_BF16 || s.a_dtype == APXINF_DTYPE_F16) && s.b_dtype == APXINF_DTYPE_E2M1_PAIR &&
      s.output_dtype == s.a_dtype && s.accumulation_dtype == APXINF_DTYPE_F32 &&
      s.b_layout == APXINF_GEMM_LAYOUT_NK && s.numerics == APXINF_GEMM_NUMERICS_DEFAULT &&
      s.sf_vec_size == 16 && s.m > 0 && s.n > 0 && s.k > 0 &&
      s.n % 128 == 0 && s.k % 64 == 0;
}
bool supports_weight_only_tiled(const Spec& s) {
  auto canonical = s;
  canonical.b_layout = APXINF_GEMM_LAYOUT_NK;
  if (s.a_dtype == APXINF_DTYPE_F16 && s.output_dtype == APXINF_DTYPE_F16) canonical.a_dtype=canonical.output_dtype=APXINF_DTYPE_BF16;
  return s.b_layout == APXINF_GEMM_LAYOUT_NVFP4_N128_K64 &&
      supports_weight_only(canonical) && s.alpha_is_unit && s.output_scale_is_unit;
}
bool supports_weight_only_stage_all(const Spec& s) {
  return supports_weight_only_tiled(s) && s.m == 1 && s.n == 248320 && s.k == 2048;
}
bool supports_weight_only_wmma(const Spec& s) {
  return supports_weight_only_tiled(s) && s.m == 4 && s.n == 248320 && s.k == 2048;
}
bool supports_weight_only_tiled_other(const Spec& s) {
  return supports_weight_only_tiled(s) && !supports_weight_only_stage_all(s) &&
      !supports_weight_only_wmma(s);
}
AlignmentRequirements weight_only_alignment(const Spec&) {
  AlignmentRequirements r{};
  r.a = 16; r.b = 16; r.b_block_scales = 2; r.b_scales = 4; r.output = 2;
  return r;
}
size_t weight_only_resources(const Spec&) { return 0; }
void weight_only_configurations(const Spec& s, std::vector<int>& configs) {
  configs.push_back(0);
  // Only a final one/two-row tile uses alternative K cooperation. Other
  // tiles share the same implementation, avoiding duplicate tuning work.
  const int tail = static_cast<int>(s.m % 4);
  if (tail != 1 && tail != 2) return;
  if ((tail == 1 && s.k % 256 == 0) ||
      (tail == 2 && s.k % 128 == 0)) configs.push_back(1);  // Swap four/eight lanes.
  if (s.k % 512 == 0) configs.push_back(2);  // Sixteen lanes, K512.
  if (s.k == 2048) configs.push_back(3);     // Eight lanes, fixed eight steps.
}


bool supports_vendor_math(const Spec& spec) {
  // Packed FP4 has no vendor BLAS path: cuBLAS would read the bytes as some
  // other dtype rather than fail, so exclude it by encoding, not by dtype
  // equality.
  if (spec.a_dtype == APXINF_DTYPE_E2M1_PAIR ||
      spec.b_dtype == APXINF_DTYPE_E2M1_PAIR ||
      spec.quantization == APXINF_GEMM_QUANT_NVFP4_BLOCK) {
    return false;
  }
  return spec.a_dtype == spec.b_dtype &&
         ((spec.a_dtype == APXINF_DTYPE_I8 &&
           spec.accumulation_dtype == APXINF_DTYPE_I32) ||
          (spec.a_dtype != APXINF_DTYPE_I8 &&
           spec.accumulation_dtype == APXINF_DTYPE_F32));
}

bool supports_cublas(const Spec& spec) {
  return spec.numerics != APXINF_GEMM_NUMERICS_PAIRWISE_BF16_ODD && supports_vendor_math(spec);
}

bool supports_vendor(const Spec& spec) {
  return spec.numerics == APXINF_GEMM_NUMERICS_DEFAULT &&
         supports_vendor_math(spec);
}

bool supports_cublaslt(const Spec& spec) {
  // CANONICAL carries the same bytes as KN; it only tells preparation not to
  // repack B in place.
  const bool vendor_layout =
      spec.b_layout == APXINF_GEMM_LAYOUT_KN ||
      spec.b_layout == APXINF_GEMM_LAYOUT_CANONICAL ||
      (spec.b_layout == APXINF_GEMM_LAYOUT_GATE_UP_INTERLEAVED_256 &&
       spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_SWIGLU);
  return vendor_layout && supports_vendor(spec);
}

bool supports_native_fp8(const Spec& spec) {
  return supports_vendor(spec) && spec.a_dtype == APXINF_DTYPE_E4M3 &&
         spec.quantization != APXINF_GEMM_QUANT_FP8_ROW_CHANNEL &&
         spec.k % 16 == 0 && spec.n % 16 == 0;
}

bool supports_native_fp4(const Spec& spec) {
#if CUDART_VERSION >= 12080
  const char* enabled = std::getenv("APXINF_GEMM_CUBLASLT_NVFP4");
  return enabled != nullptr && std::strcmp(enabled, "1") == 0 &&
         spec.semantic == APXINF_GEMM_SEMANTIC_GEMM &&
         spec.quantization == APXINF_GEMM_QUANT_NVFP4_BLOCK &&
         spec.a_dtype == APXINF_DTYPE_E2M1_PAIR &&
         spec.b_dtype == APXINF_DTYPE_E2M1_PAIR &&
         spec.output_dtype == APXINF_DTYPE_BF16 &&
         spec.accumulation_dtype == APXINF_DTYPE_F32 &&
         spec.sf_vec_size == 16 && spec.k % 64 == 0 &&
         spec.n % 16 == 0 && spec.output_scale_is_unit != 0;
#else
  return false;
#endif
}

AlignmentRequirements cublaslt_nvfp4_alignment(const Spec&) {
  AlignmentRequirements requirements{};
  requirements.a = 32;
  requirements.b = 32;
  requirements.a_block_scales = 16;
  requirements.b_block_scales = 16;
  requirements.output = 16;
  return requirements;
}

bool supports_native_fp8_bias(const Spec& spec) {
  return supports_native_fp8(spec) &&
         spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS &&
         spec.quantization == APXINF_GEMM_QUANT_FP8_UNIT_SCALE &&
         spec.output_scale_is_unit != 0;
}

bool supports_native_fp8_bias_residual(const Spec& spec) {
  return supports_native_fp8(spec) &&
         spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS_RESIDUAL &&
         spec.quantization == APXINF_GEMM_QUANT_FP8_UNIT_SCALE &&
         spec.output_dtype == APXINF_DTYPE_F16 &&
         spec.output_scale_is_unit != 0;
}

bool supports_native_fp8_bias_gelu(const Spec& spec) {
  return supports_native_fp8(spec) &&
         spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS_GELU &&
         spec.output_dtype == APXINF_DTYPE_E4M3 &&
         spec.quantization == APXINF_GEMM_QUANT_FP8_UNIT_SCALE;
}

bool supports_native_f16_bias(const Spec& spec) {
  return supports_cublaslt(spec) &&
         spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS &&
         spec.a_dtype == APXINF_DTYPE_F16 &&
         spec.b_dtype == APXINF_DTYPE_F16 &&
         spec.output_dtype == APXINF_DTYPE_F16 &&
         spec.quantization == APXINF_GEMM_QUANT_NONE &&
         spec.k % 2 == 0 && spec.n % 2 == 0 &&
         spec.alpha_is_unit != 0 && spec.output_scale_is_unit != 0 &&
         // The fused heuristic is only equivalent to the staged F32 projection
         // plus bias-before-cast when every binding meets the 256-byte contract
         // used to choose it.
         spec.a_alignment >= 256 && spec.b_alignment >= 256 &&
         spec.bias_alignment >= 256 && spec.output_alignment >= 256;
}

AlignmentRequirements vendor_alignment(const Spec&) {
  return {};
}

AlignmentRequirements cublaslt_alignment(const Spec&) {
  // Algorithms returned by the heuristic API may use vectorized accesses;
  // cuBLASLt does not accept the operand pointers when enumerating them, so a
  // conservative 16-byte contract is required for a reusable recipe.
  AlignmentRequirements requirements{};
  requirements.a = 16;
  requirements.b = 16;
  requirements.output = 16;
  requirements.residual = 16;
  return requirements;
}

AlignmentRequirements fused_f16_bias_alignment(const Spec& spec) {
  auto requirements = cublaslt_alignment(spec);
  // The Torch-compatible dense-linear recipe is selected with a 256-byte
  // minimum alignment; this is what selects the same split-K implementation as
  // aten::addmm on the target architecture.
  requirements.a = 256;
  requirements.b = 256;
  requirements.bias = 256;
  requirements.output = 256;
  return requirements;
}

#if defined(APXINF_GEMM_CUTLASS) || defined(APXINF_GEMM_CUTLASS_SM89) || \
    defined(APXINF_GEMM_CUTLASS_SM87_W8A8)
AlignmentRequirements cutlass_fp8_alignment(const Spec&) {
  AlignmentRequirements requirements{};
  requirements.a = 16;
  requirements.b = 16;
  requirements.output = 16;
  return requirements;
}

AlignmentRequirements cutlass_fp8_rowwise_alignment(const Spec& spec) {
  auto requirements = cutlass_fp8_alignment(spec);
  requirements.a_scales = alignof(float);
  requirements.b_scales = alignof(float);
  return requirements;
}

AlignmentRequirements cutlass_geglu_alignment(const Spec& spec) {
  AlignmentRequirements requirements{};
  if (spec.a_dtype == APXINF_DTYPE_E4M3) {
    requirements.a = 16;
    requirements.output = 8;
  } else {
    requirements.a = 32;
    requirements.output = 16;
  }
  return requirements;
}
#endif

#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
AlignmentRequirements cutlass_w8a8_alignment(const Spec&) {
  AlignmentRequirements requirements{};
  requirements.a = 16;
  requirements.b = 16;
  requirements.a_scales = alignof(float);
  requirements.b_scales = alignof(float);
  requirements.output = 16;
  return requirements;
}

bool supports_cutlass_w8a8(const Spec& spec) {
  return spec.semantic == APXINF_GEMM_SEMANTIC_GEMM &&
         spec.a_dtype == APXINF_DTYPE_I8 &&
         spec.b_dtype == APXINF_DTYPE_I8 &&
         spec.accumulation_dtype == APXINF_DTYPE_I32 &&
         spec.output_dtype == APXINF_DTYPE_BF16 &&
         spec.quantization == APXINF_GEMM_QUANT_W8A8_ROW_CHANNEL &&
         spec.b_is_immutable != 0 &&
         spec.k % 16 == 0 && spec.n % 8 == 0 &&
         spec.alpha_is_unit != 0 && spec.output_scale_is_unit != 0;
}

bool supports_cutlass_w8a8_m41_n6144_k1536(const Spec& spec) {
  return supports_cutlass_w8a8(spec) &&
         spec.b_layout == APXINF_GEMM_LAYOUT_NK && spec.m == 41 &&
         spec.n == 6144 && spec.k == 1536;
}

bool supports_cutlass_w8a8_bias_m41_n4608_k1536(const Spec& spec) {
  return spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS &&
         spec.a_dtype == APXINF_DTYPE_I8 && spec.b_dtype == APXINF_DTYPE_I8 &&
         spec.accumulation_dtype == APXINF_DTYPE_I32 &&
         spec.output_dtype == APXINF_DTYPE_BF16 &&
         spec.quantization == APXINF_GEMM_QUANT_W8A8_ROW_CHANNEL &&
         spec.b_is_immutable != 0 &&
         spec.b_layout == APXINF_GEMM_LAYOUT_NK && spec.m == 41 &&
         spec.n == 4608 && spec.k == 1536 && spec.alpha_is_unit != 0 &&
         spec.output_scale_is_unit != 0;
}

bool supports_cutlass_w8a8_bias_gelu_m41_n6144_k1536(const Spec& spec) {
  return spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS_GELU &&
         spec.a_dtype == APXINF_DTYPE_I8 && spec.b_dtype == APXINF_DTYPE_I8 &&
         spec.accumulation_dtype == APXINF_DTYPE_I32 &&
         spec.output_dtype == APXINF_DTYPE_BF16 &&
         spec.quantization == APXINF_GEMM_QUANT_W8A8_ROW_CHANNEL &&
         spec.b_is_immutable != 0 &&
         spec.b_layout == APXINF_GEMM_LAYOUT_NK && spec.m == 41 &&
         spec.n == 6144 && spec.k == 1536 && spec.alpha_is_unit != 0 &&
         spec.output_scale_is_unit != 0;
}
#endif

void one_configuration(const Spec&, std::vector<int>& configs) {
  configs.push_back(0);
}

void cublaslt_configurations(const Spec&,
                             std::vector<int>& configs) {
  for (int rank = 0; rank < 8; ++rank) {
    configs.push_back(rank);
  }
}

// The extended tile/custom-option sweep is a Cosmos Policy joint-latent
// optimization. It is gated on the plain-BF16 M=1764 token geometry that only
// that family produces: enumerating 72 more configurations for every family's
// BF16 GEMM would multiply first-run autotuning time, and re-tuning can land on
// algorithms whose FP32 accumulation order was never validated for those
// models. Heuristic ranks 0..7 therefore stay the only candidates elsewhere.
bool supports_extended_tiles(const Spec& spec) {
  return spec.a_dtype == APXINF_DTYPE_BF16 &&
         spec.b_dtype == APXINF_DTYPE_BF16 &&
         spec.output_dtype == APXINF_DTYPE_BF16 &&
         spec.accumulation_dtype == APXINF_DTYPE_F32 &&
         spec.quantization == APXINF_GEMM_QUANT_NONE &&
         spec.semantic == APXINF_GEMM_SEMANTIC_GEMM &&
         spec.m == 1764;
}

void cublaslt_plain_configurations(const Spec& spec, std::vector<int>& configs) {
  cublaslt_configurations(spec, configs);
  if (supports_extended_tiles(spec)) {
    // 0..7 retain their original heuristic-rank meaning. New configurations
    // encode 8 + 8 * heuristic_rank + custom_option (options 0..7).
    for (int configuration = 8; configuration < 72; ++configuration) {
      configs.push_back(configuration);
    }
#if CUDART_VERSION >= 13000
    // Algorithm 66, 128x224 tile, 2x1x1 cluster: all custom options.
    for (int configuration = 72; configuration < 80; ++configuration) {
      configs.push_back(configuration);
    }
#endif
  }
  // Configurations 80..82 (split-K 2/4/8) were measured monotonically slower
  // on the only shape that could select them (1.25x/1.44x/2.12x), so they are
  // not offered at all.
}

#ifdef APXINF_GEMM_CUTLASS
bool supports_cutlass_fp8(const Spec& spec) {
  // Keep the translated CUTLASS kernel on its original F16 contract.  Its
  // templated BF16 epilogue passes isolated synthetic checks, but cold
  // tuning can select tactics that either fault under repeated graph
  // preflight or drift badly on production inputs (cosine 0.9517 versus the
  // migration baseline).  cuBLASLt provides the stable BF16 candidate until
  // the CUTLASS BF16 family has a production-shape validation matrix.
  return spec.semantic == APXINF_GEMM_SEMANTIC_GEMM &&
         spec.a_dtype == APXINF_DTYPE_E4M3 &&
         spec.b_dtype == APXINF_DTYPE_E4M3 &&
         spec.output_dtype == APXINF_DTYPE_F16 &&
         spec.quantization == APXINF_GEMM_QUANT_FP8_UNIT_SCALE &&
         spec.n % 16 == 0 &&
         spec.k % 16 == 0 && spec.output_scale_is_unit != 0;
}

bool supports_cutlass_fp8_rowwise(const Spec& spec) {
  // Dynamic row/channel FP8: CUTLASS consumes the row and
  // channel scales in its epilogue, avoiding the generic GEMM + finish pass.
  // The kernel has no separate scalar-alpha or output-scale input.
  return (spec.semantic == APXINF_GEMM_SEMANTIC_GEMM ||
          spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_BIAS) &&
         spec.a_dtype == APXINF_DTYPE_E4M3 &&
         spec.b_dtype == APXINF_DTYPE_E4M3 &&
         spec.output_dtype == APXINF_DTYPE_BF16 &&
         spec.accumulation_dtype == APXINF_DTYPE_F32 &&
         spec.quantization == APXINF_GEMM_QUANT_FP8_ROW_CHANNEL &&
         spec.alpha_is_unit != 0 && spec.output_scale_is_unit != 0 &&
         spec.n % 16 == 0 && spec.k % 16 == 0;
}

void cutlass_fp8_rowwise_configurations(const Spec&,
                                         std::vector<int>& configs) {
  // These are the legacy CUTLASS rowwise tactics, now autotuned and persisted
  // through the regular GEMM candidate/recipe lifecycle.
  for (int tactic = 0; tactic < 15; ++tactic) {
    configs.push_back(tactic);
  }
}

bool supports_cutlass_fp8_geglu(const Spec& spec) {
  const bool exact_shape = (spec.m == 522 || spec.m == 533) &&
                           spec.n == 32768 && spec.k == 2048;
  return exact_shape && spec.a_dtype == APXINF_DTYPE_E4M3 &&
         spec.b_dtype == APXINF_DTYPE_E4M3 &&
         spec.output_dtype == APXINF_DTYPE_E4M3 &&
         spec.quantization == APXINF_GEMM_QUANT_FP8_UNIT_SCALE &&
         spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_GEGLU;
}

bool supports_cutlass_fp8_split_geglu(const Spec& spec) {
  // Three-view language prefill rows: 768 patches + 10 (T10) or 21 (T21)
  // suffix tokens. The provider is generic over M; the gate pins the tuned
  // production shapes.
  return (spec.m == 778 || spec.m == 789) && spec.n == 32768 &&
         spec.k == 2048 &&
         spec.a_dtype == APXINF_DTYPE_E4M3 &&
         spec.b_dtype == APXINF_DTYPE_E4M3 &&
         spec.output_dtype == APXINF_DTYPE_E4M3 &&
         spec.quantization == APXINF_GEMM_QUANT_FP8_UNIT_SCALE &&
         spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_GEGLU;
}

void split_geglu_configurations(const Spec&, std::vector<int>& configs) {
  for (int configuration = 0; configuration < 24; ++configuration) {
    configs.push_back(configuration);
  }
}

bool supports_cutlass_bf16_geglu(const Spec& spec) {
  const bool exact_shape = (spec.m == 522 || spec.m == 533) &&
                           spec.n == 32768 && spec.k == 2048;
  return exact_shape && spec.a_dtype == APXINF_DTYPE_BF16 &&
         spec.b_dtype == APXINF_DTYPE_BF16 &&
         spec.output_dtype == APXINF_DTYPE_BF16 &&
         // This kernel has no alpha epilogue at all, so a non-unit alpha is a
         // contract mismatch rather than a slower path.
         spec.alpha_is_unit != 0 && spec.output_scale_is_unit != 0 &&
         spec.quantization == APXINF_GEMM_QUANT_NONE &&
         spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_GEGLU;
}

bool supports_cutlass_bf16_swiglu_sm110(const Spec& spec) {
  const bool common =
      spec.a_dtype == APXINF_DTYPE_BF16 &&
      spec.b_dtype == APXINF_DTYPE_BF16 &&
      spec.output_dtype == APXINF_DTYPE_BF16 &&
      spec.accumulation_dtype == APXINF_DTYPE_F32 &&
      spec.alpha_is_unit != 0 && spec.output_scale_is_unit != 0 &&
      spec.quantization == APXINF_GEMM_QUANT_NONE &&
      spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_SWIGLU &&
      spec.b_layout == APXINF_GEMM_LAYOUT_GATE_UP_INTERLEAVED_256;
  // Qwen-drive: hidden 2560, intermediate 9216, M pinned at 3387 so the
  // epilogue's predicated tail is the only way to write it.
  const bool qwen_drive = spec.m == 3387 && spec.n == 18432 && spec.k == 2560;
  // MiniCPM5-2B: hidden 2048, intermediate 6144. Tile-aligned M only, which is
  // what lets the epilogue write in place and skip the staging copy.
  const bool minicpm5 = spec.m > 0 && spec.m % kCutlassBf16SwiGluTileM == 0 &&
                        spec.n == 12288 && spec.k == 2048;
  return common && (qwen_drive || minicpm5);
}

void cutlass_configurations(const Spec&,
                            std::vector<int>& configs) {
  for (int configuration = 0; configuration < 4; ++configuration) {
    configs.push_back(configuration);
  }
}

AlignmentRequirements cutlass_nvfp4_alignment(const Spec&) {
  AlignmentRequirements requirements{};
  // 32 stored bytes = 64 FP4 values, which is the operand alignment the
  // block-scaled mainloop requires.
  requirements.a = 32;
  requirements.b = 32;
  requirements.a_block_scales = 16;
  requirements.b_block_scales = 16;
  requirements.output = 16;
  return requirements;
}

bool supports_cutlass_nvfp4(const Spec& spec) {
  if (spec.semantic != APXINF_GEMM_SEMANTIC_GEMM ||
      spec.quantization != APXINF_GEMM_QUANT_NVFP4_BLOCK ||
      spec.a_dtype != APXINF_DTYPE_E2M1_PAIR ||
      spec.b_dtype != APXINF_DTYPE_E2M1_PAIR ||
      (spec.output_dtype != APXINF_DTYPE_BF16 && spec.output_dtype != APXINF_DTYPE_F16)) {
    return false;
  }
  // Tactic 0 carries the tightest shape constraints. Gating on it keeps every
  // enumerated configuration launchable, so a tuned winner can never be a
  // configuration that aborts the context at run time -- which on this device
  // is unrecoverable rather than merely slow.
  return apxinf::cuda_new::cutlass_ops::nvfp4_gemm_tactic_supported(
      0, static_cast<int>(spec.m), static_cast<int>(spec.n),
      static_cast<int>(spec.k), static_cast<int>(spec.sf_vec_size));
}

void cutlass_nvfp4_configurations(const Spec& spec, std::vector<int>& configs) {
  const int tactics = apxinf::cuda_new::cutlass_ops::nvfp4_gemm_tactic_count();
  for (int tactic = 0; tactic < tactics; ++tactic) {
    if (apxinf::cuda_new::cutlass_ops::nvfp4_gemm_tactic_supported(
            tactic, static_cast<int>(spec.m), static_cast<int>(spec.n),
            static_cast<int>(spec.k), static_cast<int>(spec.sf_vec_size))) {
      configs.push_back(tactic);
    }
  }
}

// One-CTA 128x128x128 avoids the cluster requirement of the tuned 2-CTA
// variants and also supports K divisible by 128 rather than only 256.
bool supports_cutlass_nvfp4_baseline(const Spec& spec) {
  return spec.semantic == APXINF_GEMM_SEMANTIC_GEMM &&
         spec.quantization == APXINF_GEMM_QUANT_NVFP4_BLOCK &&
         spec.a_dtype == APXINF_DTYPE_E2M1_PAIR &&
         spec.b_dtype == APXINF_DTYPE_E2M1_PAIR &&
         spec.output_dtype == APXINF_DTYPE_BF16 &&
         apxinf::cuda_new::cutlass_ops::nvfp4_gemm_tactic_supported(
             3, static_cast<int>(spec.m), static_cast<int>(spec.n),
             static_cast<int>(spec.k), static_cast<int>(spec.sf_vec_size));
}

void cutlass_nvfp4_baseline_configuration(const Spec&, std::vector<int>& configs) {
  configs.push_back(3);
}
#endif

#ifdef APXINF_GEMM_CUTLASS_SM89
bool supports_cutlass_bf16_geglu_sm89(const Spec& spec) {
  const bool exact_shape =
      (spec.m == 10 && spec.n == 8192 && spec.k == 1024) ||
      ((spec.m == 522 || spec.m == 533) && spec.n == 32768 && spec.k == 2048);
  return exact_shape && spec.a_dtype == APXINF_DTYPE_BF16 &&
         spec.b_dtype == APXINF_DTYPE_BF16 &&
         spec.output_dtype == APXINF_DTYPE_BF16 &&
         spec.alpha_is_unit != 0 && spec.output_scale_is_unit != 0 &&
         spec.quantization == APXINF_GEMM_QUANT_NONE &&
         spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_GEGLU;
}
#endif

}  // namespace

bool supports_weight_layout(const Implementation& implementation, const Spec& spec) {
  if (spec.b_layout == 0) return true;
  // cuBLAS is the layout-aware baseline for shape/semantic changes, except on
  // the K-major relu2 path: its launch has no NK branch, so admitting it there
  // would select a candidate that cannot read the committed weight. Scope the
  // exclusion to that pair so other non-canonical layouts keep their existing
  // candidate sets.
  if (implementation.provider_id == kProviderCublas) {
    return !(spec.semantic == APXINF_GEMM_SEMANTIC_GEMM_RELU2 &&
             spec.b_layout == APXINF_GEMM_LAYOUT_NK);
  }
  return static_cast<uint32_t>(implementation.weight_layout) == spec.b_layout;
}

bool supports_device(const Implementation& implementation,
                     int device,
                     std::string* reason) {
  cudaDeviceProp properties{};
  const auto status = cudaGetDeviceProperties(&properties, device);
  if (status != cudaSuccess) {
    if (reason != nullptr) {
      *reason = std::string("cannot query CUDA device: ") +
                cudaGetErrorString(status);
    }
    return false;
  }
  const int sm = properties.major * 10 + properties.minor;
  if ((implementation.supports == supports_weight_only ||
       implementation.supports == supports_weight_only_tiled_other ||
       implementation.supports == supports_weight_only_stage_all ||
       implementation.supports == supports_weight_only_wmma) &&
      sm != 101 && sm != 110) {
    if (reason != nullptr) *reason = "weight-only candidate requires SM101/SM110";
    return false;
  }
  const auto* target = compiled_target(sm);
  if (target == nullptr) {
    if (reason != nullptr) {
      *reason = "SM " + std::to_string(sm) +
                " is not present in this GEMM build";
    }
    return false;
  }
  if ((target->features & implementation.required_device_features) !=
      implementation.required_device_features) {
    if (reason != nullptr) {
      *reason = "SM " + std::to_string(sm) +
                " lacks a capability required by this candidate";
    }
    return false;
  }
  return true;
}

#ifdef APXINF_GEMM_CUTLASS
bool supports_exact_gelu(const Spec& s) {
  return s.semantic == APXINF_GEMM_SEMANTIC_GEMM_GELU_EXACT &&
      s.m==1764 && s.n==8192 && s.k==2048 &&
      s.a_dtype==APXINF_DTYPE_BF16 && s.b_dtype==APXINF_DTYPE_BF16 &&
      s.output_dtype==APXINF_DTYPE_BF16 && s.quantization==APXINF_GEMM_QUANT_NONE &&
      s.b_layout==APXINF_GEMM_LAYOUT_KN && s.alpha_is_unit && s.output_scale_is_unit &&
      s.numerics==APXINF_GEMM_NUMERICS_DEFAULT;
}
AlignmentRequirements exact_gelu_alignment(const Spec&) {
  AlignmentRequirements requirements{};
  requirements.a = 32;
  requirements.b = 32;
  requirements.output = 16;
  return requirements;
}
void exact_gelu_configurations(const Spec&,std::vector<int>& out) { for(int i=0;i<6;++i)out.push_back(i); }

bool supports_relu2(const Spec& s) {
  return s.semantic == APXINF_GEMM_SEMANTIC_GEMM_RELU2 &&
      s.m==1971 && s.n==9216 && s.k==2048 &&
      s.a_dtype==APXINF_DTYPE_BF16 && s.b_dtype==APXINF_DTYPE_BF16 &&
      s.output_dtype==APXINF_DTYPE_BF16 && s.quantization==APXINF_GEMM_QUANT_NONE &&
      s.b_layout==APXINF_GEMM_LAYOUT_KN && s.alpha_is_unit && s.output_scale_is_unit &&
      s.numerics==APXINF_GEMM_NUMERICS_DEFAULT;
}
// Only the K-major provider consumes the committed NK weight; the KN provider
// below keeps its existing contract for every other caller.
bool supports_relu2_kmajor(const Spec& s) {
  return s.semantic == APXINF_GEMM_SEMANTIC_GEMM_RELU2 &&
      s.m==1971 && s.n==9216 && s.k==2048 &&
      s.a_dtype==APXINF_DTYPE_BF16 && s.b_dtype==APXINF_DTYPE_BF16 &&
      s.output_dtype==APXINF_DTYPE_BF16 && s.quantization==APXINF_GEMM_QUANT_NONE &&
      s.b_layout==APXINF_GEMM_LAYOUT_NK && s.alpha_is_unit && s.output_scale_is_unit &&
      s.numerics==APXINF_GEMM_NUMERICS_DEFAULT;
}
AlignmentRequirements relu2_alignment(const Spec&) {
  AlignmentRequirements requirements{};
  requirements.a = 32;
  requirements.b = 32;
  requirements.output = 16;
  return requirements;
}
// Eager-sweep winners regress once captured in the policy graph, so the
// production recipe is pinned to the in-graph winner (256x192x64, 2SM,
// cluster 2x1). Re-tuning here would silently drop the measured gain.
void relu2_configurations(const Spec&, std::vector<int>& out) {
  out.push_back(4);
}

#endif
const ImplementationRegistry& registry(uint32_t semantic) {
  // Prefer precision-preserving baselines to avoid per-execution FP8 weight
  // expansion. cuBLAS remains the generic baseline for other contracts.
  static const ImplementationRegistry gemm_bias_gelu_entries = {
      {kProviderCublas, 1, 1, "cublas+custom-epilogue", WeightLayout::Canonical, 0, true, true, true,
       supports_cublas, vendor_alignment, cublas_resource_requirements,
       one_configuration, prepare_cublas, launch_cublas, destroy_cublas},
      {kProviderCublasLt, 1, 1, "cublasLt+custom-epilogue", WeightLayout::Canonical, 0, true, false, false,
       supports_cublaslt, cublaslt_alignment, cublaslt_resource_requirements,
       cublaslt_configurations, prepare_cublaslt, launch_cublaslt,
       destroy_cublaslt},
      {kProviderCublasLt, 3, 1, "cublasLt-native-fp8-gelu-bias", WeightLayout::Canonical,
       kDeviceFeatureNativeFp8, true, false, false,
       supports_native_fp8_bias_gelu, cublaslt_alignment,
       cublaslt_native_fp8_gelu_resource_requirements,
       cublaslt_configurations, prepare_cublaslt_native_fp8_gelu,
       launch_cublaslt, destroy_cublaslt},
#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
      {kProviderCutlass, 10, 1,
       "cutlass-w8a8-bias-gelu-m41-n6144-k1536-sm87", WeightLayout::NK, kDeviceFeatureCutlassSm87W8A8, true, true, false,
       supports_cutlass_w8a8_bias_gelu_m41_n6144_k1536,
       cutlass_w8a8_alignment, cutlass_w8a8_resource_requirements,
       one_configuration, prepare_cutlass_w8a8,
       launch_cutlass_w8a8_bias_gelu_m41_n6144_k1536, destroy_cutlass},
#endif
  };
  // Keep GEMM+bias as a separate L3 tuning domain even though its current L1
  // candidates happen to be the same vendor implementations.
  static const ImplementationRegistry gemm_bias_entries = {
      {kProviderCustom, 2, 1, "bf16-pairwise-round-odd", WeightLayout::NK, 0, true, true, false,
       supports_pairwise_bf16_bias, vendor_alignment, pairwise_bf16_resource_requirements,
       one_configuration, prepare_pairwise_bf16, launch_pairwise_bf16, destroy_pairwise_bf16},
      {kProviderCublas, 1, 1, "cublas+custom-epilogue", WeightLayout::Canonical, 0, true, true, true,
       supports_cublas, vendor_alignment, cublas_resource_requirements,
       one_configuration, prepare_cublas, launch_cublas, destroy_cublas},
      {kProviderCublasLt, 1, 1, "cublasLt+custom-epilogue", WeightLayout::Canonical, 0, true, false, false,
       supports_cublaslt, cublaslt_alignment, cublaslt_resource_requirements,
       cublaslt_configurations, prepare_cublaslt, launch_cublaslt,
       destroy_cublaslt},
      {kProviderCublasLt, 2, 1, "cublasLt-native-fp8-bias", WeightLayout::Canonical,
       kDeviceFeatureNativeFp8, true, false, false, supports_native_fp8_bias,
       cublaslt_alignment, cublaslt_native_fp8_resource_requirements,
       cublaslt_configurations, prepare_cublaslt_native_fp8, launch_cublaslt,
       destroy_cublaslt},
      {kProviderCublasLt, 6, 1, "cublasLt-native-f16-bias",
       WeightLayout::Canonical, 0, true, false, false,
       supports_native_f16_bias, fused_f16_bias_alignment,
       cublaslt_f16_bias_resource_requirements, one_configuration,
       prepare_cublaslt_f16_bias, launch_cublaslt, destroy_cublaslt},
#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
      {kProviderCutlass, 9, 1, "cutlass-w8a8-bias-m41-n4608-k1536-sm87", WeightLayout::NK, kDeviceFeatureCutlassSm87W8A8, true, true, false,
       supports_cutlass_w8a8_bias_m41_n4608_k1536,
       cutlass_w8a8_alignment, cutlass_w8a8_resource_requirements,
       one_configuration, prepare_cutlass_w8a8,
       launch_cutlass_w8a8_bias_m41_n4608_k1536, destroy_cutlass},
#endif
  };
  static const ImplementationRegistry gemm_bias_residual_entries = {
      {kProviderCublas, 1, 1, "cublas+custom-epilogue", WeightLayout::Canonical, 0, true, true, true,
       supports_cublas, vendor_alignment, cublas_resource_requirements,
       one_configuration, prepare_cublas, launch_cublas, destroy_cublas},
      {kProviderCublasLt, 1, 1, "cublasLt+custom-epilogue", WeightLayout::Canonical, 0, true, false, false,
       supports_cublaslt, cublaslt_alignment, cublaslt_resource_requirements,
       cublaslt_configurations, prepare_cublaslt, launch_cublaslt,
       destroy_cublaslt},
      {kProviderCublasLt, 3, 1, "cublasLt-native-fp8-bias-residual", WeightLayout::Canonical,
       kDeviceFeatureNativeFp8, true, false, false,
       supports_native_fp8_bias_residual, cublaslt_alignment,
       cublaslt_native_fp8_resource_requirements, cublaslt_configurations,
       prepare_cublaslt_native_fp8, launch_cublaslt, destroy_cublaslt},
  };
  static const ImplementationRegistry gemm_entries = {
      {kProviderCustom, 1, 2, "custom-block-scaled-weight-simt", WeightLayout::NK,
       0, true, true, false, supports_weight_only, weight_only_alignment,
       weight_only_resources, weight_only_configurations, prepare_weight_only,
       launch_weight_only, destroy_weight_only},
      {kProviderCustom, 2, 1, "custom-block-scaled-weight-stage-all", WeightLayout::Nvfp4N128K64,
       0, true, true, false, supports_weight_only_stage_all, weight_only_alignment,
       weight_only_resources, one_configuration, prepare_weight_only,
       launch_weight_only_tiled, destroy_weight_only},
      {kProviderCustom, 3, 1, "custom-block-scaled-weight-wmma", WeightLayout::Nvfp4N128K64,
       0, true, true, false, supports_weight_only_wmma, weight_only_alignment,
       weight_only_resources, one_configuration, prepare_weight_only,
       launch_weight_only_tiled, destroy_weight_only},
      {kProviderCustom, 4, 1, "custom-block-scaled-weight-tiled-simt", WeightLayout::Nvfp4N128K64,
       0, true, true, false, supports_weight_only_tiled_other, weight_only_alignment,
       weight_only_resources, one_configuration, prepare_weight_only,
       launch_weight_only_tiled, destroy_weight_only},
      {kProviderCublas, 1, 1, "cublas+custom-epilogue", WeightLayout::Canonical, 0, true, true, true,
       supports_cublas, vendor_alignment, cublas_resource_requirements,
       one_configuration, prepare_cublas, launch_cublas, destroy_cublas},
      {kProviderCublasLt, 1, 1, "cublasLt+custom-epilogue", WeightLayout::Canonical, 0, true, false, false,
       supports_cublaslt, cublaslt_alignment, cublaslt_resource_requirements,
       cublaslt_plain_configurations, prepare_cublaslt, launch_cublaslt,
       destroy_cublaslt},
      {kProviderCublasLt, 2, 1, "cublasLt-native-fp8+custom-epilogue", WeightLayout::Canonical,
       kDeviceFeatureNativeFp8, true, false, false, supports_native_fp8,
       cublaslt_alignment, cublaslt_native_fp8_resource_requirements,
       cublaslt_configurations, prepare_cublaslt_native_fp8, launch_cublaslt,
       destroy_cublaslt},
      {kProviderCublasLt, 3, 1, "cublasLt-native-nvfp4", WeightLayout::NK,
       kDeviceFeatureCutlassSm100, true, false, false, supports_native_fp4,
       cublaslt_nvfp4_alignment, cublaslt_native_fp4_resource_requirements,
       cublaslt_configurations, prepare_cublaslt_native_fp4, launch_cublaslt,
       destroy_cublaslt},
#ifdef APXINF_GEMM_CUTLASS
      {kProviderCutlass, 1, 1, "cutlass-fp8", WeightLayout::Canonical, kDeviceFeatureCutlassSm100,
       true, true, false,
       supports_cutlass_fp8, cutlass_fp8_alignment,
       cutlass_fp8_resource_requirements, cutlass_configurations,
       prepare_cutlass_fp8_gemm, launch_cutlass_fp8_gemm, destroy_cutlass},
      {kProviderCutlass, 7, 1, "cutlass-fp8-row-channel", WeightLayout::Canonical, kDeviceFeatureCutlassSm100, true, true, false,
       supports_cutlass_fp8_rowwise, cutlass_fp8_rowwise_alignment,
       cutlass_fp8_resource_requirements, cutlass_fp8_rowwise_configurations,
       prepare_cutlass_fp8_gemm, launch_cutlass_fp8_rowwise_gemm,
       destroy_cutlass},
      {kProviderCutlass, 4, 1, "cutlass-nvfp4-blockscaled", WeightLayout::NK, kDeviceFeatureCutlassSm100, true, true, false,
       supports_cutlass_nvfp4, cutlass_nvfp4_alignment,
       cutlass_nvfp4_resource_requirements, cutlass_nvfp4_configurations,
       prepare_cutlass_nvfp4, launch_cutlass_nvfp4, destroy_cutlass},
      {kProviderCutlass, 5, 1, "cutlass-nvfp4-baseline",
       WeightLayout::NK, kDeviceFeatureCutlassSm100, true, true, false,
       supports_cutlass_nvfp4_baseline, cutlass_nvfp4_alignment,
       cutlass_nvfp4_resource_requirements, cutlass_nvfp4_baseline_configuration,
       prepare_cutlass_nvfp4, launch_cutlass_nvfp4, destroy_cutlass},
#endif
#ifdef APXINF_GEMM_CUTLASS_SM87_W8A8
      {kProviderCutlass, 8, 1, "cutlass-w8a8-m41-n6144-k1536-sm87", WeightLayout::NK, kDeviceFeatureCutlassSm87W8A8, true, true, false,
       supports_cutlass_w8a8_m41_n6144_k1536, cutlass_w8a8_alignment,
       cutlass_w8a8_resource_requirements, one_configuration,
       prepare_cutlass_w8a8, launch_cutlass_w8a8_m41_n6144_k1536,
       destroy_cutlass},
      {kProviderCutlass, 6, 1, "cutlass-w8a8-sm87", WeightLayout::NK, kDeviceFeatureCutlassSm87W8A8, true, true, false,
       supports_cutlass_w8a8, cutlass_w8a8_alignment,
       cutlass_w8a8_resource_requirements, one_configuration,
       prepare_cutlass_w8a8, launch_cutlass_w8a8, destroy_cutlass},
#endif
  };
  static const ImplementationRegistry gemm_geglu_entries = {
      {kProviderCublas, 1, 2, "cublas+custom-epilogue", WeightLayout::Canonical, 0, true, true, true,
       supports_cublas, vendor_alignment, cublas_resource_requirements,
       one_configuration, prepare_cublas, launch_cublas, destroy_cublas},
      {kProviderCublasLt, 1, 2, "cublasLt+custom-epilogue", WeightLayout::Canonical, 0, true, false, false,
       supports_cublaslt, cublaslt_alignment, cublaslt_resource_requirements,
       cublaslt_configurations, prepare_cublaslt, launch_cublaslt,
       destroy_cublaslt},
      {kProviderCublasLt, 2, 1, "cublasLt-native-fp8+geglu", WeightLayout::Canonical,
       kDeviceFeatureNativeFp8, true, false, false,
       supports_native_fp8, cublaslt_alignment,
       cublaslt_native_fp8_resource_requirements, cublaslt_configurations,
       prepare_cublaslt_native_fp8, launch_cublaslt, destroy_cublaslt},
#ifdef APXINF_GEMM_CUTLASS
      {kProviderCutlass, 2, 2, "cutlass-dual-geglu", WeightLayout::GateUpInterleaved256,
       kDeviceFeatureCutlassSm100, true, true, false,
       supports_cutlass_fp8_geglu, cutlass_geglu_alignment,
       cutlass_geglu_resource_requirements, one_configuration,
       prepare_cutlass_geglu, launch_cutlass_fp8_geglu, destroy_cutlass},
      {kProviderCutlass, 5, 1, "cublasLt+cutlass-split-geglu", WeightLayout::Canonical,
       kDeviceFeatureCutlassSm100, true, false, false,
       supports_cutlass_fp8_split_geglu, cublaslt_alignment,
       cublaslt_split_geglu_resource_requirements, split_geglu_configurations,
       prepare_cublaslt_split_geglu, launch_cublaslt_split_geglu, destroy_cublaslt},
      {kProviderCutlass, 3, 2, "cutlass-bf16-dual-geglu", WeightLayout::GateUpInterleaved256,
       kDeviceFeatureCutlassSm100, true, true, false, supports_cutlass_bf16_geglu,
       cutlass_geglu_alignment, cutlass_geglu_resource_requirements,
       one_configuration, prepare_cutlass_geglu,
       launch_cutlass_bf16_geglu, destroy_cutlass},
#endif
#ifdef APXINF_GEMM_CUTLASS_SM89
      {kProviderCutlass, 4, 1, "cutlass-bf16-sm89-geglu", WeightLayout::GateUpAdjacent,
       kDeviceFeatureCutlassSm89Bf16Geglu, true, true, false,
       supports_cutlass_bf16_geglu_sm89, cutlass_geglu_alignment,
       cutlass_geglu_resource_requirements, one_configuration,
       prepare_cutlass_geglu_sm89, launch_cutlass_bf16_geglu_sm89,
       destroy_cutlass},
#endif
  };
  static const ImplementationRegistry gemm_swiglu_entries = {
      {kProviderCublas, 1, 1, "cublas+rounded-swiglu", WeightLayout::Canonical, 0, true, true, true,
       supports_cublas, vendor_alignment, cublas_resource_requirements,
       one_configuration, prepare_cublas, launch_cublas, destroy_cublas},
      {kProviderCublasLt, 1, 1, "cublasLt+rounded-swiglu", WeightLayout::Canonical, 0, true, false,
       false, supports_cublaslt, cublaslt_alignment,
       cublaslt_resource_requirements, cublaslt_configurations,
       prepare_cublaslt, launch_cublaslt, destroy_cublaslt},
#if defined(APXINF_GEMM_CUTLASS) && defined(APXINF_SEGMENTED_ATTENTION_SM110)
      {kProviderCutlass, 7, 1, "cutlass-bf16-swiglu-sm110", WeightLayout::GateUpInterleaved256, kDeviceFeatureFixedSm110, true, true, false,
       supports_cutlass_bf16_swiglu_sm110, cutlass_geglu_alignment,
       cutlass_bf16_swiglu_resource_requirements, one_configuration,
       prepare_cutlass_bf16_swiglu, launch_cutlass_bf16_swiglu,
       destroy_cutlass},
#endif
  };
  static const ImplementationRegistry exact_gelu_entries = {
      {kProviderCublas, 1, 1, "cublas+staged-exact-gelu", WeightLayout::Canonical, 0, true, true, true,
       supports_cublas, vendor_alignment, cublas_resource_requirements,
       one_configuration, prepare_cublas, launch_cublas, destroy_cublas},
#ifdef APXINF_GEMM_CUTLASS
      {kProviderCutlass, 11, 1, "cutlass-bf16-staged-exact-gelu", WeightLayout::Canonical,
       kDeviceFeatureFixedSm110, true, true, false, supports_exact_gelu,
       exact_gelu_alignment, exact_gelu_resource_requirements,
       exact_gelu_configurations, prepare_exact_gelu, launch_exact_gelu, destroy_exact_gelu},
      {kProviderCutlass, 12, 1, "cutlass-bf16-staged-exact-gelu-lut", WeightLayout::Canonical,
       kDeviceFeatureFixedSm110, true, true, false, supports_exact_gelu,
       exact_gelu_alignment, exact_gelu_lut_resource_requirements,
       exact_gelu_configurations, prepare_exact_gelu_lut, launch_exact_gelu,
       destroy_exact_gelu},
#endif
  };
  static const ImplementationRegistry relu2_entries = {
      {kProviderCublas, 1, 1, "cublas+staged-relu2", WeightLayout::Canonical, 0, true, true, true,
       supports_cublas, vendor_alignment, cublas_resource_requirements,
       one_configuration, prepare_cublas, launch_cublas, destroy_cublas},
#ifdef APXINF_GEMM_CUTLASS
      {kProviderCutlass, 13, 1, "cutlass-bf16-relu2", WeightLayout::Canonical,
       kDeviceFeatureFixedSm110, true, true, false, supports_relu2,
       relu2_alignment, relu2_resource_requirements,
       relu2_configurations, prepare_relu2, launch_relu2, destroy_relu2},
      // K-major UP: consumes the model-committed [N,K] weight directly, so it
      // is only eligible when the caller declares that layout.
      {kProviderCutlass, 14, 1, "cutlass-bf16-relu2-kmajor", WeightLayout::NK,
       kDeviceFeatureFixedSm110, true, true, false, supports_relu2_kmajor,
       relu2_alignment, relu2_kmajor_resource_requirements,
       one_configuration, prepare_relu2_kmajor, launch_relu2_kmajor,
       destroy_relu2_kmajor},
#endif
  };
  const ImplementationRegistry* selected = nullptr;
  switch (semantic) {
    case APXINF_GEMM_SEMANTIC_GEMM:
      selected = &gemm_entries;
      break;
    case APXINF_GEMM_SEMANTIC_GEMM_BIAS_GELU:
      selected = &gemm_bias_gelu_entries;
      break;
    case APXINF_GEMM_SEMANTIC_GEMM_GEGLU:
      selected = &gemm_geglu_entries;
      break;
    case APXINF_GEMM_SEMANTIC_GEMM_BIAS:
      selected = &gemm_bias_entries;
      break;
    case APXINF_GEMM_SEMANTIC_GEMM_BIAS_RESIDUAL:
      selected = &gemm_bias_residual_entries;
      break;
    case APXINF_GEMM_SEMANTIC_GEMM_GELU_EXACT:
      selected = &exact_gelu_entries;
      break;
    case APXINF_GEMM_SEMANTIC_GEMM_RELU2:
      selected = &relu2_entries;
      break;
    case APXINF_GEMM_SEMANTIC_GEMM_SWIGLU:
      selected = &gemm_swiglu_entries;
      break;
    default:
      throw Failure(APXINF_STATUS_INTERNAL_ERROR,
                    "unknown GEMM semantic registry");
  }
  const auto fallback_count = std::count_if(
      selected->begin(), selected->end(),
      [](const Implementation& implementation) {
        return implementation.fallback;
      });
  const auto expected_fallbacks = 1;
  if (fallback_count != expected_fallbacks) {
    throw Failure(APXINF_STATUS_INTERNAL_ERROR,
                  "GEMM semantic has an invalid baseline registry");
  }
  return *selected;
}

Execution::~Execution() {
  cudaSetDevice(device);
  if (implementation != nullptr && implementation->destroy != nullptr) {
    implementation->destroy(*this);
  }
}

std::unique_ptr<Execution> prepare(
    const Implementation& implementation, int configuration, const Spec& spec,
    const apxinf_gemm_policy_t& policy,
    const apxinf_gemm_bindings_t& bindings, int device, bool candidate_trial) {
  std::string device_reason;
  if (!supports_device(implementation, device, &device_reason)) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "candidate is incompatible with this device: " +
                      device_reason);
  }
  if (!implementation.supports(spec) || !supports_weight_layout(implementation, spec)) {
    throw Failure(APXINF_STATUS_UNSUPPORTED, "candidate contract mismatch");
  }
  if (!supports_alignment(implementation, spec)) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "candidate binding alignment mismatch");
  }
  if (policy.graph_safe && !implementation.graph_safe) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "candidate is not CUDA Graph safe");
  }
  if (policy.deterministic && !implementation.deterministic) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "candidate is not deterministic");
  }

  // Layout 0 is canonical: the provider may pack a private copy while
  // preparing, or the caller may have committed the layout in place (in which
  // case prepare is called with that layout and the provider binds B directly).
  const size_t required = implementation.resource_requirements(spec);
  if (required > policy.workspace_limit) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "workspace policy exceeded before allocation: requires at least " +
                      std::to_string(required) + " bytes");
  }

  auto execution = std::make_unique<Execution>();
  execution->spec = spec;
  execution->bindings = bindings;
  execution->configuration = configuration;
  execution->implementation = &implementation;
  execution->device = device;
  execution->candidate_trial = candidate_trial;
  execution->resource_limit = policy.workspace_limit;
  check_cuda(cudaSetDevice(device));
  implementation.prepare(*execution);
  if (execution->resource_bytes > policy.workspace_limit) {
    throw Failure(APXINF_STATUS_UNSUPPORTED, "workspace policy exceeded");
  }
  return execution;
}

std::unique_ptr<CandidateTrial> prepare_trial(
    const Implementation& implementation, int configuration, const Spec& spec,
    const apxinf_gemm_policy_t& policy,
    const apxinf_gemm_bindings_t& bindings, int device) {
  check_cuda(cudaSetDevice(device));
  const auto layout = static_cast<uint32_t>(implementation.weight_layout);
  const bool pack = spec.b_layout == 0 && layout != 4;
  const size_t bytes = pack
      ? static_cast<size_t>(spec.k * spec.n) * dtype_bytes(spec.b_dtype) : 0;
  if (bytes > policy.workspace_limit) {
    throw Failure(APXINF_STATUS_UNSUPPORTED, "trial packing exceeds workspace limit");
  }
  auto trial = std::make_unique<CandidateTrial>(bytes);
  auto trial_spec = spec;
  auto trial_bindings = bindings;
  if (pack) {
    pack_weight(spec, bindings, trial->weight.pointer, layout);
    check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(bindings.stream)));
    trial_spec.b_layout = layout;
    trial_bindings.b = trial->weight.pointer;
  }
  auto execution_policy = policy;
  execution_policy.workspace_limit -= bytes;
  trial->execution = prepare(implementation, configuration, trial_spec,
                             execution_policy, trial_bindings, device,
                             /*candidate_trial=*/true);
  trial->implementation = &implementation;
  trial->configuration = configuration;
  return trial;
}

}  // namespace apxinf::gemm

namespace {
bool test_create_called = false;

bool test_supports(const apxinf::gemm::Spec&) { return true; }
apxinf::gemm::AlignmentRequirements test_alignment(
    const apxinf::gemm::Spec&) {
  return {};
}
size_t test_resource_requirements(const apxinf::gemm::Spec&) { return 4096; }
void test_configs(const apxinf::gemm::Spec&, std::vector<int>& values) {
  values.push_back(0);
}
void test_create(apxinf::gemm::Execution&) {
  test_create_called = true;
}
void test_destroy(apxinf::gemm::Execution&) noexcept {}
cudaError_t test_launch(apxinf::gemm::Execution&) {
  return cudaSuccess;
}
}  // namespace

// Private regression hook: proves fixed resource requirements are rejected
// before provider construction (and therefore before provider allocation).
extern "C" int apxinf_gemm_test_resource_prefilter(int device) {
  using namespace apxinf::gemm;
  test_create_called = false;
  const Implementation implementation = {
      999,
      1,
      1,
      "resource-prefilter-test",
      WeightLayout::Canonical,
      0,
      true,
      true,
      false,
      test_supports,
      test_alignment,
      test_resource_requirements,
      test_configs,
      test_create,
      test_launch,
      test_destroy};
  Spec spec{};
  spec.semantic = APXINF_GEMM_SEMANTIC_GEMM;
  apxinf_gemm_policy_t policy{};
  policy.workspace_limit = 4095;
  apxinf_gemm_bindings_t bindings{};
  try {
    prepare(implementation, 0, spec, policy, bindings, device);
  } catch (const Failure& failure) {
    return failure.status == APXINF_STATUS_UNSUPPORTED && !test_create_called;
  }
  return 0;
}
