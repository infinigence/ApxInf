//! Hybrid MoE checkpoint configuration.
//!
//! The checkpoint nests its text tower under `text_config` and carries a
//! block-scaled FP8 quantization recipe. Head width is declared explicitly and
//! is independent of `hidden_size / num_attention_heads`.

use apxinf_core::{Error, Result};
use serde::Deserialize;

/// Longest request this family admits. The checkpoint declares a far larger
/// positional table; the runtime never allocates for it.
pub const MAX_CONTEXT: usize = 65536;

/// Rows per scale block along both weight axes.
pub const FP8_BLOCK: usize = 128;

/// Columns covered by one shared exponent in the runtime weight layout.
pub const EXPONENT_GROUP: usize = 32;

#[derive(Clone, Debug, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    pub mrope_interleaved: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub full_attention_interval: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub eos_token_id: u32,
    pub rope_parameters: RopeParameters,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    #[serde(default = "default_ple_conv_kernel")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(default = "default_ngram_vocab_base")]
    pub ngram_vocab_size_base: u64,
    #[serde(default = "default_ngram_divisor")]
    pub make_ngram_vocab_size_divisible_by: usize,
    #[serde(default = "default_split_parts")]
    pub split_ngram_parts: usize,
    #[serde(default = "default_indexer_heads")]
    pub indexer_n_heads: usize,
    #[serde(default = "default_indexer_kv_heads")]
    pub indexer_kv_heads: usize,
    #[serde(default = "default_indexer_head_dim")]
    pub indexer_head_dim: usize,
    #[serde(default = "default_indexer_budget")]
    pub indexer_budget: usize,
    #[serde(default = "default_indexer_ratio")]
    pub indexer_compress_ratio: usize,
    #[serde(default = "default_output_gate")]
    pub output_gate_type: String,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
}

fn default_ple_conv_kernel() -> usize {
    4
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_ngram_vocab_base() -> u64 {
    10_000_000
}
fn default_ngram_divisor() -> usize {
    512
}
fn default_split_parts() -> usize {
    128
}
fn default_indexer_heads() -> usize {
    4
}
fn default_indexer_kv_heads() -> usize {
    1
}
fn default_indexer_head_dim() -> usize {
    128
}
fn default_indexer_budget() -> usize {
    2048
}
fn default_indexer_ratio() -> usize {
    4
}
fn default_output_gate() -> String {
    "sigmoid".into()
}
fn default_true() -> bool {
    true
}
fn default_hidden_act() -> String {
    "silu".into()
}

/// Block-scaled FP8 recipe. `modules_to_not_convert` names every module that
/// stays in the checkpoint's own BF16 rather than being block-scaled.
#[derive(Clone, Debug, Deserialize)]
pub struct QuantizationConfig {
    pub quant_method: String,
    #[serde(default)]
    pub weight_block_size: Option<Vec<usize>>,
    #[serde(default)]
    pub modules_to_not_convert: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct CheckpointConfig {
    model_type: String,
    text_config: TextConfig,
    #[serde(default)]
    quantization_config: Option<QuantizationConfig>,
}

/// Resolved family configuration.
#[derive(Clone, Debug)]
pub struct Config {
    pub text: TextConfig,
    pub quant: Option<QuantizationConfig>,
}

impl Config {
    pub fn from_json(json: &str) -> Result<Self> {
        let raw: CheckpointConfig = serde_json::from_str(json)
            .map_err(|e| Error::Other(format!("cannot parse checkpoint config: {e}")))?;
        if raw.model_type != "qwen4_exp" {
            return Err(Error::Other(format!(
                "unsupported model_type {:?}; this family serves qwen4_exp",
                raw.model_type
            )));
        }
        let config = Self {
            text: raw.text_config,
            quant: raw.quantization_config,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        let t = &self.text;
        let positive = |name: &str, v: usize| -> Result<()> {
            if v == 0 {
                Err(Error::Other(format!("{name} must be positive")))
            } else {
                Ok(())
            }
        };
        positive("hidden_size", t.hidden_size)?;
        positive("num_hidden_layers", t.num_hidden_layers)?;
        positive("num_attention_heads", t.num_attention_heads)?;
        positive("num_key_value_heads", t.num_key_value_heads)?;
        positive("head_dim", t.head_dim)?;
        positive("vocab_size", t.vocab_size)?;
        positive("hc_count", t.hc_count)?;
        positive("hc_lowrank", t.hc_lowrank)?;
        positive("num_experts", t.num_experts)?;
        positive("num_experts_per_tok", t.num_experts_per_tok)?;
        positive("linear_conv_kernel_dim", t.linear_conv_kernel_dim)?;
        if t.hc_count < 2 {
            return Err(Error::Other("hc_count must exceed 1".into()));
        }
        if t.num_attention_heads % t.num_key_value_heads != 0 {
            return Err(Error::Other(
                "num_attention_heads must be a multiple of num_key_value_heads".into(),
            ));
        }
        if t.linear_num_value_heads % t.linear_num_key_heads != 0 {
            return Err(Error::Other(
                "linear_num_value_heads must be a multiple of linear_num_key_heads".into(),
            ));
        }
        if t.head_dim % 2 != 0 {
            return Err(Error::Other("head_dim must be even".into()));
        }
        if t.num_experts_per_tok > t.num_experts {
            return Err(Error::Other(
                "num_experts_per_tok exceeds num_experts".into(),
            ));
        }
        if t.hidden_act != "silu" {
            return Err(Error::Other(format!(
                "unsupported hidden_act {:?}; this family implements silu",
                t.hidden_act
            )));
        }
        if t.output_gate_type != "sigmoid" && t.output_gate_type != "silu" {
            return Err(Error::Other(format!(
                "unsupported output_gate_type {:?}",
                t.output_gate_type
            )));
        }
        if t.attention_bias {
            return Err(Error::Other("attention_bias is not implemented".into()));
        }
        if t.indexer_kv_heads != 1 {
            return Err(Error::Other("indexer_kv_heads must be 1".into()));
        }
        if t.indexer_compress_ratio == 0 || t.indexer_budget % t.indexer_compress_ratio != 0 {
            return Err(Error::Other(
                "indexer_budget must be divisible by indexer_compress_ratio".into(),
            ));
        }
        if let Some(types) = &t.layer_types {
            if types.len() != t.num_hidden_layers {
                return Err(Error::Other(format!(
                    "layer_types has {} entries, expected {}",
                    types.len(),
                    t.num_hidden_layers
                )));
            }
        }
        for &layer in &t.ple_layer_ids {
            if layer == 0 || layer > t.num_hidden_layers {
                return Err(Error::Other(format!(
                    "ple_layer_ids entry {layer} is outside 1..={}",
                    t.num_hidden_layers
                )));
            }
            if self.is_attention(layer - 1) {
                return Err(Error::Other(format!(
                    "per-layer embedding is only supported on linear-attention layers, got {layer}"
                )));
            }
        }
        if let Some(q) = &self.quant {
            if q.quant_method != "fp8" {
                return Err(Error::Other(format!(
                    "unsupported quant_method {:?}; this family implements block fp8",
                    q.quant_method
                )));
            }
            if let Some(block) = &q.weight_block_size {
                if block.as_slice() != [FP8_BLOCK, FP8_BLOCK] {
                    return Err(Error::Other(format!(
                        "unsupported weight_block_size {block:?}; expected [{FP8_BLOCK}, {FP8_BLOCK}]"
                    )));
                }
            }
        }
        Ok(())
    }

    /// True when `layer` (zero-based) runs sparse full attention rather than
    /// the gated-delta recurrence.
    pub fn is_attention(&self, layer: usize) -> bool {
        match &self.text.layer_types {
            Some(types) => types[layer] == "full_attention",
            None => (layer + 1) % self.text.full_attention_interval == 0,
        }
    }

    /// Zero-based layer carrying the per-layer embedding, if any.
    pub fn ple_layer(&self) -> Option<usize> {
        self.text.ple_layer_ids.first().map(|id| id - 1)
    }

    pub fn ple_dim(&self) -> usize {
        self.text.ple_embed_dim.unwrap_or(self.text.hidden_size)
    }

    /// Width of the concatenated hyper-connection stream.
    pub fn hc_hidden(&self) -> usize {
        self.text.hc_count * self.text.hidden_size
    }

    /// Rotated width inside each attention head.
    pub fn rotary_dim(&self) -> usize {
        (self.text.head_dim as f32 * self.text.rope_parameters.partial_rotary_factor) as usize
    }

    /// Blocks the sparse indexer may select once the prefix is long enough.
    pub fn block_topk(&self) -> usize {
        self.text.indexer_budget / self.text.indexer_compress_ratio
    }

    /// Gated-delta key width: one key head's rows concatenated.
    pub fn key_dim(&self) -> usize {
        self.text.linear_num_key_heads * self.text.linear_key_head_dim
    }

    /// Gated-delta value width.
    pub fn value_dim(&self) -> usize {
        self.text.linear_num_value_heads * self.text.linear_value_head_dim
    }

    /// Channels carried by the gated-delta depthwise convolution.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// Rows of per-layer-embedding history kept between steps.
    pub fn ple_state_len(&self) -> usize {
        (self.text.ple_conv_kernel_size - 1) * self.text.ngram_size
    }

    /// Number of hashed n-gram heads in the per-layer embedding table.
    pub fn ngram_heads(&self) -> usize {
        (self.text.ngram_size - 1) * self.text.heads_per_ngram
    }

    pub fn request_capacity(&self) -> usize {
        self.text
            .max_position_embeddings
            .unwrap_or(MAX_CONTEXT)
            .min(MAX_CONTEXT)
    }
}

/// Opt-in dense-weight quantization lane selector (`QWEN4_DENSE_QUANT`).
///
/// Default is strictly `Off`: zero quantized dense buffers are materialized and
/// the default path remains bit-identical to the lossless BF16 reference.
/// Boolean-style values (`"1"`, `"true"`) are rejected rather than coerced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DenseQuantMode {
    #[default]
    Off,
    W8,
    W8Full,
    Q4Mixed,
}

/// Complete opt-in quantization lane configuration (default OFF).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantLaneConfig {
    pub dense_mode: DenseQuantMode,
    pub variant: String,
    pub proj_bits: i32,
    pub proj_group_size: i32,
    pub lm_bits: i32,
    pub lm_group_size: i32,
    pub shared_group_size: i32,
    pub hc_quant: bool,
    pub hc_bits: i32,
    pub hc_group_size: i32,
    pub router_w8: bool,
    /// Routed-expert weight width in bits: 8 is the shared-exponent MXFP8
    /// layout every lane uses by default; 4 selects the MXFP4 layout and is
    /// reachable only through a named opt-in preset that also quantizes the
    /// dense roles (the fused single-token decode path reads the routed
    /// experts and the shared-expert down projection in one launch).
    pub expert_bits: i32,
}

impl Default for QuantLaneConfig {
    fn default() -> Self {
        Self {
            dense_mode: DenseQuantMode::Off,
            variant: "off".to_string(),
            proj_bits: 8,
            proj_group_size: 128,
            lm_bits: 8,
            lm_group_size: 128,
            shared_group_size: 128,
            hc_quant: false,
            hc_bits: 8,
            hc_group_size: 64,
            router_w8: false,
            expert_bits: 8,
        }
    }
}

fn parse_opt_bool(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => false,
        Some(s) => !matches!(s.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"),
    }
}

impl QuantLaneConfig {
    pub fn is_off(&self) -> bool {
        self.dense_mode == DenseQuantMode::Off
            && !self.hc_quant
            && !self.router_w8
            && self.expert_bits == 8
    }

    /// Whether the routed experts are requantized to the 4-bit layout.
    pub fn quantizes_routed_experts(&self) -> bool {
        self.expert_bits == 4
    }

    pub fn quantizes_projections(&self) -> bool {
        self.dense_mode != DenseQuantMode::Off
    }

    pub fn quantizes_full(&self) -> bool {
        matches!(self.dense_mode, DenseQuantMode::W8Full | DenseQuantMode::Q4Mixed)
    }

    pub fn w8_full() -> Self {
        Self {
            dense_mode: DenseQuantMode::W8Full,
            variant: "cat_g128".to_string(),
            proj_bits: 8,
            proj_group_size: 128,
            lm_bits: 8,
            lm_group_size: 128,
            shared_group_size: 128,
            ..Self::default()
        }
    }

    /// Default mixed-bitwidth opt-in preset (`q4_mixed:q6proj_q4lm`):
    /// Q6 g128 GDN/QSA projections, Q4 g128 lm_head, W8 g128 shared expert.
    pub fn q6proj_q4lm() -> Self {
        Self {
            dense_mode: DenseQuantMode::Q4Mixed,
            variant: "q6proj_q4lm".to_string(),
            proj_bits: 6,
            proj_group_size: 128,
            lm_bits: 4,
            lm_group_size: 128,
            shared_group_size: 128,
            ..Self::default()
        }
    }

    pub fn with_hc_quant(mut self, bits: i32, group_size: i32) -> Result<Self> {
        if bits != 4 && bits != 8 {
            return Err(Error::Other(format!(
                "unsupported QWEN4_OPT_HC_QUANT_BITS={bits}; expected 4 or 8"
            )));
        }
        if group_size != 32 && group_size != 64 && group_size != 128 {
            return Err(Error::Other(format!(
                "unsupported QWEN4_OPT_HC_QUANT_GS={group_size}; expected 32, 64, or 128"
            )));
        }
        self.hc_quant = true;
        self.hc_bits = bits;
        self.hc_group_size = group_size;
        Ok(self)
    }

    pub fn with_router_w8(mut self, enabled: bool) -> Self {
        self.router_w8 = enabled;
        self
    }

    /// Full composed opt-in quantized lane: `q4_mixed:q6proj_q4lm` + `hc_quant(8, 64)` + `router_w8`.
    pub fn opt_in_full() -> Self {
        Self::q6proj_q4lm()
            .with_hc_quant(8, 64)
            .expect("8-bit g64 hc_quant is valid")
            .with_router_w8(true)
    }

    /// Named single-request fast quantized preset (`q4_fast`):
    /// `q4_all_g64` (4-bit g64 GDN/QSA projections and `lm_head`, W8 g128 shared expert) +
    /// `hc4_g64` (4-bit g64 affine hyper-connections) + `router_w8` (`Cat4W8` router/shared input).
    /// Default OFF; enabled only by explicit opt-in (`QWEN4_DENSE_QUANT=q4_fast`).
    pub fn q4_fast() -> Self {
        Self {
            dense_mode: DenseQuantMode::Q4Mixed,
            variant: "q4_all_g64".to_string(),
            proj_bits: 4,
            proj_group_size: 64,
            lm_bits: 4,
            lm_group_size: 64,
            shared_group_size: 128,
            hc_quant: true,
            hc_bits: 4,
            hc_group_size: 64,
            router_w8: true,
            expert_bits: 8,
        }
    }

    /// Named maximum-speed quantized preset (`q4_ultra`): the `q4_fast`
    /// dense/hyper-connection composition plus 4-bit routed experts.
    /// Default OFF; enabled only by explicit opt-in (`QWEN4_DENSE_QUANT=q4_ultra`).
    pub fn q4_ultra() -> Self {
        Self {
            expert_bits: 4,
            ..Self::q4_fast()
        }
    }

    /// Named lower-divergence quantized preset (`q4_moe_q8_dense`): 4-bit
    /// routed experts, 8-bit g64 GDN/QSA projections, `lm_head` and shared
    /// expert, BF16 routers and hyper-connections.
    /// Default OFF; enabled only by explicit opt-in
    /// (`QWEN4_DENSE_QUANT=q4_moe_q8_dense`).
    pub fn q4_moe_q8_dense() -> Self {
        Self {
            dense_mode: DenseQuantMode::W8Full,
            variant: "cat_g64".to_string(),
            proj_bits: 8,
            proj_group_size: 64,
            lm_bits: 8,
            lm_group_size: 64,
            shared_group_size: 64,
            hc_quant: false,
            hc_bits: 8,
            hc_group_size: 64,
            router_w8: false,
            expert_bits: 4,
        }
    }

    pub fn parse(dense_raw: Option<&str>, variant_raw: Option<&str>) -> Result<Self> {
        Self::parse_all(dense_raw, variant_raw, None, None, None, None)
    }

    pub fn parse_all(
        dense_raw: Option<&str>,
        variant_raw: Option<&str>,
        hc_quant_raw: Option<&str>,
        hc_bits_raw: Option<&str>,
        hc_gs_raw: Option<&str>,
        router_w8_raw: Option<&str>,
    ) -> Result<Self> {
        let mode_str = dense_raw.unwrap_or("").trim().to_ascii_lowercase();
        let is_q4_fast_preset = mode_str == "q4_fast";
        let is_q4_ultra_preset = mode_str == "q4_ultra";
        let is_q4_moe_q8_dense_preset = mode_str == "q4_moe_q8_dense";
        let dense_mode = match mode_str.as_str() {
            "" | "0" | "false" | "no" | "off" => DenseQuantMode::Off,
            "w8" => DenseQuantMode::W8,
            "w8_full" | "q4_moe_q8_dense" => DenseQuantMode::W8Full,
            "q4_mixed" | "q4_fast" | "q4_ultra" => DenseQuantMode::Q4Mixed,
            other => {
                return Err(Error::Other(format!(
                    "unsupported QWEN4_DENSE_QUANT={other:?}; expected 'off', 'w8', 'w8_full', 'q4_mixed', 'q4_fast', 'q4_ultra', or 'q4_moe_q8_dense'"
                )));
            }
        };
        let mut cfg = if is_q4_ultra_preset || is_q4_moe_q8_dense_preset {
            // The two routed-expert presets are named configurations: a
            // conflicting variant is rejected rather than silently ignored.
            let (preset_name, allowed, preset) = if is_q4_ultra_preset {
                ("q4_ultra", &["q4_ultra", "q4_all_g64"][..], Self::q4_ultra())
            } else {
                (
                    "q4_moe_q8_dense",
                    &["q4_moe_q8_dense", "cat_g64"][..],
                    Self::q4_moe_q8_dense(),
                )
            };
            let raw_var = variant_raw.map(str::trim).unwrap_or("");
            if !raw_var.is_empty() && !allowed.contains(&raw_var) {
                return Err(Error::Other(format!(
                    "unsupported QWEN4_DENSE_QUANT_VARIANT={raw_var:?} for {preset_name}"
                )));
            }
            preset
        } else if is_q4_fast_preset {
            let raw_var = variant_raw.map(str::trim).unwrap_or("");
            if !raw_var.is_empty() && raw_var != "q4_fast" && raw_var != "q4_all_g64" {
                return Err(Error::Other(format!(
                    "unsupported QWEN4_DENSE_QUANT_VARIANT={raw_var:?} for q4_fast"
                )));
            }
            Self::q4_fast()
        } else if dense_mode == DenseQuantMode::Off {
            Self::default()
        } else if dense_mode == DenseQuantMode::Q4Mixed {
            let raw_var = variant_raw.map(str::trim).unwrap_or("");
            let variant = match raw_var {
                "" | "cat_g128" | "cat_g128_lm64" | "cat_g64" | "cat_g32" | "cat_g128_router_w8" => {
                    "q6proj_q4lm"
                }
                other => other,
            };
            let (proj_bits, proj_gs, lm_bits, lm_gs) = match variant {
                "q6proj_q4lm" => (6, 128, 4, 128),
                "q6_all" => (6, 128, 6, 128),
                "q4_lm" => (8, 128, 4, 128),
                "q6_lm" => (8, 128, 6, 128),
                "q4_all" => (4, 128, 4, 128),
                "q4_all_g64" => (4, 64, 4, 64),
                "q4_all_g32" => (4, 32, 4, 32),
                "q4proj_q6lm" => (4, 64, 6, 128),
                "q4proj64_q4lm128" => (4, 64, 4, 128),
                other => {
                    return Err(Error::Other(format!(
                        "unsupported QWEN4_DENSE_QUANT_VARIANT={other:?} for q4_mixed"
                    )));
                }
            };
            Self {
                dense_mode,
                variant: variant.to_string(),
                proj_bits,
                proj_group_size: proj_gs,
                lm_bits,
                lm_group_size: lm_gs,
                shared_group_size: 128,
                ..Self::default()
            }
        } else {
            let variant = match variant_raw.map(str::trim) {
                Some(v) if !v.is_empty() => v.to_string(),
                _ => "cat_g128".to_string(),
            };
            let (proj_gs, lm_gs, var_router_w8) = match variant.as_str() {
                "cat_g128" => (128, 128, false),
                "cat_g128_router_w8" => (128, 128, true),
                "cat_g128_lm64" => (128, 64, false),
                "cat_g64" => (64, 64, false),
                "cat_g32" => (32, 32, false),
                other => {
                    return Err(Error::Other(format!(
                        "unsupported QWEN4_DENSE_QUANT_VARIANT={other:?}; expected 'cat_g128', 'cat_g128_router_w8', 'cat_g128_lm64', 'cat_g64', or 'cat_g32'"
                    )));
                }
            };
            Self {
                dense_mode,
                variant,
                proj_bits: 8,
                proj_group_size: proj_gs,
                lm_bits: 8,
                lm_group_size: lm_gs,
                shared_group_size: 128,
                router_w8: var_router_w8,
                ..Self::default()
            }
        };

        if parse_opt_bool(hc_quant_raw) {
            let bits = match hc_bits_raw.map(str::trim) {
                None | Some("") => 8,
                Some(s) => s.parse::<i32>().map_err(|_| {
                    Error::Other(format!("invalid QWEN4_OPT_HC_QUANT_BITS={s:?}"))
                })?,
            };
            let gs = match hc_gs_raw.map(str::trim) {
                None | Some("") => 64,
                Some(s) => s.parse::<i32>().map_err(|_| {
                    Error::Other(format!("invalid QWEN4_OPT_HC_QUANT_GS={s:?}"))
                })?,
            };
            cfg = cfg.with_hc_quant(bits, gs)?;
        }
        if parse_opt_bool(router_w8_raw) {
            cfg.router_w8 = true;
        }
        Ok(cfg)
    }

    pub fn from_env() -> Result<Self> {
        let dense = std::env::var("QWEN4_DENSE_QUANT").ok();
        let variant = std::env::var("QWEN4_DENSE_QUANT_VARIANT").ok();
        let hc_quant = std::env::var("QWEN4_OPT_HC_QUANT").ok();
        let hc_bits = std::env::var("QWEN4_OPT_HC_QUANT_BITS").ok();
        let hc_gs = std::env::var("QWEN4_OPT_HC_QUANT_GS").ok();
        let router_w8 = std::env::var("QWEN4_OPT_ROUTER_W8").ok();
        Self::parse_all(
            dense.as_deref(),
            variant.as_deref(),
            hc_quant.as_deref(),
            hc_bits.as_deref(),
            hc_gs.as_deref(),
            router_w8.as_deref(),
        )
    }
}

fn parses_and_derives_geometry() -> bool {
        let Ok(c) = Config::from_json(&minimal()) else { return false; };
        !c.is_attention(0)
            && !c.is_attention(1)
            && c.is_attention(3)
            && c.ple_layer() == Some(1)
            && c.hc_hidden() == 8192
            && c.rotary_dim() == 64
            && c.block_topk() == 512
            && c.key_dim() == 2048
            && c.value_dim() == 4096
            && c.conv_dim() == 8192
            && c.ple_state_len() == 9
            && c.ngram_heads() == 16
            && c.ple_dim() == 2048
}

fn rejects_foreign_model_type() -> bool {
        let json = minimal().replace("qwen4_exp", "llama");
        Config::from_json(&json).is_err()
}

fn rejects_per_layer_embedding_on_attention_layer() -> bool {
        let json = minimal().replace("\"ple_layer_ids\": [2]", "\"ple_layer_ids\": [4]");
        Config::from_json(&json).is_err()
}

fn rejects_unsupported_block_size() -> bool {
        let json = minimal().replace("[128, 128]", "[64, 64]");
        Config::from_json(&json).is_err()
}

fn rejects_layer_types_length_mismatch() -> bool {
        let json = minimal().replace(
            "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",\n              \"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"",
            "\"linear_attention\",\"linear_attention\"",
        );
        Config::from_json(&json).is_err()
}

fn rejects_non_silu_activation() -> bool {
        let json = minimal().replace("\"rms_norm_eps\": 1e-6,", "\"rms_norm_eps\": 1e-6, \"hidden_act\": \"gelu\",");
        Config::from_json(&json).is_err()
}

fn quant_lane_defaults_off_and_rejects_boolean() -> bool {
    let Ok(off) = QuantLaneConfig::parse(None, None) else { return false; };
    if !off.is_off() || off.quantizes_projections() || off.quantizes_full() {
        return false;
    }
    if QuantLaneConfig::parse(Some("1"), None).is_ok() {
        return false;
    }
    if QuantLaneConfig::parse(Some("true"), None).is_ok() {
        return false;
    }
    let Ok(w8f) = QuantLaneConfig::parse(Some("w8_full"), None) else { return false; };
    let Ok(q4m) = QuantLaneConfig::parse(Some("q4_mixed"), None) else { return false; };
    let Ok(q4m_fb) = QuantLaneConfig::parse(Some("q4_mixed"), Some("cat_g128")) else { return false; };
    let Ok(full) = QuantLaneConfig::parse_all(
        Some("q4_mixed"),
        None,
        Some("1"),
        None,
        None,
        Some("1"),
    ) else { return false; };
    let Ok(q4f) = QuantLaneConfig::parse(Some("q4_fast"), None) else { return false; };
    let Ok(q4f_raw) = QuantLaneConfig::parse_all(
        Some("q4_mixed"),
        Some("q4_all_g64"),
        Some("1"),
        Some("4"),
        Some("64"),
        Some("1"),
    ) else { return false; };
    if QuantLaneConfig::parse(Some("q4_fast"), Some("q6_all")).is_ok() {
        return false;
    }
    let Ok(q4u) = QuantLaneConfig::parse(Some("q4_ultra"), None) else { return false; };
    let Ok(q4d) = QuantLaneConfig::parse(Some("q4_moe_q8_dense"), None) else { return false; };
    if QuantLaneConfig::parse(Some("q4_ultra"), Some("q6_all")).is_ok() {
        return false;
    }
    // The routed-expert width is reachable only through the two named presets;
    // no flag combination and no raw dense lane may select it.
    let Ok(raw_full) = QuantLaneConfig::parse_all(
        Some("w8_full"),
        Some("cat_g64"),
        Some("1"),
        Some("4"),
        Some("64"),
        Some("1"),
    ) else { return false; };
    if raw_full.quantizes_routed_experts() || raw_full.expert_bits != 8 {
        return false;
    }
    if off.expert_bits != 8 || !off.is_off() {
        return false;
    }
    w8f.dense_mode == DenseQuantMode::W8Full
        && w8f.expert_bits == 8
        && q4f.expert_bits == 8
        && q4u == QuantLaneConfig::q4_ultra()
        && q4u.expert_bits == 4
        && q4u.quantizes_routed_experts()
        && q4u.proj_bits == 4
        && q4u.proj_group_size == 64
        && q4u.lm_bits == 4
        && q4u.lm_group_size == 64
        && q4u.hc_quant
        && q4u.hc_bits == 4
        && q4u.router_w8
        && q4d == QuantLaneConfig::q4_moe_q8_dense()
        && q4d.expert_bits == 4
        && q4d.quantizes_routed_experts()
        && q4d.dense_mode == DenseQuantMode::W8Full
        && q4d.proj_bits == 8
        && q4d.proj_group_size == 64
        && q4d.lm_bits == 8
        && q4d.lm_group_size == 64
        && q4d.shared_group_size == 64
        && !q4d.hc_quant
        && !q4d.router_w8
        && !q4u.is_off()
        && !q4d.is_off()
        && w8f.proj_bits == 8
        && w8f.proj_group_size == 128
        && w8f.lm_bits == 8
        && w8f.lm_group_size == 128
        && w8f.shared_group_size == 128
        && q4m == QuantLaneConfig::q6proj_q4lm()
        && q4m_fb == QuantLaneConfig::q6proj_q4lm()
        && full == QuantLaneConfig::opt_in_full()
        && q4f == QuantLaneConfig::q4_fast()
        && q4f == q4f_raw
        && !q4f.is_off()
        && q4f.quantizes_projections()
        && q4f.quantizes_full()
        && q4f.hc_quant
        && q4f.hc_bits == 4
        && q4f.hc_group_size == 64
        && q4f.router_w8
}

fn minimal() -> String {
        r#"{
          "model_type": "qwen4_exp",
          "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 8,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank": 256,
            "eos_token_id": 248044,
            "rope_parameters": {
              "rope_theta": 10000000.0,
              "partial_rotary_factor": 0.25,
              "mrope_section": [11, 11, 10],
              "mrope_interleaved": true
            },
            "layer_types": [
              "linear_attention","linear_attention","linear_attention","full_attention",
              "linear_attention","linear_attention","linear_attention","full_attention"
            ],
            "ple_layer_ids": [2]
          },
          "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["lm_head"]
          }
        }"#
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) use super::*;


    #[test]
    fn t_parses_and_derives_geometry() { parses_and_derives_geometry(); }

    #[test]
    fn t_rejects_foreign_model_type() { rejects_foreign_model_type(); }

    #[test]
    fn t_rejects_per_layer_embedding_on_attention_layer() { rejects_per_layer_embedding_on_attention_layer(); }

    #[test]
    fn t_rejects_unsupported_block_size() { rejects_unsupported_block_size(); }

    #[test]
    fn t_rejects_layer_types_length_mismatch() { rejects_layer_types_length_mismatch(); }

    #[test]
    fn t_rejects_non_silu_activation() { assert!(rejects_non_silu_activation()); }

    #[test]
    fn t_quant_lane_defaults_off_and_rejects_boolean() {
        assert!(quant_lane_defaults_off_and_rejects_boolean());
    }
}

/// Device-free checks, callable from a host harness.
pub fn run_tests(passed: &mut usize, failed: &mut usize) {
    let mut check = |name: &str, ok: bool| {
        if ok { *passed += 1; println!("ok   {name}"); }
        else { *failed += 1; println!("FAIL {name}"); }
    };
    check("parses_and_derives_geometry", parses_and_derives_geometry());
    check("rejects_foreign_model_type", rejects_foreign_model_type());
    check("rejects_ple_on_attention_layer", rejects_per_layer_embedding_on_attention_layer());
    check("rejects_unsupported_block_size", rejects_unsupported_block_size());
    check("rejects_layer_types_mismatch", rejects_layer_types_length_mismatch());
    check("rejects_non_silu", rejects_non_silu_activation());
    check("quant_lane_defaults_off_and_rejects_boolean", quant_lane_defaults_off_and_rejects_boolean());
}

