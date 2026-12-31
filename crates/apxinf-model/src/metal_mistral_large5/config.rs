//! Configuration and variant selection for native Metal Mistral Large 5.

use apxinf_core::{Error, Result};
use apxinf_mlx::{MetalDeviceCaps, QuantMode};
use serde::Deserialize;
use std::collections::HashMap;

const G17D_ARCHITECTURE: &str = "applegpu_g17d";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Auto,
    Reference,
    Optimized,
}

impl Variant {
    pub fn parse(name: Option<&str>) -> Result<Self> {
        match name.unwrap_or("auto") {
            "auto" => Ok(Self::Auto),
            "reference" => Ok(Self::Reference),
            "optimized" => Ok(Self::Optimized),
            other => Err(Error::Other(format!(
                "unsupported Mistral Large 5 Metal variant: {other}"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Reference => "reference",
            Self::Optimized => "optimized",
        }
    }

    pub fn use_optimized_decode(self, caps: Option<&MetalDeviceCaps>) -> bool {
        match self {
            Self::Reference => false,
            Self::Optimized => true,
            Self::Auto => caps.is_some_and(|c| c.architecture == G17D_ARCHITECTURE),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerSpec {
    pub layer_idx: usize,
    pub is_linear_attention: bool,
    pub has_indexer: bool,
    pub ffn_kind: FfnKind,
    pub index_topk: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantSpec {
    pub group_size: i32,
    pub bits: i32,
    pub mode: QuantMode,
}

#[derive(Clone, Debug, Default)]
pub struct QuantizationConfig {
    pub default: Option<QuantSpec>,
    pub overrides: HashMap<String, QuantSpec>,
}

impl QuantizationConfig {
    pub fn for_tensor(&self, name: &str) -> Option<QuantSpec> {
        self.overrides.get(name).copied().or(self.default)
    }

    fn from_value(value: Option<&serde_json::Value>) -> Result<Self> {
        let Some(serde_json::Value::Object(map)) = value else {
            return Ok(Self::default());
        };
        let default = parse_quant_object(map)?;
        let mut overrides = HashMap::new();
        for (key, entry) in map {
            if let serde_json::Value::Object(sub) = entry {
                if let Some(spec) = parse_quant_object(sub)? {
                    overrides.insert(key.clone(), spec);
                }
            }
        }
        Ok(Self { default, overrides })
    }
}

fn parse_quant_object(
    map: &serde_json::Map<String, serde_json::Value>,
) -> Result<Option<QuantSpec>> {
    let Some(bits) = map.get("bits").and_then(|v| v.as_i64()) else {
        return Ok(None);
    };
    let group_size = map
        .get("group_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(64);
    let mode_str = map.get("mode").and_then(|v| v.as_str()).unwrap_or("affine");
    let mode = match mode_str {
        "affine" => QuantMode::Affine,
        "mxfp8" => QuantMode::Mxfp8,
        "mxfp4" => QuantMode::Mxfp4,
        "nvfp4" => QuantMode::Nvfp4,
        other => {
            return Err(Error::Other(format!(
                "unsupported Mistral Large 5 quantization mode: {other}"
            )));
        }
    };
    Ok(Some(QuantSpec {
        group_size: i32::try_from(group_size)
            .map_err(|_| Error::Contract("quantization group_size overflow"))?,
        bits: i32::try_from(bits).map_err(|_| Error::Contract("quantization bits overflow"))?,
        mode,
    }))
}

#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub v_head_dim: Option<usize>,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub ffn_layer_types: Vec<String>,
    #[serde(default)]
    pub index_topk_pattern: Vec<String>,
    #[serde(default = "default_clamp_scale")]
    pub activation_tanh_clamp_scale: f32,
    #[serde(default = "default_num_residual_streams")]
    pub num_residual_streams: usize,
    #[serde(default = "default_max_forget")]
    pub wide_residual_max_forget: f32,
    #[serde(default = "default_linear_heads")]
    pub linear_num_key_heads: usize,
    #[serde(default = "default_linear_heads")]
    pub linear_num_value_heads: usize,
    #[serde(default = "default_linear_k_dim")]
    pub linear_key_head_dim: usize,
    #[serde(default = "default_linear_v_dim")]
    pub linear_value_head_dim: usize,
    #[serde(default = "default_conv_kernel")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "default_householder")]
    pub linear_num_householder: usize,
    #[serde(default)]
    pub linear_decay_lower_bound: Option<f32>,
    #[serde(default)]
    pub n_routed_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub moe_latent_size: usize,
    #[serde(default = "default_shared_experts")]
    pub n_shared_experts: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_true")]
    pub use_load_balancing_bias: bool,
    #[serde(default = "default_router_bias_space")]
    pub router_bias_space: String,
    #[serde(default = "default_scoring_func")]
    pub scoring_func: String,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub index_topk: Option<usize>,
    #[serde(default = "default_index_n_heads")]
    pub index_n_heads: usize,
    #[serde(default = "default_index_head_dim")]
    pub index_head_dim: usize,
    #[serde(default = "default_indexer_norm_eps")]
    pub indexer_norm_eps: f32,
    #[serde(default = "default_true")]
    pub unemb_logits_in_fp32: bool,
}

fn default_model_type() -> String {
    "mistral_large5".into()
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_max_position_embeddings() -> usize {
    1_048_576
}
fn default_clamp_scale() -> f32 {
    16.0
}
fn default_num_residual_streams() -> usize {
    3
}
fn default_max_forget() -> f32 {
    0.1
}
fn default_linear_heads() -> usize {
    24
}
fn default_linear_k_dim() -> usize {
    128
}
fn default_linear_v_dim() -> usize {
    64
}
fn default_conv_kernel() -> usize {
    4
}
fn default_householder() -> usize {
    3
}
fn default_shared_experts() -> usize {
    1
}
fn default_routed_scaling() -> f32 {
    3.16
}
fn default_true() -> bool {
    true
}
fn default_router_bias_space() -> String {
    "score".into()
}
fn default_scoring_func() -> String {
    "sigmoid".into()
}
fn default_index_n_heads() -> usize {
    4
}
fn default_index_head_dim() -> usize {
    128
}
fn default_indexer_norm_eps() -> f32 {
    1e-6
}

impl TextConfig {
    pub fn v_head_dim(&self) -> usize {
        self.v_head_dim.unwrap_or(self.head_dim)
    }

    pub fn gdp_q_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn gdp_k_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_num_householder * self.linear_key_head_dim
    }

    pub fn gdp_v_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_num_householder * self.linear_value_head_dim
    }

    pub fn gdp_conv_dim(&self) -> usize {
        self.gdp_q_dim() + self.gdp_k_dim() + self.gdp_v_dim()
    }

    pub fn gdp_output_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn layer_specs(&self) -> Result<Vec<LayerSpec>> {
        if self.layer_types.len() != self.num_hidden_layers {
            return Err(Error::Other(format!(
                "layer_types length {} does not match num_hidden_layers {}",
                self.layer_types.len(),
                self.num_hidden_layers
            )));
        }
        if self.ffn_layer_types.len() != self.num_hidden_layers {
            return Err(Error::Other(format!(
                "ffn_layer_types length {} does not match num_hidden_layers {}",
                self.ffn_layer_types.len(),
                self.num_hidden_layers
            )));
        }
        let mut specs = Vec::with_capacity(self.num_hidden_layers);
        for idx in 0..self.num_hidden_layers {
            let is_linear_attention = match self.layer_types[idx].as_str() {
                "linear_attention" => true,
                "full_attention" => false,
                other => {
                    return Err(Error::Other(format!(
                        "unsupported Mistral Large 5 layer_type at layer {idx}: {other}"
                    )));
                }
            };
            let ffn_kind = match self.ffn_layer_types[idx].as_str() {
                "none" => FfnKind::None,
                "dense" => FfnKind::Dense,
                "moe" => FfnKind::Moe,
                other => {
                    return Err(Error::Other(format!(
                        "unsupported Mistral Large 5 ffn_layer_type at layer {idx}: {other}"
                    )));
                }
            };
            let has_indexer = !is_linear_attention && self.index_topk.is_some();
            specs.push(LayerSpec {
                layer_idx: idx,
                is_linear_attention,
                has_indexer,
                ffn_kind,
                index_topk: if has_indexer { self.index_topk } else { None },
            });
        }
        Ok(specs)
    }

    pub fn validate(&self) -> Result<()> {
        if self.model_type != "mistral_large5" {
            return Err(Error::Other(format!(
                "expected model_type `mistral_large5`, got `{}`",
                self.model_type
            )));
        }
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_residual_streams == 0
        {
            return Err(Error::Contract(
                "Mistral Large 5 dimensions must be non-zero",
            ));
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.num_attention_heads % self.num_key_value_heads != 0
            || self.head_dim == 0
        {
            return Err(Error::Contract(
                "Mistral Large 5 attention head geometry is invalid",
            ));
        }
        if self.linear_num_key_heads != self.linear_num_value_heads
            || self.linear_num_key_heads == 0
            || self.linear_key_head_dim == 0
            || self.linear_key_head_dim % 32 != 0
            || self.linear_value_head_dim == 0
            || self.linear_value_head_dim % 4 != 0
            || self.linear_conv_kernel_dim < 2
            || self.linear_num_householder == 0
        {
            return Err(Error::Contract(
                "Mistral Large 5 GDP linear-attention geometry is invalid",
            ));
        }
        if !matches!(self.scoring_func.as_str(), "sigmoid" | "softmax") {
            return Err(Error::Other(format!(
                "unsupported Mistral Large 5 router scoring_func: {}",
                self.scoring_func
            )));
        }
        if !matches!(self.router_bias_space.as_str(), "score" | "logit") {
            return Err(Error::Other(format!(
                "unsupported Mistral Large 5 router_bias_space: {}",
                self.router_bias_space
            )));
        }
        let specs = self.layer_specs()?;
        if specs.iter().any(|s| s.ffn_kind == FfnKind::Moe) {
            if self.n_routed_experts == 0
                || self.num_experts_per_tok == 0
                || self.num_experts_per_tok > self.n_routed_experts
                || self.moe_latent_size == 0
                || self.moe_intermediate_size == 0
            {
                return Err(Error::Contract(
                    "Mistral Large 5 MoE geometry is invalid",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub text: TextConfig,
    pub quantization: QuantizationConfig,
    pub has_language_model_prefix: bool,
}

impl Config {
    pub fn from_json(raw: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| Error::Other(format!("Mistral Large 5 config: {e}")))?;
        let has_language_model_prefix = root.get("text_config").is_some();
        let text_value = root.get("text_config").unwrap_or(&root);
        let text: TextConfig = serde_json::from_value(text_value.clone())
            .map_err(|e| Error::Other(format!("Mistral Large 5 text_config: {e}")))?;
        text.validate()?;
        let quantization = QuantizationConfig::from_value(root.get("quantization"))?;
        Ok(Self {
            text,
            quantization,
            has_language_model_prefix,
        })
    }

    pub fn key_prefix(&self) -> &'static str {
        if self.has_language_model_prefix {
            "language_model."
        } else {
            ""
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_auto_targets_verified_g17d_architecture() {
        let g17d = MetalDeviceCaps::new("Apple".into(), "applegpu_g17d".into());
        let g16g = MetalDeviceCaps::new("Apple".into(), "applegpu_g16g".into());
        assert!(Variant::Auto.use_optimized_decode(Some(&g17d)));
        assert!(!Variant::Auto.use_optimized_decode(Some(&g16g)));
        assert!(!Variant::Auto.use_optimized_decode(None));
        assert!(!Variant::Reference.use_optimized_decode(Some(&g17d)));
        assert!(Variant::Optimized.use_optimized_decode(Some(&g16g)));
        assert_eq!(Variant::parse(None).unwrap(), Variant::Auto);
        assert_eq!(Variant::parse(Some("reference")).unwrap(), Variant::Reference);
        assert_eq!(Variant::parse(Some("optimized")).unwrap(), Variant::Optimized);
        assert!(Variant::parse(Some("unknown")).is_err());
    }

    #[test]
    fn parses_wrapped_config_and_quantization_overrides() {
        let raw = r#"{
            "model_type": "mistral_large5",
            "text_config": {
                "model_type": "mistral_large5",
                "vocab_size": 128,
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "intermediate_size": 128,
                "layer_types": ["linear_attention", "full_attention"],
                "ffn_layer_types": ["moe", "dense"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "linear_num_householder": 3,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "moe_latent_size": 32,
                "index_topk": 8,
                "index_n_heads": 4,
                "index_head_dim": 16
            },
            "quantization": {
                "group_size": 64,
                "bits": 8,
                "mode": "affine",
                "language_model.model.layers.0.mlp.switch_mlp.w1": {
                    "group_size": 32,
                    "bits": 4,
                    "mode": "mxfp4"
                }
            }
        }"#;
        let cfg = Config::from_json(raw).unwrap();
        assert_eq!(cfg.key_prefix(), "language_model.");
        let specs = cfg.text.layer_specs().unwrap();
        assert_eq!(specs.len(), 2);
        assert!(specs[0].is_linear_attention);
        assert_eq!(specs[0].ffn_kind, FfnKind::Moe);
        assert!(!specs[1].is_linear_attention);
        assert!(specs[1].has_indexer);
        assert_eq!(specs[1].ffn_kind, FfnKind::Dense);
        let q_w1 = cfg
            .quantization
            .for_tensor("language_model.model.layers.0.mlp.switch_mlp.w1")
            .unwrap();
        assert_eq!(q_w1.mode, QuantMode::Mxfp4);
        assert_eq!(q_w1.group_size, 32);
        assert_eq!(q_w1.bits, 4);
    }
}
