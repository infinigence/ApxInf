//! Muse Glimmer text geometry. Vision fields are not read.

use apxinf_core::{Error, Result};
use serde::Deserialize;

/// Full-attention KV stays dense. This bound is the largest request the port
/// allocates, not the checkpoint's `max_position_embeddings`.
pub const MAX_CONTEXT: usize = 8192;
pub const GROUP: usize = 64;
pub const BITS: i32 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LayerPlan {
    pub sliding: bool,
    /// `None` when `layer_rope_theta` is 0. Those layers do not apply RoPE.
    pub rope_theta: Option<f32>,
}

#[derive(Clone, Debug)]
pub(crate) struct MuseConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub window: usize,
    pub rms_eps: f32,
    pub post_eps: f32,
    pub qk_scale: f32,
    pub output_multiplier: f32,
    pub softcap: f32,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub plan: Vec<LayerPlan>,
}

#[derive(Deserialize)]
struct FileConfig {
    model_type: String,
    #[serde(default = "default_image_token")]
    image_token_id: u64,
    #[serde(default = "default_video_token")]
    video_token_id: u64,
    text_config: TextConfig,
}

#[derive(Deserialize)]
struct TextConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    sliding_window: usize,
    rms_norm_eps: f64,
    post_norm_eps: f64,
    qk_scale_factor: f64,
    output_multiplier: f64,
    final_logit_softcapping: f64,
    layer_types: Vec<String>,
    layer_rope_theta: Vec<f64>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
}

fn default_image_token() -> u64 {
    200_092
}
fn default_video_token() -> u64 {
    200_091
}

fn finite_f32(value: f64, name: &str) -> Result<f32> {
    if !(value as f32).is_finite() {
        return Err(Error::Other(format!(
            "Muse Glimmer `{name}` must be finite"
        )));
    }
    Ok(value as f32)
}

impl MuseConfig {
    pub(crate) fn from_json(json: &str) -> Result<Self> {
        let file: FileConfig = serde_json::from_str(json)
            .map_err(|e| Error::Other(format!("invalid Muse Glimmer config: {e}")))?;
        if file.model_type != "muse_glimmer" {
            return Err(Error::Other(format!(
                "metal_muse_glimmer requires model_type `muse_glimmer`, got `{}`",
                file.model_type
            )));
        }
        let text = file.text_config;
        if text.attention_bias || text.tie_word_embeddings {
            return Err(Error::Other(
                "metal_muse_glimmer implements the bias-free, untied text checkpoint only".into(),
            ));
        }
        let q_width = text
            .num_attention_heads
            .checked_mul(text.head_dim)
            .ok_or_else(|| Error::Other("Muse Glimmer head width overflows".into()))?;
        let dims = [
            text.hidden_size,
            text.intermediate_size,
            text.num_hidden_layers,
            text.num_attention_heads,
            text.num_key_value_heads,
            text.head_dim,
            text.vocab_size,
            text.sliding_window,
        ];
        if dims.iter().any(|n| *n == 0 || *n > i32::MAX as usize)
            || text.head_dim % 2 != 0
            || text.num_attention_heads % text.num_key_value_heads != 0
            || text.hidden_size % GROUP != 0
            || text.intermediate_size % GROUP != 0
            || q_width % GROUP != 0
            || text.layer_types.len() != text.num_hidden_layers
            || text.layer_rope_theta.len() != text.num_hidden_layers
            || text.sliding_window < 2
        {
            return Err(Error::Other(
                "invalid Muse Glimmer dimensions, grouping, or layer plan".into(),
            ));
        }
        let rms_eps = finite_f32(text.rms_norm_eps, "rms_norm_eps")?;
        let post_eps = finite_f32(text.post_norm_eps, "post_norm_eps")?;
        if rms_eps <= 0.0 || post_eps <= 0.0 {
            return Err(Error::Other(
                "Muse Glimmer norm epsilons must be positive".into(),
            ));
        }
        let mut plan = Vec::with_capacity(text.num_hidden_layers);
        for (kind, theta) in text.layer_types.iter().zip(&text.layer_rope_theta) {
            let sliding = match kind.as_str() {
                "sliding_attention" => true,
                "full_attention" => false,
                other => {
                    return Err(Error::Other(format!(
                        "Muse Glimmer layer type `{other}` is not implemented"
                    )))
                }
            };
            if !theta.is_finite() || *theta < 0.0 {
                return Err(Error::Other(
                    "Muse Glimmer layer_rope_theta must be finite and non-negative".into(),
                ));
            }
            plan.push(LayerPlan {
                sliding,
                rope_theta: (theta != &0.0).then_some(finite_f32(*theta, "layer_rope_theta")?),
            });
        }
        let image_token_id = u32::try_from(file.image_token_id)
            .map_err(|_| Error::Other("image_token_id does not fit u32".into()))?;
        let video_token_id = u32::try_from(file.video_token_id)
            .map_err(|_| Error::Other("video_token_id does not fit u32".into()))?;
        Ok(Self {
            hidden: text.hidden_size,
            intermediate: text.intermediate_size,
            layers: text.num_hidden_layers,
            heads: text.num_attention_heads,
            kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            vocab: text.vocab_size,
            window: text.sliding_window,
            rms_eps,
            post_eps,
            qk_scale: finite_f32(text.qk_scale_factor, "qk_scale_factor")?,
            output_multiplier: finite_f32(text.output_multiplier, "output_multiplier")?,
            softcap: finite_f32(text.final_logit_softcapping, "final_logit_softcapping")?,
            image_token_id,
            video_token_id,
            plan,
        })
    }

    pub(crate) fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    pub(crate) fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_each_layers_attention_and_rotary_settings() {
        let mut cfg = json!({
            "model_type":"muse_glimmer",
            "text_config": {
                "hidden_size":128,"intermediate_size":256,"num_hidden_layers":2,
                "num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,
                "vocab_size":256,"sliding_window":32,
                "rms_norm_eps":1e-5,"post_norm_eps":1e-5,"qk_scale_factor":1.0,
                "output_multiplier":1.0,"final_logit_softcapping":30.0,
                "layer_types":["sliding_attention","full_attention"],
                "layer_rope_theta":[10000,0]
            }
        });
        let config = MuseConfig::from_json(&cfg.to_string()).unwrap();
        assert!(config.plan[0].sliding);
        assert_eq!(config.plan[0].rope_theta, Some(10000.0));
        assert!(!config.plan[1].sliding);
        assert_eq!(config.plan[1].rope_theta, None);

        cfg["text_config"]["layer_rope_theta"] = json!([10000]);
        assert!(MuseConfig::from_json(&cfg.to_string()).is_err());
    }
}
