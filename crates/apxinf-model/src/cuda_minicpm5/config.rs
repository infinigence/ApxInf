//! MiniCPM5-2B geometry. Copied in spirit from `metal_minicpm5/config.rs`
//! and `llama` defaults, then specialized for the official CUDA checkpoint.
//!
//! Transformers 5.6.2 does not put `rope_theta` at the top level. C2 captured
//! θ=5e6 on `rope_scaling` / `rope_parameters`. This family reads that nested
//! value and rejects real RoPE scaling.
use apxinf_core::{Error, Result};
use serde::Deserialize;

pub const CONTEXT_CAPACITY: usize = 65792;
pub const EOS_TOKEN_IDS: [u32; 2] = [1, 130_073];
pub const ROPE_THETA: f32 = 5_000_000.0;

#[derive(Clone, Debug)]
pub struct Config {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub hidden_act: String,
    pub eos_token_ids: Vec<u32>,
}

impl Config {
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn kv_capacity(&self) -> usize {
        self.max_position_embeddings.min(CONTEXT_CAPACITY)
    }

    pub fn admit_span(&self, start: usize, len: usize) -> Result<()> {
        validate_kv_capacity(start, len, self.kv_capacity())
    }

    /// Sequence admission plus the live KV cursor. Decode and prefill write
    /// at `kv.seq_len()`; a mismatched `start_pos` would rotate at one index
    /// and append at another, or skip row 0 on an empty cache.
    pub fn admit_cursor(&self, start: usize, len: usize, kv_len: usize) -> Result<()> {
        self.admit_span(start, len)?;
        if start != kv_len {
            return Err(Error::Other(format!(
                "MiniCPM5 start_pos {start} does not match KV cursor {kv_len}"
            )));
        }
        Ok(())
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| Error::Other(format!("MiniCPM5 config: {e}")))?;
        let parsed: WireConfig = serde_json::from_value(value.clone())
            .map_err(|e| Error::Other(format!("MiniCPM5 config: {e}")))?;
        let rope_theta = rope_theta_from(&value).ok_or_else(|| {
            Error::Other("MiniCPM5 config is missing rope_theta (top-level, rope_parameters, or rope_scaling)".into())
        })?;
        let eos_token_ids = eos_ids_from(&value);
        let config = Config {
            model_type: parsed.model_type,
            hidden_size: parsed.hidden_size,
            intermediate_size: parsed.intermediate_size,
            num_hidden_layers: parsed.num_hidden_layers,
            num_attention_heads: parsed.num_attention_heads,
            num_key_value_heads: parsed.num_key_value_heads,
            head_dim: parsed.head_dim,
            vocab_size: parsed.vocab_size,
            max_position_embeddings: parsed.max_position_embeddings,
            rms_norm_eps: parsed.rms_norm_eps,
            rope_theta,
            tie_word_embeddings: parsed.tie_word_embeddings,
            hidden_act: parsed.hidden_act,
            eos_token_ids,
        };
        config.validate(&value)?;
        Ok(config)
    }

    fn validate(&self, raw: &serde_json::Value) -> Result<()> {
        if self.model_type != "llama"
            || (
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.vocab_size,
            ) != (2048, 6144, 42, 16, 2, 128, 130560)
            || self.q_dim() != self.hidden_size
            || self.max_position_embeddings < 4096
            || self.rms_norm_eps != 1e-6
            || self.rope_theta != ROPE_THETA
            || self.tie_word_embeddings
            || self.hidden_act != "silu"
            || raw.get("attention_bias").and_then(serde_json::Value::as_bool) == Some(true)
            || !scaling_is_unscaled(raw.get("rope_scaling"))
            || !scaling_is_unscaled(raw.get("rope_parameters"))
            || self.eos_token_ids != EOS_TOKEN_IDS
        {
            return Err(Error::Other(
                "MiniCPM5 CUDA supports the official 2B BF16 geometry, unscaled NeoX RoPE θ=5e6, untied head, and EOS [1, 130073]".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
struct WireConfig {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    #[serde(default)]
    tie_word_embeddings: bool,
    hidden_act: String,
}

fn as_f32(value: &serde_json::Value) -> Option<f32> {
    value
        .as_f64()
        .or_else(|| value.as_u64().map(|n| n as f64))
        .or_else(|| value.as_i64().map(|n| n as f64))
        .map(|n| n as f32)
}

fn rope_theta_from(value: &serde_json::Value) -> Option<f32> {
    value
        .get("rope_theta")
        .and_then(as_f32)
        .or_else(|| {
            value
                .get("rope_parameters")
                .and_then(|node| node.get("rope_theta"))
                .and_then(as_f32)
        })
        .or_else(|| {
            value
                .get("rope_scaling")
                .and_then(|node| node.get("rope_theta"))
                .and_then(as_f32)
        })
}

fn eos_ids_from(value: &serde_json::Value) -> Vec<u32> {
    match value.get("eos_token_id") {
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .map(|id| vec![id as u32])
            .unwrap_or_else(|| EOS_TOKEN_IDS.to_vec()),
        Some(serde_json::Value::Array(ids)) => {
            let parsed: Vec<u32> = ids
                .iter()
                .filter_map(|id| id.as_u64().map(|n| n as u32))
                .collect();
            if parsed.is_empty() {
                EOS_TOKEN_IDS.to_vec()
            } else {
                parsed
            }
        }
        _ => EOS_TOKEN_IDS.to_vec(),
    }
}

pub(crate) fn validate_kv_capacity(start: usize, len: usize, capacity: usize) -> Result<()> {
    let end = start
        .checked_add(len)
        .ok_or_else(|| Error::Other("MiniCPM5 sequence length overflow".into()))?;
    if end > capacity {
        return Err(Error::Other(format!(
            "sequence {end} exceeds the KV capacity {capacity}"
        )));
    }
    Ok(())
}

/// Official MiniCPM5-2B stores θ inside `rope_scaling` / `rope_parameters`
/// with `rope_type=default`. Real scaling (YaRN factor, llama3, etc.) is rejected.
fn scaling_is_unscaled(value: Option<&serde_json::Value>) -> bool {
    match value {
        None | Some(serde_json::Value::Null) => true,
        Some(node) if node.is_object() => {
            let rope_type = node
                .get("rope_type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("default");
            rope_type == "default" && node.get("factor").is_none()
        }
        _ => false,
    }
}

#[cfg(test)]
pub(crate) fn official_config_json() -> String {
    serde_json::json!({
        "model_type": "llama",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 42,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 130560,
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "hidden_act": "silu",
        "eos_token_id": [1, 130073],
        "rope_scaling": {"rope_theta": 5000000, "rope_type": "default"},
        "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"},
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn official_json() -> String {
        official_config_json()
    }

    #[test]
    fn accepts_official_2b_with_nested_rope_theta() {
        let config = Config::from_json(&official_json()).unwrap();
        assert_eq!(config.rope_theta, ROPE_THETA);
        assert_eq!(config.q_dim(), 2048);
        assert_eq!(config.kv_dim(), 256);
        assert_eq!(config.kv_capacity(), CONTEXT_CAPACITY);
        assert_eq!(config.eos_token_ids, EOS_TOKEN_IDS);
    }

    #[test]
    fn kv_capacity_accepts_boundary_and_rejects_oversized() {
        assert!(validate_kv_capacity(0, CONTEXT_CAPACITY, CONTEXT_CAPACITY).is_ok());
        let error = validate_kv_capacity(0, CONTEXT_CAPACITY + 1, CONTEXT_CAPACITY).unwrap_err();
        assert!(error
            .to_string()
            .contains("sequence 65793 exceeds the KV capacity 65792"));
        assert!(validate_kv_capacity(CONTEXT_CAPACITY - 1, 1, CONTEXT_CAPACITY).is_ok());
        assert!(validate_kv_capacity(CONTEXT_CAPACITY, 1, CONTEXT_CAPACITY).is_err());
        assert!(validate_kv_capacity(usize::MAX, 1, usize::MAX).is_err());
        let config = Config::from_json(&official_json()).unwrap();
        assert!(config.admit_span(0, CONTEXT_CAPACITY).is_ok());
        assert!(config.admit_span(0, CONTEXT_CAPACITY + 1).is_err());
    }

    #[test]
    fn kv_cursor_rejects_empty_cache_at_position_one_and_mismatched_start() {
        let config = Config::from_json(&official_json()).unwrap();
        let error = config.admit_cursor(1, 1, 0).unwrap_err();
        assert!(
            error.to_string().contains("does not match KV cursor 0"),
            "{error}"
        );
        assert!(config.admit_cursor(0, 1, 0).is_ok());
        assert!(config.admit_cursor(5, 1, 5).is_ok());
        assert!(config.admit_cursor(5, 1, 4).is_err());
        assert!(config.admit_cursor(0, CONTEXT_CAPACITY, 0).is_ok());
        assert!(config.admit_cursor(0, CONTEXT_CAPACITY + 1, 0).is_err());
    }

    #[test]
    fn accepts_top_level_rope_theta_without_scaling() {
        let mut v: serde_json::Value = serde_json::from_str(&official_json()).unwrap();
        v.as_object_mut().unwrap().remove("rope_scaling");
        v.as_object_mut().unwrap().remove("rope_parameters");
        v["rope_theta"] = serde_json::json!(5_000_000);
        assert!(Config::from_json(&v.to_string()).is_ok());
    }

    #[test]
    fn refuses_nearby_llama_shapes_and_scaled_rope() {
        let mut v: serde_json::Value = serde_json::from_str(&official_json()).unwrap();
        v["num_hidden_layers"] = serde_json::json!(32);
        assert!(Config::from_json(&v.to_string()).is_err());

        let mut v: serde_json::Value = serde_json::from_str(&official_json()).unwrap();
        v["rope_scaling"] = serde_json::json!({"factor": 2, "rope_type": "yarn"});
        assert!(Config::from_json(&v.to_string()).is_err());

        let mut v: serde_json::Value = serde_json::from_str(&official_json()).unwrap();
        v["tie_word_embeddings"] = serde_json::json!(true);
        assert!(Config::from_json(&v.to_string()).is_err());

        let mut v: serde_json::Value = serde_json::from_str(&official_json()).unwrap();
        v["head_dim"] = serde_json::json!(96);
        assert!(Config::from_json(&v.to_string()).is_err());
    }
}
