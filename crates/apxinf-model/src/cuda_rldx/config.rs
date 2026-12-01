use std::path::Path;

use apxinf_core::{Error, Result};
use serde_json::Value;

pub(crate) const MAX_TOKENS: usize = 2048;

pub(crate) fn validate(path: &Path) -> Result<()> {
    let config: Value = serde_json::from_slice(
        &std::fs::read(path.join("config.json"))
            .map_err(|error| Error::Other(format!("RLDX config: {error}")))?,
    )
    .map_err(|error| Error::Other(format!("RLDX config: {error}")))?;
    let checks = [
        ("/model_type", Value::from("RLDX-1")),
        ("/backbone_model_type", Value::from("vtc_qwen3_vl")),
        ("/n_cog_tokens", Value::from(64)),
        ("/video_length", Value::from(4)),
        ("/diffusion_model_cfg/depth_multi_stream", Value::from(4)),
        ("/diffusion_model_cfg/depth_single_stream", Value::from(8)),
        ("/diffusion_model_cfg/num_attention_heads", Value::from(24)),
        ("/diffusion_model_cfg/attention_head_dim", Value::from(64)),
        ("/diffusion_model_cfg/sa_dim", Value::from(1536)),
        ("/diffusion_model_cfg/vl_dim", Value::from(4096)),
        ("/diffusion_model_cfg/output_dim", Value::from(1024)),
        ("/diffusion_model_cfg/pre_norm", Value::from("layer_norm")),
        ("/diffusion_model_cfg/qk_norm", Value::from("rms_norm")),
        (
            "/diffusion_model_cfg/positional_embeddings",
            Value::from("rope_sa_only"),
        ),
        ("/diffusion_model_cfg/use_swiglu", Value::from(true)),
        ("/diffusion_model_cfg/temb_type", Value::from("input_token")),
    ];
    for (field, expected) in checks {
        if config.pointer(field) != Some(&expected) {
            return Err(Error::Other(format!(
                "RLDX RC365 requires {field}={expected}"
            )));
        }
    }
    for (field, expected) in [
        ("action_horizon", Value::from(16)),
        ("num_inference_timesteps", Value::from(4)),
        ("select_layer", Value::from(18)),
        ("use_memory", Value::from(false)),
        ("use_motion", Value::from(false)),
        ("use_physics", Value::from(false)),
        ("use_vlln", Value::from(false)),
    ] {
        if config.get(field).is_some_and(|actual| actual != &expected) {
            return Err(Error::Other(format!("unsupported RLDX {field}")));
        }
    }
    Ok(())
}
