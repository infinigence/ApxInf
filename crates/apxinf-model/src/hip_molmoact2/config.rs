//! MolmoAct2 architecture and checkpoint config, as this HIP port reads it.
//!
//! A copy owned by `hip_molmoact2`, not shared with any other family: it keeps
//! only what a BF16 inference on HIP needs. Values come from the reference
//! `config.json`, whose layout is nested (`text_config`, `vit_config`,
//! `adapter_config`, `action_expert_config`) rather than flat like π0.5's
//! LeRobot policy config.
//!
//! Two checkpoint facts this module encodes, both verified against the
//! safetensors headers rather than inferred from the config:
//!
//! * the ViT is truncated. `adapter_config.vit_layers = [-3, -9]` resolves to
//!   blocks 24 and 18 of a nominal 27-layer stack, and the reference builds only
//!   `max(vit_layers) + 1 = 25` blocks, which is exactly what the checkpoint
//!   ships. [`VitConfig::built_layers`] is that 25, not the configured 27.
//! * the action expert's RMSNorm layers carry no affine weights
//!   (`elementwise_affine=False`), so there is nothing to map for them and the
//!   operator must not multiply by a scale.

use std::path::Path;

use apxinf_core::{Error, Result};

/// The text backbone: a Qwen3-shaped decoder with GQA and per-head qk-norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    /// Extra embedding rows the checkpoint appends after `vocab_size`
    /// (`wte.new_embedding`). The reference embeds an id `< vocab_size` from
    /// the main table and anything above it from the extra table.
    pub additional_vocab_size: usize,
}

impl TextConfig {
    /// Rows in the checkpoint's embedding table: the base vocabulary plus the
    /// appended `new_embedding` rows. The reference indexes one concatenated
    /// table, so every special token above `vocab_size` is a real row.
    pub fn embedding_rows(&self) -> usize {
        self.vocab_size + self.additional_vocab_size
    }

    /// Width of the packed `[q | k | v]` projection (`att_proj`).
    pub fn qkv_width(&self) -> usize {
        self.num_heads * self.head_dim + 2 * self.num_kv_heads * self.head_dim
    }

    pub fn q_width(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    /// Query heads sharing one KV head.
    pub fn num_kv_groups(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }
}

/// The SigLIP vision tower, truncated to the layers the adapter consumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VitConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    /// Patches along one side of the input (`image_size / patch_size`).
    pub patches_per_side: usize,
    pub patch_size: usize,
    /// Number of blocks the reference actually builds and the checkpoint ships:
    /// `max(vit_layers) + 1`. Smaller than the configured depth.
    pub built_layers: usize,
}

impl VitConfig {
    pub fn patches_per_image(&self) -> usize {
        self.patches_per_side * self.patches_per_side
    }

    /// Flattened patch width, `3 * patch_size²`.
    pub fn patch_width(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }
}

/// The Molmo adapter: pooling attention over stacked ViT features, then a
/// SwiGLU projector into the text width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub text_hidden_size: usize,
    /// Side of the square patch window each pooled token averages.
    pub pool_side: usize,
    /// Which ViT blocks are concatenated, as built-block indices. The
    /// reference stores these as negative indices; [`Config::from_json_str`]
    /// resolves them.
    pub feature_layers: [usize; 2],
}

impl AdapterConfig {
    /// Width of one ViT block's output, `num_heads * head_dim`.
    pub fn vit_width(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// Total width handed to the pooling attention and the projector: the
    /// blocks in `feature_layers`, concatenated in the order listed.
    pub fn stacked_width(&self) -> usize {
        FEATURE_LAYER_COUNT * self.vit_width()
    }

    /// The deepest ViT block the adapter reads.
    pub fn deepest_layer(&self) -> usize {
        self.feature_layers.iter().copied().max().unwrap_or(0)
    }
}

/// How many ViT blocks the adapter concatenates. A constant, not a field: the
/// checkpoint always ships exactly two (`vit_layers` has two entries) and the
/// pooling widths in the weights are derived from it.
pub const FEATURE_LAYER_COUNT: usize = 2;

/// The flow-matching action expert: a DiT-style stack with self-attention over
/// the action chunk, cross-attention into the text backbone's per-layer K/V,
/// and per-step modulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    /// Width the text backbone's K/V is projected from (`num_kv_heads * head_dim`).
    pub context_width: usize,
    /// Width of the sinusoid-fed time embedding before its first projection.
    pub timestep_embed_dim: usize,
}

impl ActionConfig {
    pub fn qkv_width(&self) -> usize {
        self.num_heads * self.head_dim * 3
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub text: TextConfig,
    pub vit: VitConfig,
    pub adapter: AdapterConfig,
    pub action: ActionConfig,
    /// Views per observation. Every view is encoded independently and its
    /// pooled tokens are spliced into the prompt in view order.
    pub num_views: usize,
    pub image_size: usize,
    /// `max_action_dim` in the checkpoint: the flow state width.
    pub action_dim: usize,
    /// `max_action_horizon`: the number of action tokens per chunk.
    pub action_horizon: usize,
    /// Flow-matching steps. The checkpoint default; a request may override.
    pub num_flow_steps: usize,
    pub text_rms_eps: f32,
    pub vit_layer_norm_eps: f32,
    pub action_rms_eps: f32,
    pub rope_theta: f32,
    /// Time-embedding frequency range, matching the reference's
    /// `exp(arange(half) * -log(10000) / (half - 1))`.
    pub time_max_period: f32,
    /// `<|image_start|>` / `<|image_end|>` / `<|image_patch|>`. The stub
    /// replaces every patch marker with a pooled feature, and the
    /// `token_type` mask treats the markers too, so the runner has to find all
    /// three in the prompt.
    pub image_start_token_id: u32,
    pub image_end_token_id: u32,
    pub image_patch_token_id: u32,
}

impl Config {
    /// The MolmoAct2-Think-LIBERO geometry. Used as the base every parsed field
    /// overrides, and as the default when a checkpoint omits a value.
    pub const MOLMOACT2_LIBERO: Self = Self {
        text: TextConfig {
            hidden_size: 2560,
            num_layers: 36,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            intermediate_size: 9728,
            vocab_size: 155_648,
            additional_vocab_size: 128,
        },
        vit: VitConfig {
            hidden_size: 1152,
            num_layers: 27,
            num_heads: 16,
            head_dim: 72,
            intermediate_size: 4304,
            patches_per_side: 27,
            patch_size: 14,
            built_layers: 25,
        },
        adapter: AdapterConfig {
            hidden_size: 1152,
            num_heads: 16,
            head_dim: 72,
            intermediate_size: 9728,
            text_hidden_size: 2560,
            pool_side: 2,
            feature_layers: [18, 24],
        },
        action: ActionConfig {
            hidden_size: 768,
            num_layers: 36,
            num_heads: 8,
            head_dim: 96,
            intermediate_size: 3072,
            context_width: 1024,
            timestep_embed_dim: 256,
        },
        num_views: 2,
        image_size: 378,
        action_dim: 32,
        action_horizon: 10,
        num_flow_steps: 10,
        text_rms_eps: 1e-6,
        vit_layer_norm_eps: 1e-6,
        action_rms_eps: 1e-6,
        rope_theta: 5_000_000.0,
        time_max_period: 10_000.0,
        image_start_token_id: 155_648,
        image_end_token_id: 155_649,
        image_patch_token_id: 155_650,
    };

    pub fn from_json_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| Error::Other(format!("read {}: {e}", path.display())))?;
        Self::from_json_str(&raw)
    }

    /// Parse the checkpoint's nested `config.json`. A field the checkpoint omits
    /// keeps the validated MolmoAct2 value; a field that disagrees with the
    /// verified checkpoint layout in a way the port cannot honor is rejected by
    /// [`Self::validate`] rather than silently mis-run.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| Error::Other(format!("molmoact2 config json: {e}")))?;
        let mut cfg = Self::MOLMOACT2_LIBERO;

        if let Some(t) = v.get("text_config") {
            cfg.text.hidden_size = usize_at(t, "hidden_size", cfg.text.hidden_size);
            cfg.text.num_layers = usize_at(t, "num_hidden_layers", cfg.text.num_layers);
            cfg.text.num_heads = usize_at(t, "num_attention_heads", cfg.text.num_heads);
            cfg.text.num_kv_heads = usize_at(t, "num_key_value_heads", cfg.text.num_kv_heads);
            cfg.text.head_dim = usize_at(t, "head_dim", cfg.text.head_dim);
            cfg.text.intermediate_size =
                usize_at(t, "intermediate_size", cfg.text.intermediate_size);
            cfg.text.vocab_size = usize_at(t, "vocab_size", cfg.text.vocab_size);
            cfg.text.additional_vocab_size = usize_at(
                t,
                "additional_vocab_size",
                cfg.text.additional_vocab_size,
            );
            cfg.text_rms_eps = f32_at(t, "layer_norm_eps", cfg.text_rms_eps);
            cfg.rope_theta = f32_at(t, "rope_theta", cfg.rope_theta);
        }

        if let Some(vc) = v.get("vit_config") {
            cfg.vit.hidden_size = usize_at(vc, "hidden_size", cfg.vit.hidden_size);
            cfg.vit.num_layers = usize_at(vc, "num_hidden_layers", cfg.vit.num_layers);
            cfg.vit.num_heads = usize_at(vc, "num_attention_heads", cfg.vit.num_heads);
            cfg.vit.head_dim = usize_at(vc, "head_dim", cfg.vit.head_dim);
            cfg.vit.intermediate_size = usize_at(vc, "intermediate_size", cfg.vit.intermediate_size);
            cfg.vit.patch_size = usize_at(vc, "image_patch_size", cfg.vit.patch_size);
            cfg.vit_layer_norm_eps = f32_at(vc, "layer_norm_eps", cfg.vit_layer_norm_eps);
        }
        // `image_default_input_size` is the authored resolution, but the patch
        // grid is what every downstream shape depends on. Prefer the explicit
        // position count when the checkpoint states it.
        if let Some(ac) = v.get("adapter_config") {
            cfg.adapter.hidden_size = usize_at(ac, "hidden_size", cfg.adapter.hidden_size);
            cfg.adapter.num_heads = usize_at(ac, "num_attention_heads", cfg.adapter.num_heads);
            cfg.adapter.head_dim = usize_at(ac, "head_dim", cfg.adapter.head_dim);
            cfg.adapter.intermediate_size =
                usize_at(ac, "intermediate_size", cfg.adapter.intermediate_size);
            cfg.adapter.text_hidden_size =
                usize_at(ac, "text_hidden_size", cfg.adapter.text_hidden_size);
            cfg.adapter.feature_layers =
                resolve_feature_layers(ac, cfg.vit.num_layers, cfg.adapter.feature_layers);
        }
        if let Some(vc) = v.get("vit_config") {
            cfg.vit.patches_per_side =
                resolve_patches_per_side(vc, cfg.image_size, cfg.vit.patch_size);
        }

        if let Some(a) = v.get("action_expert_config") {
            cfg.action.hidden_size = usize_at(a, "hidden_size", cfg.action.hidden_size);
            cfg.action.num_layers = usize_at(a, "num_layers", cfg.action.num_layers);
            cfg.action.num_heads = usize_at(a, "num_heads", cfg.action.num_heads);
            cfg.action.timestep_embed_dim =
                usize_at(a, "timestep_embed_dim", cfg.action.timestep_embed_dim);
            // `intermediate_size` is not stored; the checkpoint derives it from
            // the ratio and rounds up to a multiple.
            let ratio = f32_at(a, "mlp_ratio", 4.0);
            let multiple = usize_at(a, "ffn_multiple_of", 256);
            cfg.action.intermediate_size = round_up_multiple(
                (cfg.action.hidden_size as f32 * ratio) as usize,
                multiple.max(1),
            );
            cfg.action_rms_eps = f32_at(a, "qk_norm_eps", cfg.action_rms_eps);
        }
        cfg.action.head_dim = cfg.action.hidden_size / cfg.action.num_heads.max(1);
        cfg.action.context_width = cfg.text.num_kv_heads * cfg.text.head_dim;

        cfg.image_size = usize_at(&v, "image_size", cfg.image_size);
        cfg.num_views = usize_at(&v, "num_views", cfg.num_views);
        cfg.action_dim = usize_at(&v, "max_action_dim", cfg.action_dim);
        cfg.action_horizon = usize_at(&v, "max_action_horizon", cfg.action_horizon);
        cfg.num_flow_steps = usize_at(&v, "flow_matching_num_steps", cfg.num_flow_steps);
        cfg.image_start_token_id =
            u32_at(&v, "image_start_token_id", cfg.image_start_token_id);
        cfg.image_end_token_id = u32_at(&v, "image_end_token_id", cfg.image_end_token_id);
        cfg.image_patch_token_id =
            u32_at(&v, "image_patch_id", cfg.image_patch_token_id);
        // `vit_layers` lives on the adapter; the reference then builds only up
        // to the deepest requested block (`max(vit_layers) + 1`), which is why
        // the shipped tower is 25 blocks and not the configured 27.
        cfg.vit.built_layers = cfg.vit.num_layers.min(cfg.adapter.deepest_layer() + 1);

        cfg.validate()?;
        Ok(cfg)
    }

    /// Patches across all views: the ViT batch the tower runs on.
    pub fn total_patches(&self) -> usize {
        self.num_views * self.vit.patches_per_image()
    }

    /// Pooled tokens along one side, `ceil(patches_per_side / pool_side)`.
    /// A 27-wide patch grid with 2×2 windows gives 14, not 13.5: the reference
    /// pads the last window and masks the patches that do not exist.
    pub fn pooled_side(&self) -> usize {
        self.vit.patches_per_side.div_ceil(self.adapter.pool_side)
    }

    /// Pooled tokens per view, `pooled_side²`.
    pub fn tokens_per_view(&self) -> usize {
        self.pooled_side() * self.pooled_side()
    }

    /// Pooled image tokens across all views: the rows spliced into the prompt.
    pub fn image_tokens(&self) -> usize {
        self.num_views * self.tokens_per_view()
    }

    /// The reference's `SinusoidalTimeEmbedding` for flow step `step` of
    /// `steps`, as `[timestep_embed_dim]` F32 values:
    /// `cat(sin(t·freq), cos(t·freq))` with `t = step / steps` and
    /// `freq = exp(arange(dim/2) · -ln(max_period) / (dim/2 - 1))`.
    ///
    /// The schedule is fixed by the checkpoint, so this is a plan-time input,
    /// not a per-inference one; it stays on the host because it is 256 values
    /// and an upload is cheaper than a kernel.
    pub fn time_embedding(&self, step: usize, steps: usize) -> Vec<f32> {
        let dim = self.action.timestep_embed_dim;
        let half = dim / 2;
        let t = step as f32 / steps as f32;
        let scale = -(self.time_max_period.ln()) / (half.max(2) - 1) as f32;
        let freqs: Vec<f32> = (0..half).map(|i| (i as f32 * scale).exp()).collect();
        let mut out = Vec::with_capacity(dim);
        out.extend(freqs.iter().map(|f| (t * f).sin()));
        out.extend(freqs.iter().map(|f| (t * f).cos()));
        // An odd `dim` pads one trailing zero, matching `F.pad`.
        while out.len() < dim {
            out.push(0.0);
        }
        out
    }

    pub fn validate(&self) -> Result<()> {
        if self.vit.patch_size == 0 || !self.image_size.is_multiple_of(self.vit.patch_size) {
            return Err(Error::Other(format!(
                "molmoact2 image size {} is not divisible by patch size {}",
                self.image_size, self.vit.patch_size
            )));
        }
        if self.vit.patches_per_side * self.vit.patches_per_side != self.vit.patches_per_image() {
            return Err(Error::Other("molmoact2 patch grid is not square".into()));
        }
        // Divisor first: `%` on a zero KV-head count panics, and a checkpoint
        // that declares one is a format error to report through `Result`.
        if self.text.num_kv_heads == 0 {
            return Err(Error::Other(
                "molmoact2 text num_kv_heads must be non-zero".into(),
            ));
        }
        if self.text.num_heads % self.text.num_kv_heads != 0 {
            return Err(Error::Other(format!(
                "molmoact2 text heads {} is not a multiple of kv heads {}",
                self.text.num_heads, self.text.num_kv_heads
            )));
        }
        // The text backbone is Qwen3-shaped: its query width is *wider* than
        // the residual stream (32 heads × 128 = 4096 against a hidden 2560), so
        // `att_proj` widens and `attn_out` narrows. Only the KV side is pinned
        // to the configured head count.
        if self.text.head_dim == 0 {
            return Err(Error::Other(
                "molmoact2 text head_dim must be non-zero".into(),
            ));
        }
        if self.vit.num_heads * self.vit.head_dim != self.vit.hidden_size {
            return Err(Error::Other(format!(
                "molmoact2 vision heads × head_dim {} != hidden {}",
                self.vit.num_heads * self.vit.head_dim,
                self.vit.hidden_size
            )));
        }
        if self.action.num_heads * self.action.head_dim != self.action.hidden_size {
            return Err(Error::Other(format!(
                "molmoact2 action heads × head_dim {} != hidden {}",
                self.action.num_heads * self.action.head_dim,
                self.action.hidden_size
            )));
        }
        if self.adapter.num_heads * self.adapter.head_dim != self.adapter.hidden_size {
            return Err(Error::Other(format!(
                "molmoact2 adapter heads × head_dim {} != hidden {}",
                self.adapter.num_heads * self.adapter.head_dim,
                self.adapter.hidden_size
            )));
        }
        // The pooling attention reads the stacked ViT features, so the adapter's
        // visible width has to be what the tower produces.
        if self.adapter.vit_width() != self.vit.hidden_size {
            return Err(Error::Other(format!(
                "molmoact2 adapter vit width {} != vision hidden {}",
                self.adapter.vit_width(),
                self.vit.hidden_size
            )));
        }
        if self.adapter.text_hidden_size != self.text.hidden_size {
            return Err(Error::Other(format!(
                "molmoact2 adapter text width {} != text hidden {}",
                self.adapter.text_hidden_size, self.text.hidden_size
            )));
        }
        if self.adapter.deepest_layer() >= self.vit.built_layers {
            return Err(Error::Other(format!(
                "molmoact2 adapter reads ViT block {} but only {} are built",
                self.adapter.deepest_layer(),
                self.vit.built_layers
            )));
        }
        if self.action.context_width != self.text.num_kv_heads * self.text.head_dim {
            return Err(Error::Other(format!(
                "molmoact2 action context width {} != text kv width {}",
                self.action.context_width,
                self.text.num_kv_heads * self.text.head_dim
            )));
        }
        if self.action.num_layers != self.text.num_layers {
            return Err(Error::Other(format!(
                "molmoact2 action depth {} must match text depth {}: the expert consumes \
                 one K/V pair per text layer",
                self.action.num_layers, self.text.num_layers
            )));
        }
        if self.adapter.pool_side == 0 {
            return Err(Error::Other(
                "molmoact2 pooling side must be non-zero".into(),
            ));
        }
        if self.action_horizon == 0 || self.action_horizon > 64 {
            return Err(Error::Other(format!(
                "molmoact2 action_horizon must be in 1..=64, got {}",
                self.action_horizon
            )));
        }
        if self.action_dim == 0 || self.action_dim > 256 {
            return Err(Error::Other(format!(
                "molmoact2 action_dim must be in 1..=256, got {}",
                self.action_dim
            )));
        }
        if self.num_flow_steps == 0 {
            return Err(Error::Other(
                "molmoact2 num_flow_steps must be non-zero".into(),
            ));
        }
        if self.num_views == 0 {
            return Err(Error::Other("molmoact2 num_views must be non-zero".into()));
        }
        Ok(())
    }
}

fn round_up_multiple(value: usize, multiple: usize) -> usize {
    value.div_ceil(multiple) * multiple
}

fn usize_at(v: &serde_json::Value, name: &str, default: usize) -> usize {
    v.get(name)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or(default)
}

fn u32_at(v: &serde_json::Value, name: &str, default: u32) -> u32 {
    v.get(name)
        .and_then(|x| x.as_u64())
        .and_then(|x| u32::try_from(x).ok())
        .unwrap_or(default)
}

fn f32_at(v: &serde_json::Value, name: &str, default: f32) -> f32 {
    v.get(name)
        .and_then(|x| x.as_f64())
        .map(|x| x as f32)
        .unwrap_or(default)
}

/// Resolve `vit_layers` (negative = from the end of the configured depth) to
/// ascending built-block indices. The reference concatenates them in the order
/// listed, so the result keeps that order rather than sorting.
fn resolve_feature_layers(
    adapter: &serde_json::Value,
    configured_depth: usize,
    default: [usize; 2],
) -> [usize; 2] {
    let Some(items) = adapter.get("vit_layers").and_then(|x| x.as_array()) else {
        return default;
    };
    let resolve = |x: &serde_json::Value| -> Option<usize> {
        let raw = x.as_i64()?;
        if raw < 0 {
            usize::try_from(configured_depth as i64 + raw).ok()
        } else {
            usize::try_from(raw).ok()
        }
    };
    let mut out = default;
    if items.len() == 2 {
        if let (Some(a), Some(b)) = (resolve(&items[0]), resolve(&items[1])) {
            out = [a, b];
        }
    }
    out
}

/// `image_num_pos` is the authored patch count; the grid side follows from it.
/// Fall back to the image size when the checkpoint omits it.
fn resolve_patches_per_side(vit: &serde_json::Value, image_size: usize, patch_size: usize) -> usize {
    if let Some(pos) = vit.get("image_num_pos").and_then(|x| x.as_u64()) {
        let side = (pos as f64).sqrt().round() as usize;
        if side > 0 && side * side == pos as usize {
            return side;
        }
    }
    image_size / patch_size.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fields the reference checkpoint actually ships, trimmed to what this
    /// parser reads.
    const CHECKPOINT_LIKE: &str = r#"{
        "action_expert_config": {
            "ffn_multiple_of": 256, "hidden_size": 768, "mlp_ratio": 4.0,
            "num_heads": 8, "num_layers": 36, "qk_norm_eps": 1e-06,
            "timestep_embed_dim": 256
        },
        "adapter_config": {
            "head_dim": 72, "hidden_size": 1152, "intermediate_size": 9728,
            "num_attention_heads": 16, "num_key_value_heads": 16,
            "text_hidden_size": 2560, "vit_layers": [-3, -9]
        },
        "max_action_dim": 32,
        "max_action_horizon": 10,
        "flow_matching_num_steps": 10,
        "text_config": {
            "additional_vocab_size": 128, "head_dim": 128, "hidden_size": 2560,
            "intermediate_size": 9728, "layer_norm_eps": 1e-06,
            "num_attention_heads": 32, "num_hidden_layers": 36,
            "num_key_value_heads": 8, "rope_theta": 5000000.0,
            "vocab_size": 155648
        },
        "vit_config": {
            "head_dim": 72, "hidden_size": 1152, "image_num_pos": 729,
            "image_patch_size": 14, "intermediate_size": 4304,
            "layer_norm_eps": 1e-06, "num_attention_heads": 16,
            "num_hidden_layers": 27
        }
    }"#;

    #[test]
    fn parses_the_libero_checkpoint() {
        let cfg = Config::from_json_str(CHECKPOINT_LIKE).unwrap();
        assert_eq!(cfg.text.num_layers, 36);
        assert_eq!(cfg.text.num_kv_heads, 8);
        assert_eq!(cfg.text.additional_vocab_size, 128);
        assert_eq!(cfg.rope_theta, 5_000_000.0);
        // The adapter's negative indices resolve against the configured depth.
        assert_eq!(cfg.adapter.feature_layers, [24, 18]);
        // The reference builds only up to the deepest requested block.
        assert_eq!(cfg.vit.built_layers, 25);
        assert_eq!(cfg.vit.patches_per_image(), 729);
        assert_eq!(cfg.tokens_per_view(), 196);
        assert_eq!(cfg.image_tokens(), 392);
        assert_eq!(cfg.action.head_dim, 96);
        assert_eq!(cfg.action.intermediate_size, 3072);
        assert_eq!(cfg.action.context_width, 1024);
        assert_eq!(cfg.text.qkv_width(), 6144);
        assert_eq!(cfg.adapter.stacked_width(), 2304);
        assert_eq!(cfg.total_patches(), 1458);
    }

    /// A checkpoint declaring zero KV heads is a format error, not a panic:
    /// the divisibility check must not evaluate `num_heads % 0`.
    #[test]
    fn zero_kv_heads_is_an_error_not_a_panic() {
        let err = Config::from_json_str(r#"{"text_config":{"num_key_value_heads":0}}"#)
            .expect_err("zero kv heads must be refused");
        assert!(err.to_string().contains("kv_heads"), "{err}");
    }

    /// The 2×2 pooling of a 27-wide grid does not divide evenly; the reference
    /// pads to `ceil(27/2) = 14` per side and masks the missing patches.
    #[test]
    fn pools_a_grid_that_does_not_divide_evenly() {
        let cfg = Config::from_json_str(CHECKPOINT_LIKE).unwrap();
        assert_eq!(cfg.adapter.pool_side, 2);
        assert_eq!(cfg.vit.patches_per_side, 27);
        assert_eq!(cfg.tokens_per_view(), 196);
    }

    #[test]
    fn derives_the_action_mlp_width_from_the_ratio() {
        let raw = CHECKPOINT_LIKE.replace("\"mlp_ratio\": 4.0", "\"mlp_ratio\": 3.3");
        let cfg = Config::from_json_str(&raw).unwrap();
        // 768 * 3.3 = 2534.4 -> 2534 -> rounded up to the 256 multiple.
        assert_eq!(cfg.action.intermediate_size, 2560);
    }

    /// The built depth follows the deepest requested block, not the configured
    /// depth. That is what makes the shipped tower 25 blocks tall.
    #[test]
    fn builds_only_up_to_the_deepest_requested_vit_block() {
        let cfg = Config::from_json_str(CHECKPOINT_LIKE).unwrap();
        assert_eq!(cfg.adapter.deepest_layer(), 24);
        assert_eq!(cfg.vit.built_layers, 25);

        // Asking for the last two configured blocks raises the built depth to
        // the configured 27: the reference would build them, so the mismatch
        // would surface as missing weights rather than as a config error.
        let raw = CHECKPOINT_LIKE.replace("\"vit_layers\": [-3, -9]", "\"vit_layers\": [-1, -2]");
        let cfg = Config::from_json_str(&raw).unwrap();
        assert_eq!(cfg.adapter.feature_layers, [26, 25]);
        assert_eq!(cfg.vit.built_layers, 27);
    }

    #[test]
    fn rejects_an_action_expert_depth_that_cannot_consume_one_kv_per_text_layer() {
        let raw = CHECKPOINT_LIKE.replace("\"num_layers\": 36", "\"num_layers\": 12");
        assert!(Config::from_json_str(&raw)
            .unwrap_err()
            .to_string()
            .contains("must match text depth"));
    }
}
