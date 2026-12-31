use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use apxinf_core::{Error, Result};
use serde::Deserialize;

use super::model::flow::{FlowConfig, FlowStep};

/// Geometry from the official Nano `config.json`. Tensor values and the
/// training export's processor/statistics manifests are separate assets.
#[derive(Debug)]
pub struct CheckpointGeometry {
    text: TextConfig,
    vision: VisionConfig,
    action: ActionConfig,
    flow: Vec<FlowStep>,
    rotary_dim: usize,
    vision_tokens: VisionTokens,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

/// Checkpoint token IDs for a vision span in the prompt.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct VisionTokens {
    pub image_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct Manifest {
    #[serde(default)]
    model_type: Option<String>,
    text_config: TextConfig,
    vision_config: VisionConfig,
    vla_config: ActionConfig,
    #[serde(flatten)]
    vision_tokens: VisionTokens,
}

#[derive(Debug, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layer_types: Vec<LayerKind>,
    num_hidden_layers: Option<usize>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_parameters: RopeConfig,
    attn_output_gate: bool,
    hidden_act: String,
    attention_bias: bool,
}

#[derive(Debug, Deserialize)]
pub struct RopeConfig {
    rope_type: String,
    mrope_interleaved: bool,
    mrope_section: [usize; 3],
    pub rope_theta: f32,
    #[serde(default = "full_rotation")]
    partial_rotary_factor: f64,
}

#[derive(Debug, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    hidden_act: String,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
}

#[derive(Debug, Deserialize)]
pub struct ActionConfig {
    dim_inputs: [usize; 2],
    pub action_hidden_size: usize,
    pub action_mlp_intermediate_size: usize,
    pub adarms_cond_dim: usize,
    use_mot: bool,
    norm_moe: bool,
    mlp_moe: bool,
    use_adarms: bool,
    action_linear_attention: bool,
    causal_action_attention_mask: bool,
    use_state_string_representation: bool,
    #[serde(default)]
    use_x_pred: bool,
    noise_scheduler: FlowConfig,
}

impl CheckpointGeometry {
    pub fn load(root: &Path) -> Result<Self> {
        let path = root.join("config.json");
        let file = File::open(&path)
            .map_err(|err| Error::Other(format!("open Nano {}: {err}", path.display())))?;
        Self::parse(BufReader::new(file))
            .map_err(|err| Error::Other(format!("Nano {}: {err}", path.display())))
    }

    pub fn parse(reader: impl Read) -> Result<Self> {
        let Manifest {
            model_type,
            text_config: text,
            vision_config: vision,
            vla_config: action,
            vision_tokens,
        } = serde_json::from_reader(reader)
            .map_err(|err| Error::Other(format!("invalid Nano checkpoint JSON: {err}")))?;
        if model_type.as_deref().is_some_and(|name| name != "qwen3_5") {
            return Err(Error::Contract("Nano requires Qwen3.5 checkpoint metadata"));
        }
        let VisionTokens {
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
        } = vision_tokens;
        if image_token_id == vision_start_token_id
            || image_token_id == vision_end_token_id
            || vision_start_token_id == vision_end_token_id
        {
            return Err(Error::Contract("Nano vision token IDs must be distinct"));
        }
        let rotary_dim = text.validate()?;
        vision.validate(text.hidden_size)?;
        action.validate(text.hidden_size)?;
        let flow = action.noise_scheduler.steps()?;
        Ok(Self {
            text,
            vision,
            action,
            flow,
            rotary_dim,
            vision_tokens,
        })
    }

    pub fn text(&self) -> &TextConfig {
        &self.text
    }

    pub fn vision(&self) -> &VisionConfig {
        &self.vision
    }

    pub fn action(&self) -> &ActionConfig {
        &self.action
    }

    pub fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    pub fn mrope_section(&self) -> [usize; 3] {
        self.text.rope_parameters.mrope_section
    }

    pub fn prompt_kv_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.text
            .layer_types
            .iter()
            .enumerate()
            .filter_map(|(index, kind)| (*kind == LayerKind::FullAttention).then_some(index))
    }

    pub fn vision_tokens(&self) -> VisionTokens {
        self.vision_tokens
    }

    pub fn flow_steps(&self) -> &[FlowStep] {
        &self.flow
    }
}

impl TextConfig {
    fn validate(&self) -> Result<usize> {
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.head_dim == 0
            || !divisible(self.num_attention_heads, self.num_key_value_heads)
            || !divisible(self.linear_num_value_heads, self.linear_num_key_heads)
            || self.linear_key_head_dim == 0
            || self.linear_value_head_dim == 0
            || self.linear_conv_kernel_dim == 0
            || !self.layer_types.contains(&LayerKind::FullAttention)
            || self
                .num_hidden_layers
                .is_some_and(|count| count != self.layer_types.len())
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.attn_output_gate
            || self.attention_bias
            || self.hidden_act != "silu"
        {
            return Err(Error::Contract("unsupported Nano text configuration"));
        }
        let rope = &self.rope_parameters;
        let rotated = self.head_dim as f64 * rope.partial_rotary_factor;
        let width = rotated as usize;
        let section_width = rope
            .mrope_section
            .iter()
            .try_fold(0usize, |sum, &band| sum.checked_add(band));
        if !(2..=self.head_dim).contains(&width)
            || width % 2 != 0
            || width as f64 != rotated
            || section_width != Some(width / 2)
            || !rope.rope_theta.is_finite()
            || rope.rope_theta <= 0.0
            || !rope.mrope_interleaved
            || rope.rope_type != "default"
        {
            return Err(Error::Contract("unsupported Nano interleaved M-RoPE"));
        }
        Ok(width)
    }
}

impl VisionConfig {
    fn validate(&self, text_width: usize) -> Result<()> {
        let grid = self.num_position_embeddings.isqrt();
        if self.depth == 0
            || !divisible(self.hidden_size, self.num_heads)
            || self.intermediate_size == 0
            || self.in_channels != 3
            || self.patch_size == 0
            || self.temporal_patch_size != 2
            || self.spatial_merge_size == 0
            || self.out_hidden_size != text_width
            || grid == 0
            || grid * grid != self.num_position_embeddings
            || self.hidden_act != "gelu_pytorch_tanh"
            || !self.deepstack_visual_indexes.is_empty()
        {
            return Err(Error::Contract("unsupported Nano vision configuration"));
        }
        Ok(())
    }
}

impl ActionConfig {
    fn validate(&self, text_width: usize) -> Result<()> {
        if self.dim_inputs != [text_width, self.action_hidden_size]
            || self.action_hidden_size == 0
            || self.action_mlp_intermediate_size == 0
            || self.adarms_cond_dim == 0
            || !self.use_mot
            || !self.norm_moe
            || !self.mlp_moe
            || !self.use_adarms
            || self.action_linear_attention
            || self.causal_action_attention_mask
            || !self.use_state_string_representation
            || self.use_x_pred
        {
            return Err(Error::Contract(
                "unsupported Nano action expert configuration",
            ));
        }
        Ok(())
    }
}

fn full_rotation() -> f64 {
    1.0
}

fn divisible(numerator: usize, denominator: usize) -> bool {
    denominator != 0 && numerator != 0 && numerator % denominator == 0
}
