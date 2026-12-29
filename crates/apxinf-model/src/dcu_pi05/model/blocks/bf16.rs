//! BF16 projections, attention, residuals and modulation for the three PI0.5 stacks.

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_dcu::native::{self, Activation, AttentionGeometry, DcuArena, DcuDeviceBytes, QkvRope};
use apxinf_dcu::DcuContext;
use half::bf16;
use std::sync::Arc;

use crate::dcu_pi05::config::{sinusoidal_time_embedding, Config, GemmaConfig};
use crate::dcu_pi05::model::PrefixKvCache;
use crate::dcu_pi05::weights::bf16::{DcuPi05Weights, LanguageLayer, Linear, VisionLayer};

/// Modulation for one flow step: per action layer, the `[3 * width]`
/// scale/shift/gate of the attention input and of the MLP input, plus the
/// final norm's.
pub struct StepModulation {
    attention: Vec<Tensor>,
    mlp: Vec<Tensor>,
    final_norm: Tensor,
}

fn vision_attention(c: &Config, views: usize) -> AttentionGeometry {
    AttentionGeometry {
        batch: views,
        q_tokens: c.patches_per_view(),
        q_heads: c.vision_heads,
        kv_heads: c.vision_heads,
        head_dim: c.vision_head_dim,
        kv_tokens: c.patches_per_view(),
        causal_query_start: None,
    }
}

fn gemma_attention(gemma: GemmaConfig, prefix: usize, tokens: usize) -> Result<AttentionGeometry> {
    Ok(AttentionGeometry {
        batch: 1,
        q_tokens: tokens,
        q_heads: gemma.num_heads,
        kv_heads: gemma.num_kv_heads,
        head_dim: gemma.head_dim,
        kv_tokens: prefix
            .checked_add(tokens)
            .ok_or(Error::Contract("pi05: KV length overflow"))?,
        causal_query_start: None,
    })
}

/// The same stream runs vision, prefix and action attention in sequence.
/// Reserve the largest of their workspaces once for all graph replays.
pub fn prepare_attention(ctx: &Arc<DcuContext>, c: &Config) -> Result<Option<Tensor>> {
    let prefix = c
        .patch_rows()
        .checked_add(c.max_token_len)
        .ok_or(Error::Contract("pi05: prefix length overflow"))?;
    let elements = [
        vision_attention(c, c.num_views),
        gemma_attention(c.language, 0, prefix)?,
        gemma_attention(c.action_expert, prefix, c.action_horizon)?,
    ]
    .iter()
    .map(|g| {
        native::attention_scratch_elements(g, native::attention_kernel(ctx.caps().base_arch(), g))
    })
    .max()
    .unwrap_or(0);
    if elements == 0 {
        return Ok(None);
    }
    let bytes = elements
        .checked_mul(DType::F32.size_in_bytes())
        .ok_or(Error::Contract("pi05: attention workspace overflow"))?;
    DcuArena::new(ctx, bytes)?
        .tensor(vec![elements], DType::F32)
        .map(Some)
}

/// The stored modulation views retain their allocation across requests.
pub fn prepare_modulation(
    ctx: &Arc<DcuContext>,
    c: &Config,
    w: &DcuPi05Weights,
) -> Result<Vec<StepModulation>> {
    // Two time projections and two modulation projections per layer
    // plus the final modulation. Every bias addition uses a second slot.
    let act = c.action_expert;
    let time = 4 * (2 * act.width).next_multiple_of(256);
    let modulation = 2 * (2 * act.depth + 1) * (6 * act.width).next_multiple_of(256);
    let bytes = (time + modulation)
        .checked_mul(c.num_flow_steps)
        .ok_or(Error::Contract("pi05: modulation workspace overflow"))?;
    let constants = DcuArena::new(ctx, bytes)?;
    let ops = Bf16Blocks {
        ctx,
        config: c,
        weights: w,
        arena: &constants,
        attention_scratch: None,
    };
    (0..c.num_flow_steps)
        .map(|step| {
            let time = c.flow_start_time * (1.0 - step as f32 / c.num_flow_steps as f32);
            let embedding: Vec<bf16> = sinusoidal_time_embedding(
                time,
                c.action_expert.width,
                c.time_min_period,
                c.time_max_period,
            )
            .into_iter()
            .map(bf16::from_f32)
            .collect();
            let embedding = ctx.to_device(&Tensor::from_bf16(
                vec![1, c.action_expert.width],
                &embedding,
            )?)?;
            let hidden = ops.linear_activation(&embedding, &w.time_mlp_in, Activation::Silu)?;
            let conditioning = ops.linear_activation(&hidden, &w.time_mlp_out, Activation::Silu)?;
            let project = |linear: &Linear| -> Result<Tensor> {
                let m = ops.linear(&conditioning, linear)?;
                m.reshape(vec![m.numel()])
            };
            Ok(StepModulation {
                attention: w
                    .action_layers
                    .iter()
                    .map(|l| project(&l.input_modulation))
                    .collect::<Result<_>>()?,
                mlp: w
                    .action_layers
                    .iter()
                    .map(|l| project(&l.post_attention_modulation))
                    .collect::<Result<_>>()?,
                final_norm: project(&w.action_final_modulation)?,
            })
        })
        .collect()
}

pub struct Bf16Blocks<'a> {
    pub ctx: &'a DcuContext,
    pub config: &'a Config,
    pub weights: &'a DcuPi05Weights,
    pub arena: &'a DcuArena,
    pub attention_scratch: Option<&'a Tensor>,
}

impl Bf16Blocks<'_> {
    fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        geometry: &AttentionGeometry,
        out: &Tensor,
    ) -> Result<()> {
        let kernel = native::attention_kernel(self.ctx.caps().base_arch(), geometry);
        native::attention(
            self.ctx,
            q,
            k,
            v,
            geometry,
            kernel,
            self.attention_scratch,
            out,
        )
    }

    fn tensor(&self, dims: &[usize]) -> Result<Tensor> {
        self.arena.tensor(dims.to_vec(), DType::BF16)
    }

    /// `x @ weight` alone, for projections whose bias a later fused kernel adds.
    fn matmul(&self, x: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let rows = x.numel() / x.shape().dims().last().copied().unwrap_or(1);
        let out = self.tensor(&[rows, weight.shape().dims()[1]])?;
        native::gemm(self.ctx, x, weight, &out)?;
        Ok(out)
    }

    /// `x @ W`, then the bias in a second rounding — CUDA's GEMM-then-bias.
    fn linear(&self, x: &Tensor, linear: &Linear) -> Result<Tensor> {
        self.linear_activation(x, linear, Activation::None)
    }

    fn linear_activation(
        &self,
        x: &Tensor,
        linear: &Linear,
        activation: Activation,
    ) -> Result<Tensor> {
        let projected = self.matmul(x, &linear.weight)?;
        if linear.bias.is_none() && activation == Activation::None {
            return Ok(projected);
        }
        let out = self.tensor(projected.shape().dims())?;
        native::bias_activation(self.ctx, &projected, linear.bias.as_ref(), activation, &out)?;
        Ok(out)
    }

    /// Packed gate/up GEMM followed by GeGLU.
    fn geglu(&self, x: &Tensor, gate_up: &Linear) -> Result<Tensor> {
        let packed = self.linear(x, gate_up)?;
        let dims = packed.shape().dims();
        let out = self.tensor(&[dims[0], dims[1] / 2])?;
        native::geglu(self.ctx, &packed, &out)?;
        Ok(out)
    }

    pub fn embed_patches(&self, patches: &Tensor) -> Result<Tensor> {
        let c = self.config;
        let w = self.weights;
        let projected = self.matmul(patches, &w.patch_embedding.weight)?;
        let hidden = self.tensor(projected.shape().dims())?;
        native::add_position(
            self.ctx,
            &projected,
            w.patch_embedding.bias.as_ref(),
            &w.position_embedding,
            c.patches_per_view(),
            &hidden,
        )?;
        Ok(hidden)
    }

    pub fn project_vision(&self, hidden: &Tensor) -> Result<Tensor> {
        let w = self.weights;
        let normalized = self.tensor(hidden.shape().dims())?;
        native::layer_norm(
            self.ctx,
            hidden,
            &w.vision_post_norm.weight,
            &w.vision_post_norm.bias,
            self.config.layer_norm_eps,
            &normalized,
        )?;
        self.linear(&normalized, &w.multimodal_projector)
    }

    pub fn vision_layer(&self, layer: &VisionLayer, input: &Tensor) -> Result<Tensor> {
        let c = self.config;
        let rows = input.shape().dims()[0];
        let width = c.vision_width;
        let normalized = self.tensor(&[rows, width])?;
        native::layer_norm(
            self.ctx,
            input,
            &layer.norm1.weight,
            &layer.norm1.bias,
            c.layer_norm_eps,
            &normalized,
        )?;
        let qkv = self.matmul(&normalized, &layer.qkv.weight)?;
        let heads = [rows, c.vision_heads, c.vision_head_dim];
        let (q, k, v) = (
            self.tensor(&heads)?,
            self.tensor(&heads)?,
            self.tensor(&heads)?,
        );
        native::split_qkv_bias(self.ctx, &qkv, layer.qkv.bias.as_ref(), &q, &k, &v)?;
        let attention = self.tensor(&[rows, width])?;
        self.attention(
            &q,
            &k,
            &v,
            &vision_attention(c, rows / c.patches_per_view()),
            &attention,
        )?;
        let projected = self.matmul(&attention, &layer.output.weight)?;
        let (hidden, normalized) = (self.tensor(&[rows, width])?, self.tensor(&[rows, width])?);
        native::bias_residual_layer_norm(
            self.ctx,
            &projected,
            layer.output.bias.as_ref(),
            input,
            &layer.norm2.weight,
            &layer.norm2.bias,
            c.layer_norm_eps,
            &hidden,
            &normalized,
        )?;
        let activated = self.linear_activation(&normalized, &layer.fc1, Activation::GeluTanh)?;
        let projected = self.matmul(&activated, &layer.fc2.weight)?;
        let out = self.tensor(&[rows, width])?;
        native::bias_residual(self.ctx, &projected, layer.fc2.bias.as_ref(), &hidden, &out)?;
        Ok(out)
    }

    pub fn embed_prefix(
        &self,
        vision: &Tensor,
        token_ids: &DcuDeviceBytes,
        token_count: usize,
    ) -> Result<Tensor> {
        let width = self.config.language.width;
        let language = self.tensor(&[token_count, width])?;
        native::embedding(
            self.ctx,
            &self.weights.token_embedding,
            token_ids,
            native::EmbeddingScale::SqrtWidth,
            &language,
        )?;
        let vision_rows = vision.shape().dims()[0];
        let prefix = self.tensor(&[vision_rows + token_count, width])?;
        native::copy_rows(self.ctx, vision, &prefix, 0)?;
        native::copy_rows(self.ctx, &language, &prefix, vision_rows)?;
        Ok(prefix)
    }

    pub fn language_layer(
        &self,
        layer: &LanguageLayer,
        input: &Tensor,
        compute_tail: bool,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let c = self.config;
        let lang = c.language;
        let tokens = input.shape().dims()[0];
        let kv = [tokens + c.action_horizon, lang.num_kv_heads, lang.head_dim];
        let (key, value) = (self.tensor(&kv)?, self.tensor(&kv)?);
        let normalized = self.tensor(&[tokens, lang.width])?;
        native::rms_norm(
            self.ctx,
            input,
            &layer.input_norm_scale,
            c.rms_norm_eps,
            &normalized,
        )?;
        let qkv = self.matmul(&normalized, &layer.qkv.weight)?;
        let q = self.tensor(&[tokens, lang.num_heads, lang.head_dim])?;
        let rope = QkvRope {
            q_heads: lang.num_heads,
            kv_heads: lang.num_kv_heads,
            head_dim: lang.head_dim,
            theta: c.rope_theta,
            position_offset: 0,
        };
        native::split_qkv_rope(
            self.ctx,
            &qkv,
            layer.qkv.bias.as_ref(),
            &rope,
            &q,
            &key,
            &value,
            0,
        )?;
        if !compute_tail {
            return Ok((input.clone(), key, value));
        }
        let attention = self.tensor(&[tokens, lang.num_heads * lang.head_dim])?;
        self.attention(
            &q,
            &key,
            &value,
            &gemma_attention(lang, 0, tokens)?,
            &attention,
        )?;
        let projected = self.matmul(&attention, &layer.output.weight)?;
        let (hidden, normalized) = (
            self.tensor(&[tokens, lang.width])?,
            self.tensor(&[tokens, lang.width])?,
        );
        native::bias_residual_rms_norm(
            self.ctx,
            &projected,
            layer.output.bias.as_ref(),
            input,
            &layer.post_attention_norm_scale,
            c.rms_norm_eps,
            &hidden,
            &normalized,
        )?;
        let activated = self.geglu(&normalized, &layer.gate_up)?;
        let projected = self.matmul(&activated, &layer.down.weight)?;
        let out = self.tensor(&[tokens, lang.width])?;
        native::bias_residual(
            self.ctx,
            &projected,
            layer.down.bias.as_ref(),
            &hidden,
            &out,
        )?;
        Ok((out, key, value))
    }

    // Each layer produces the normalized input for its successor.
    pub fn action_input(
        &self,
        state: &Tensor,
        modulation: &StepModulation,
    ) -> Result<(Tensor, Tensor)> {
        let hidden = self.linear(state, &self.weights.action_in)?;
        let normalized = self.tensor(hidden.shape().dims())?;
        native::ada_rms_norm(
            self.ctx,
            &hidden,
            &modulation.attention[0],
            self.config.rms_norm_eps,
            &normalized,
        )?;
        Ok((hidden, normalized))
    }

    pub fn action_layer(
        &self,
        index: usize,
        input: &Tensor,
        normalized: &Tensor,
        modulation: &StepModulation,
        prefix: &PrefixKvCache,
    ) -> Result<(Tensor, Tensor)> {
        let layer = &self.weights.action_layers[index];
        let attention_modulation = &modulation.attention[index];
        let mlp_modulation = &modulation.mlp[index];
        let next_norm_modulation = modulation
            .attention
            .get(index + 1)
            .unwrap_or(&modulation.final_norm);
        let (key, value) = (&prefix.keys[index], &prefix.values[index]);
        let prefix_tokens = prefix.tokens;
        let c = self.config;
        let act = c.action_expert;
        let tokens = input.shape().dims()[0];
        let qkv = self.matmul(normalized, &layer.qkv.weight)?;
        let q = self.tensor(&[tokens, act.num_heads, act.head_dim])?;
        let rope = QkvRope {
            q_heads: act.num_heads,
            kv_heads: act.num_kv_heads,
            head_dim: act.head_dim,
            theta: c.rope_theta,
            position_offset: prefix_tokens,
        };
        native::split_qkv_rope(
            self.ctx,
            &qkv,
            layer.qkv.bias.as_ref(),
            &rope,
            &q,
            key,
            value,
            prefix_tokens,
        )?;
        let attention = self.tensor(&[tokens, act.num_heads * act.head_dim])?;
        self.attention(
            &q,
            key,
            value,
            &gemma_attention(act, prefix_tokens, tokens)?,
            &attention,
        )?;
        let projected = self.matmul(&attention, &layer.output.weight)?;
        let (hidden, normalized) = (
            self.tensor(&[tokens, act.width])?,
            self.tensor(&[tokens, act.width])?,
        );
        native::ada_gate_residual_rms_norm(
            self.ctx,
            &projected,
            input,
            attention_modulation,
            mlp_modulation,
            c.rms_norm_eps,
            &hidden,
            &normalized,
        )?;
        let activated = self.geglu(&normalized, &layer.gate_up)?;
        let projected = self.matmul(&activated, &layer.down.weight)?;
        let (out, out_normalized) = (
            self.tensor(&[tokens, act.width])?,
            self.tensor(&[tokens, act.width])?,
        );
        native::ada_gate_residual_rms_norm(
            self.ctx,
            &projected,
            &hidden,
            mlp_modulation,
            next_norm_modulation,
            c.rms_norm_eps,
            &out,
            &out_normalized,
        )?;
        Ok((out, out_normalized))
    }

    pub fn euler_step(&self, state: &Tensor, normalized: &Tensor, dt: f32) -> Result<Tensor> {
        let velocity = self.linear(normalized, &self.weights.action_out)?;
        let next = self.tensor(state.shape().dims())?;
        native::euler_update(self.ctx, state, &velocity, dt, &next)?;
        Ok(next)
    }
}
