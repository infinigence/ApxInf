//! π0.5 BF16 dataflow on HIP: vision → prefix KV → fixed-step flow matching.
//!
//! Each layer follows the CUDA BF16 blocks (`pi05/model/blocks/bf16.rs`)
//! operator for operator on `apxinf_hip::native`, so the two implementations
//! round at the same points and their stages can be compared directly — by
//! design, not by sharing code. Every activation comes from the caller's
//! [`HipArena`] in a fixed order, so a run allocates the same addresses each
//! time; nothing synchronizes until the caller reads a result.
//!
//! Two deliberate differences from CUDA, neither of which changes a value:
//! the per-step modulation vectors depend only on the fixed time schedule, so
//! they are computed once at construction rather than every inference; and the
//! language layers write K/V straight into the prefix cache, which already has
//! the action expert's rows reserved, instead of copying them into it.

use std::sync::Arc;

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_hip::native::{self, Activation, AttentionGeometry, HipArena, HipDeviceBytes, QkvRope};
use apxinf_hip::HipContext;
use half::bf16;

use super::super::config::Config;
use super::super::math::sinusoidal_time_embedding;
use super::super::weights::Checkpoint;
use super::super::weights::{ActionLayer, HipPi05Weights, LanguageLayer, Linear, VisionLayer};

/// Per-layer K and V of the prefix, `[prefix + action_horizon, kv_heads, head_dim]`.
/// Rows `[0, tokens)` hold the prefix; each denoise step overwrites the rest
/// with the action tokens' K/V before attending over all of them.
pub struct PrefixKvCache {
    pub keys: Vec<Tensor>,
    pub values: Vec<Tensor>,
    pub tokens: usize,
}

/// Device-side padding mask and action RoPE offset for fixed-shape padded
/// prefix graphs.
///
/// `gap_pair` holds `[gap_start, gap_end]` as two `i32` values on the device;
/// `action_pos_offset` holds `vision_rows + real_token_count` as one `i32`
/// on the device. Both live at fixed addresses inside `HipPi05Prepared` and
/// are updated in `bind_inputs` before replaying the captured graph.
/// Device-side RLinf approximate RTC guidance buffers, allocated in the plan.
pub struct RtcApproxGuidance<'a> {
    pub target: &'a Tensor,
    pub mask: &'a Tensor,
    pub guidance_scale: &'a Tensor,
}

#[derive(Clone, Copy)]
pub struct PrefixMask<'a> {
    pub gap_pair: &'a HipDeviceBytes,
    pub action_pos_offset: &'a HipDeviceBytes,
}

/// Modulation for one flow step: per action layer, the `[3 * width]`
/// scale/shift/gate of the attention input and of the MLP input, plus the
/// final norm's.
struct StepModulation {
    attention: Vec<Tensor>,
    mlp: Vec<Tensor>,
    final_norm: Tensor,
}

pub struct HipPi05Model {
    ctx: Arc<HipContext>,
    config: Arc<Config>,
    weights: HipPi05Weights,
    modulation: Vec<StepModulation>,
    /// Owns the modulation tensors; never reset.
    constants: HipArena,
}

/// Allocation and the two compound steps every layer repeats.
struct Ops<'a> {
    ctx: &'a HipContext,
    arena: &'a HipArena,
}

impl Ops<'_> {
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

    /// Attention with the default kernel for its geometry; split-KV scratch
    /// comes from the arena, so its address is as fixed as any activation's.
    fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        geometry: &AttentionGeometry,
        out: &Tensor,
    ) -> Result<()> {
        let kernel = native::attention_kernel(self.ctx.caps().base_arch(), geometry);
        let elements = native::attention_scratch_elements(geometry, kernel);
        let scratch = (elements > 0)
            .then(|| self.arena.tensor(vec![elements], DType::F32))
            .transpose()?;
        native::attention(self.ctx, q, k, v, geometry, kernel, scratch.as_ref(), out)
    }

    /// Packed gate/up GEMM followed by GeGLU.
    fn geglu(&self, x: &Tensor, gate_up: &Linear) -> Result<Tensor> {
        let packed = self.linear(x, gate_up)?;
        let dims = packed.shape().dims();
        let out = self.tensor(&[dims[0], dims[1] / 2])?;
        native::geglu(self.ctx, &packed, &out)?;
        Ok(out)
    }

    /// [`Ops::geglu`](Self::geglu) writing its output k-major
    /// (`[inner, stride]` with the row count padded up to a multiple of
    /// 16), so the down projection runs as [`native::gemm_nt`]: on gfx1151
    /// the language down GEMM (522x16384x2048) picks a better-tiled Tensile
    /// kernel from the op(B)=T family -- 1086 vs 1330 us per call, the
    /// census in devlocal/pi05-hip/perf/langdown_* -- and the padded
    /// 32-B-aligned strips keep the transposed stores off misaligned-sector
    /// read-modify-write (the unpadded 522-row layout measured 2.2x the
    /// m-major kernel's time on the full-size cold-output probe,
    /// perf/geglu_t_probe.cpp; padding brings it to 1.37x). The action
    /// expert keeps the m-major path: its down shape (10x4096x1024) did not
    /// win on NT in the same census.
    fn geglu_transposed(&self, x: &Tensor, gate_up: &Linear) -> Result<Tensor> {
        let packed = self.linear(x, gate_up)?;
        let dims = packed.shape().dims();
        let stride = dims[0].next_multiple_of(16);
        let out = self.tensor(&[dims[1] / 2, stride])?;
        native::geglu_transposed(self.ctx, &packed, &out)?;
        Ok(out)
    }
}

impl HipPi05Model {
    pub fn new(ctx: Arc<HipContext>, config: Arc<Config>, checkpoint: &Checkpoint) -> Result<Self> {
        config.validate()?;
        let weights = HipPi05Weights::from_checkpoint(checkpoint, &ctx)?;
        if weights.vision_layers.len() != config.vision_depth
            || weights.language_layers.len() != config.language.depth
            || weights.action_layers.len() != config.action_expert.depth
        {
            return Err(Error::Other(
                "π0.5 HIP: weight depth does not match the config".into(),
            ));
        }
        let constants = HipArena::new(&ctx, 64 << 20)?;
        let mut model = Self {
            ctx,
            config,
            weights,
            modulation: Vec::new(),
            constants,
        };
        model.modulation = model.prepare_modulation_for(
            model
                .config
                .num_buffer_slots
                .unwrap_or(model.config.num_flow_steps),
        )?;
        model.ctx.synchronize()?;
        Ok(model)
    }

    pub fn config(&self) -> &Arc<Config> {
        &self.config
    }

    pub fn context(&self) -> &Arc<HipContext> {
        &self.ctx
    }

    fn ops<'a>(&'a self, arena: &'a HipArena) -> Ops<'a> {
        Ops {
            ctx: &self.ctx,
            arena,
        }
    }

    /// Bytes of arena one inference over `token_count` prompt tokens uses,
    /// with headroom. Counts the same allocations, in the same order, as the
    /// stage methods below.
    pub fn arena_bytes(config: &Config, token_count: usize) -> usize {
        let mut total = 0usize;
        let mut add = |elements: usize| total += (elements * 2).next_multiple_of(256);
        let (vw, vm) = (config.vision_width, config.vision_mlp_dim);
        let rows = config.num_views * config.patches_per_view();
        let lang = config.language;
        let act = config.action_expert;
        // Vision: patch embedding, layers, post-norm and projector.
        add(rows * vw);
        add(rows * vw);
        for _ in 0..config.vision_depth {
            for width in [vw, 3 * vw, vw, vw, vw, vw, vw, vw, vw, vm, vm, vw, vw] {
                add(rows * width);
            }
        }
        for width in [vw, lang.width, lang.width] {
            add(rows * width);
        }
        // Prefix embedding.
        let prefix = rows + token_count;
        add(token_count * lang.width);
        add(prefix * lang.width);
        // Language layers and the prefix cache.
        let cache_rows = prefix + config.buffer_rows();
        for _ in 0..lang.depth {
            add(cache_rows * lang.num_kv_heads * lang.head_dim);
            add(cache_rows * lang.num_kv_heads * lang.head_dim);
            let attention = lang.num_heads * lang.head_dim;
            for width in [
                lang.width,
                lang.qkv_width(),
                attention,
                attention,
                lang.width,
                lang.width,
                lang.width,
            ] {
                add(prefix * width);
            }
            // The k-major geglu output pads its row count up to a multiple
            // of 16 (see `Ops::geglu_transposed`); the packed input and the
            // down-projection intermediates stay at the true prefix.
            let mlp_rows = prefix.next_multiple_of(16);
            add(prefix * 2 * lang.mlp_dim);
            add(mlp_rows * lang.mlp_dim);
            add(prefix * lang.width);
            add(prefix * lang.width);
        }
        // Flow steps.
        let h = config.buffer_rows();
        // Attention scratch (split-KV partials, F32) for every attention call:
        // 27 vision, 17 language (the last layer stops before attention), and
        // one per action layer per flow step. Sized for the scratch-maximal
        // kernel choice (gfx1151); other architectures use none of it.
        let scratch = |g: AttentionGeometry| {
            let elements =
                native::attention_scratch_elements(&g, native::attention_kernel("gfx1151", &g));
            if elements == 0 {
                0
            } else {
                (elements * 4).next_multiple_of(256)
            }
        };
        let vision_attention = AttentionGeometry {
            batch: config.num_views,
            q_tokens: config.patches_per_view(),
            q_heads: config.vision_heads,
            kv_heads: config.vision_heads,
            head_dim: config.vision_head_dim,
            kv_tokens: config.patches_per_view(),
       causal_query_start: None,
        };
        let prefix_attention = AttentionGeometry {
            batch: 1,
            q_tokens: prefix,
            q_heads: lang.num_heads,
            kv_heads: lang.num_kv_heads,
            head_dim: lang.head_dim,
            kv_tokens: prefix,
       causal_query_start: None,
        };
        // Streaming runs `num_buffer_slots` windows of `action_horizon` rows
        // rather than one call over the whole buffer, so the scratch is sized
        // for the window and the windows share it.
        let action_attention = AttentionGeometry {
            batch: 1,
            q_tokens: config.action_horizon,
            q_heads: act.num_heads,
            kv_heads: act.num_kv_heads,
            head_dim: act.head_dim,
            kv_tokens: prefix + config.action_horizon,
            causal_query_start: None,
        };
        // One pass per inference under streaming: a pass advances every slot
        // once, however many flow steps the non-streaming config names.
        let action_passes = if config.streaming() {
            1
        } else {
            config.num_flow_steps
        };
        let attention_scratch = config.vision_depth * scratch(vision_attention)
            + lang.depth.saturating_sub(1) * scratch(prefix_attention)
            + action_passes * act.depth * scratch(action_attention);
        for _ in 0..action_passes {
            add(h * act.width);
            add(h * act.width);
            add(h * act.width);
            for _ in 0..act.depth {
                let attention = act.num_heads * act.head_dim;
                for width in [
                    act.qkv_width(),
                    attention,
                    attention,
                    act.width,
                    act.width,
                    act.width,
                ] {
                    add(h * width);
                }
                for width in [
                    2 * act.mlp_dim,
                    act.mlp_dim,
                    act.width,
                    act.width,
                    act.width,
                ] {
                    add(h * width);
                }
            }
            for _ in 0..3 {
                add(h * config.action_dim);
            }
        }
        let total = total + attention_scratch;
        total + total / 8 + (32 << 20)
    }

    /// Patches `[views * patches_per_view, 3 * patch²]` → vision tokens at the
    /// language width.
    pub fn encode_vision(&self, arena: &HipArena, patches: &Tensor) -> Result<Tensor> {
        let ops = self.ops(arena);
        let c = &self.config;
        let w = &self.weights;
        let projected = ops.matmul(patches, &w.patch_embedding.weight)?;
        let mut hidden = ops.tensor(projected.shape().dims())?;
        native::add_position(
            &self.ctx,
            &projected,
            w.patch_embedding.bias.as_ref(),
            &w.position_embedding,
            c.patches_per_view(),
            &hidden,
        )?;
        for layer in &w.vision_layers {
            hidden = self.vision_layer(&ops, layer, &hidden)?;
        }
        let normalized = ops.tensor(hidden.shape().dims())?;
        native::layer_norm(
            &self.ctx,
            &hidden,
            &w.vision_post_norm.weight,
            &w.vision_post_norm.bias,
            c.layer_norm_eps,
            &normalized,
        )?;
        let projected = ops.tensor(&[hidden.shape().dims()[0], c.language.width])?;
        native::gemm(
            &self.ctx,
            &normalized,
            &w.multimodal_projector.weight,
            &projected,
        )?;
        let out = ops.tensor(projected.shape().dims())?;
        native::bias_activation(
            &self.ctx,
            &projected,
            w.multimodal_projector.bias.as_ref(),
            Activation::None,
            &out,
        )?;
        Ok(out)
    }

    fn vision_layer(&self, ops: &Ops, layer: &VisionLayer, input: &Tensor) -> Result<Tensor> {
        let c = &self.config;
        let rows = input.shape().dims()[0];
        let width = c.vision_width;
        let normalized = ops.tensor(&[rows, width])?;
        native::layer_norm(
            &self.ctx,
            input,
            &layer.norm1.weight,
            &layer.norm1.bias,
            c.layer_norm_eps,
            &normalized,
        )?;
        let qkv = ops.tensor(&[rows, 3 * width])?;
        native::gemm(&self.ctx, &normalized, &layer.qkv.weight, &qkv)?;
        let heads = [rows, c.vision_heads, c.vision_head_dim];
        let (q, k, v) = (
            ops.tensor(&heads)?,
            ops.tensor(&heads)?,
            ops.tensor(&heads)?,
        );
        native::split_qkv_bias(&self.ctx, &qkv, layer.qkv.bias.as_ref(), &q, &k, &v)?;
        let attention = ops.tensor(&[rows, width])?;
        let per_view = c.patches_per_view();
        ops.attention(
            &q,
            &k,
            &v,
            &AttentionGeometry {
                batch: rows / per_view,
                q_tokens: per_view,
                q_heads: c.vision_heads,
                kv_heads: c.vision_heads,
                head_dim: c.vision_head_dim,
                kv_tokens: per_view,
                causal_query_start: None,
            },
            &attention,
        )?;
        let projected = ops.tensor(&[rows, width])?;
        native::gemm(&self.ctx, &attention, &layer.output.weight, &projected)?;
        let (hidden, normalized) = (ops.tensor(&[rows, width])?, ops.tensor(&[rows, width])?);
        native::bias_residual_layer_norm(
            &self.ctx,
            &projected,
            layer.output.bias.as_ref(),
            input,
            &layer.norm2.weight,
            &layer.norm2.bias,
            c.layer_norm_eps,
            &hidden,
            &normalized,
        )?;
        let activated = ops.linear_activation(&normalized, &layer.fc1, Activation::GeluTanh)?;
        let projected = ops.tensor(&[rows, width])?;
        native::gemm(&self.ctx, &activated, &layer.fc2.weight, &projected)?;
        let out = ops.tensor(&[rows, width])?;
        native::bias_residual(
            &self.ctx,
            &projected,
            layer.fc2.bias.as_ref(),
            &hidden,
            &out,
        )?;
        Ok(out)
    }

    /// Vision tokens followed by the scaled embeddings of the first
    /// `token_count` ids: the `[prefix, language_width]` prefix.
    pub fn embed_prefix(
        &self,
        arena: &HipArena,
        vision: &Tensor,
        token_ids: &HipDeviceBytes,
        token_count: usize,
    ) -> Result<Tensor> {
        if token_count == 0 || token_count > self.config.max_token_len {
            return Err(Error::Other(format!(
                "π0.5 token count must be in 1..={}, got {token_count}",
                self.config.max_token_len
            )));
        }
        let ops = self.ops(arena);
        let width = self.config.language.width;
        let language = ops.tensor(&[token_count, width])?;
        native::embedding(
            &self.ctx,
            &self.weights.token_embedding,
            token_ids,
            native::EmbeddingScale::SqrtWidth,
            &language,
        )?;
        let vision_rows = vision.shape().dims()[0];
        let prefix = ops.tensor(&[vision_rows + token_count, width])?;
        native::copy_rows(&self.ctx, vision, &prefix, 0)?;
        native::copy_rows(&self.ctx, &language, &prefix, vision_rows)?;
        Ok(prefix)
    }

    /// The language model over the prefix, keeping only each layer's K/V. The
    /// last layer stops after its QKV projection: nothing reads its output.
    pub fn prefix_forward(&self, arena: &HipArena, prefix: &Tensor) -> Result<PrefixKvCache> {
        self.prefix_forward_masked(arena, prefix, None)
    }

    pub fn prefix_forward_masked(
        &self,
        arena: &HipArena,
        prefix: &Tensor,
        mask: Option<&PrefixMask<'_>>,
    ) -> Result<PrefixKvCache> {
        let ops = self.ops(arena);
        let c = &self.config;
        let lang = c.language;
        let tokens = prefix.shape().dims()[0];
        // The action tokens are appended to this cache, and a streaming plan
        // writes `slots` chunks into it, not one.
        let cache_rows = tokens + c.buffer_rows();
        let mut hidden = prefix.clone();
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        for (index, layer) in self.weights.language_layers.iter().enumerate() {
            let kv = [cache_rows, lang.num_kv_heads, lang.head_dim];
            let (key, value) = (ops.tensor(&kv)?, ops.tensor(&kv)?);
            let last = index + 1 == lang.depth;
            hidden = self.language_layer(&ops, layer, &hidden, &key, &value, !last, mask)?;
            keys.push(key);
            values.push(value);
        }
        Ok(PrefixKvCache {
            keys,
            values,
            tokens,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn language_layer(
        &self,
        ops: &Ops,
        layer: &LanguageLayer,
        input: &Tensor,
        key: &Tensor,
        value: &Tensor,
        compute_tail: bool,
        mask: Option<&PrefixMask<'_>>,
    ) -> Result<Tensor> {
        let c = &self.config;
        let lang = c.language;
        let tokens = input.shape().dims()[0];
        let normalized = ops.tensor(&[tokens, lang.width])?;
        native::rms_norm(
            &self.ctx,
            input,
            &layer.input_norm_scale,
            c.rms_norm_eps,
            &normalized,
        )?;
        let qkv = ops.matmul(&normalized, &layer.qkv.weight)?;
        let q = ops.tensor(&[tokens, lang.num_heads, lang.head_dim])?;
        let rope = QkvRope {
            q_heads: lang.num_heads,
            kv_heads: lang.num_kv_heads,
            head_dim: lang.head_dim,
            theta: c.rope_theta,
            position_offset: 0,
        };
        native::split_qkv_rope(
            &self.ctx,
            &qkv,
            layer.qkv.bias.as_ref(),
            &rope,
            &q,
            key,
            value,
            0,
        )?;
        if !compute_tail {
            return Ok(input.clone());
        }
        let attention = ops.tensor(&[tokens, lang.num_heads * lang.head_dim])?;
        let geom = AttentionGeometry {
            batch: 1,
            q_tokens: tokens,
            q_heads: lang.num_heads,
            kv_heads: lang.num_kv_heads,
            head_dim: lang.head_dim,
            kv_tokens: tokens,
            causal_query_start: None,
        };
        if let Some(mask) = mask {
            if lang.num_kv_heads == 1 && lang.head_dim == 256 {
                native::attention_prefix_wmma_masked(
                    &self.ctx,
                    &q,
                    key,
                    value,
                    &geom,
                    &attention,
                    mask.gap_pair,
                )?;
            } else {
                ops.attention(&q, key, value, &geom, &attention)?;
            }
        } else {
            ops.attention(&q, key, value, &geom, &attention)?;
        }
        let projected = ops.tensor(&[tokens, lang.width])?;
        native::gemm(&self.ctx, &attention, &layer.output.weight, &projected)?;
        let (hidden, normalized) = (
            ops.tensor(&[tokens, lang.width])?,
            ops.tensor(&[tokens, lang.width])?,
        );
        native::bias_residual_rms_norm(
            &self.ctx,
            &projected,
            layer.output.bias.as_ref(),
            input,
            &layer.post_attention_norm_scale,
            c.rms_norm_eps,
            &hidden,
            &normalized,
        )?;
        // The k-major pair is the measured path for the checkpoint's 16384
        // width, but the transposed kernel only exists for whole 128-column
        // tiles and its C entry refuses anything else. A valid custom config
        // (the public loader takes one, synthetic weights included) must keep
        // the general m-major GeGLU + GEMM path the port had before.
        let projected = ops.tensor(&[tokens, lang.width])?;
        if lang.mlp_dim % 128 == 0 {
            let activated = ops.geglu_transposed(&normalized, &layer.gate_up)?;
            native::gemm_nt(&self.ctx, &activated, &layer.down.weight, &projected)?;
        } else {
            let activated = ops.geglu(&normalized, &layer.gate_up)?;
            native::gemm(&self.ctx, &activated, &layer.down.weight, &projected)?;
        }
        let out = ops.tensor(&[tokens, lang.width])?;
        native::bias_residual(
            &self.ctx,
            &projected,
            layer.down.bias.as_ref(),
            &hidden,
            &out,
        )?;
        Ok(out)
    }

    /// Time conditioning → per-layer modulation, for `steps` flow steps.
    ///
    /// Streaming passes `num_buffer_slots` rather than `num_flow_steps`: slot
    /// `s` of a full buffer is denoised at `(s + 1) / slots`, which is the
    /// flow time of step `slots - 1 - s` here, and the reference checkpoint
    /// keeps `num_inference_steps: 10` from its non-streaming base.
    fn prepare_modulation_for(&self, steps: usize) -> Result<Vec<StepModulation>> {
        let ops = self.ops(&self.constants);
        let c = &self.config;
        let w = &self.weights;
        (0..steps)
            .map(|step| {
                let time = c.flow_start_time * (1.0 - step as f32 / steps as f32);
                let embedding: Vec<bf16> = sinusoidal_time_embedding(
                    time,
                    c.action_expert.width,
                    c.time_min_period,
                    c.time_max_period,
                )
                .into_iter()
                .map(bf16::from_f32)
                .collect();
                let embedding = self.ctx.to_device(&Tensor::from_bf16(
                    vec![1, c.action_expert.width],
                    &embedding,
                )?)?;
                let hidden = ops.linear_activation(&embedding, &w.time_mlp_in, Activation::Silu)?;
                let conditioning =
                    ops.linear_activation(&hidden, &w.time_mlp_out, Activation::Silu)?;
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

    /// One Euler step of flow `step` from `state` `[action_horizon, action_dim]`,
    /// optionally applying RLinf approximate RTC guidance.
    pub fn denoise_step(
        &self,
        arena: &HipArena,
        state: &Tensor,
        step: usize,
        prefix: &PrefixKvCache,
    ) -> Result<Tensor> {
        self.denoise_step_with_rtc_approx(arena, state, step, prefix, None)
    }

    pub fn denoise_step_with_rtc_approx(
        &self,
        arena: &HipArena,
        state: &Tensor,
        step: usize,
        prefix: &PrefixKvCache,
        rtc: Option<&RtcApproxGuidance<'_>>,
    ) -> Result<Tensor> {
        let ops = self.ops(arena);
        let c = &self.config;
        let modulation = self
            .modulation
            .get(step)
            .ok_or_else(|| Error::Other(format!("π0.5 flow step {step} out of range")))?;
        let depth = c.action_expert.depth;
        if prefix.keys.len() != depth || prefix.values.len() != depth {
            return Err(Error::Other("π0.5 HIP: prefix cache depth mismatch".into()));
        }
        let mut hidden = ops.linear(state, &self.weights.action_in)?;
        let mut normalized: Option<Tensor> = None;
        for (index, layer) in self.weights.action_layers.iter().enumerate() {
            let next_norm = modulation
                .attention
                .get(index + 1)
                .unwrap_or(&modulation.final_norm);
            let (h, n) = self.action_layer(
                &ops,
                layer,
                &hidden,
                normalized.as_ref(),
                &modulation.attention[index],
                &modulation.mlp[index],
                next_norm,
                &prefix.keys[index],
                &prefix.values[index],
                prefix.tokens,
            )?;
            hidden = h;
            normalized = Some(n);
        }
        let normalized =
            normalized.ok_or_else(|| Error::Other("π0.5 action expert has no layers".into()))?;
        let velocity = ops.linear(&normalized, &self.weights.action_out)?;
        let next = ops.tensor(state.shape().dims())?;
        let dt = -c.flow_start_time / c.num_flow_steps as f32;
        match rtc {
            Some(rtc) => native::rtc_approx_euler(
                &self.ctx,
                state,
                &velocity,
                rtc.target,
                rtc.mask,
                dt,
                rtc.guidance_scale,
                step,
                &next,
            )?,
            None => native::euler_update(&self.ctx, state, &velocity, dt, &next)?,
        }
        Ok(next)
    }

    #[allow(clippy::too_many_arguments)]
    fn action_layer(
        &self,
        ops: &Ops,
        layer: &ActionLayer,
        input: &Tensor,
        attention_normalized: Option<&Tensor>,
        attention_modulation: &Tensor,
        mlp_modulation: &Tensor,
        next_norm_modulation: &Tensor,
        key: &Tensor,
        value: &Tensor,
        prefix_tokens: usize,
    ) -> Result<(Tensor, Tensor)> {
        let c = &self.config;
        let act = c.action_expert;
        let tokens = input.shape().dims()[0];
        let normalized = match attention_normalized {
            Some(normalized) => normalized.clone(),
            None => {
                let normalized = ops.tensor(&[tokens, act.width])?;
                native::ada_rms_norm(
                    &self.ctx,
                    input,
                    attention_modulation,
                    c.rms_norm_eps,
                    &normalized,
                )?;
                normalized
            }
        };
        let qkv = ops.matmul(&normalized, &layer.qkv.weight)?;
        let q = ops.tensor(&[tokens, act.num_heads, act.head_dim])?;
        let rope = QkvRope {
            q_heads: act.num_heads,
            kv_heads: act.num_kv_heads,
            head_dim: act.head_dim,
            theta: c.rope_theta,
            position_offset: prefix_tokens,
        };
        native::split_qkv_rope(
            &self.ctx,
            &qkv,
            layer.qkv.bias.as_ref(),
            &rope,
            &q,
            key,
            value,
            prefix_tokens,
        )?;
        let attention = ops.tensor(&[tokens, act.num_heads * act.head_dim])?;
        ops.attention(
            &q,
            key,
            value,
            &AttentionGeometry {
                batch: 1,
                q_tokens: tokens,
                q_heads: act.num_heads,
                kv_heads: act.num_kv_heads,
                head_dim: act.head_dim,
                kv_tokens: prefix_tokens + tokens,
                causal_query_start: None,
            },
            &attention,
        )?;
        let projected = ops.tensor(&[tokens, act.width])?;
        native::gemm(&self.ctx, &attention, &layer.output.weight, &projected)?;
        let (hidden, normalized) = (
            ops.tensor(&[tokens, act.width])?,
            ops.tensor(&[tokens, act.width])?,
        );
        native::ada_gate_residual_rms_norm(
            &self.ctx,
            &projected,
            input,
            attention_modulation,
            mlp_modulation,
            c.rms_norm_eps,
            &hidden,
            &normalized,
        )?;
        let activated = ops.geglu(&normalized, &layer.gate_up)?;
        let projected = ops.tensor(&[tokens, act.width])?;
        native::gemm(&self.ctx, &activated, &layer.down.weight, &projected)?;
        let (out, out_normalized) = (
            ops.tensor(&[tokens, act.width])?,
            ops.tensor(&[tokens, act.width])?,
        );
        native::ada_gate_residual_rms_norm(
            &self.ctx,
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

    /// One streaming pass over the first `num_real` chunks of `active`,
    /// `[num_real * action_horizon, action_dim]`, against a prefix cache.
    ///
    /// Slot `s` is denoised at `tau = (num_real - s) / slots`, which is the
    /// flow time of step `num_real - 1 - s` in `modulation`. The chunk-wise
    /// causal mask is `num_real` windows of `action_horizon` rows, the s-th
    /// reading `prefix + (s + 1) * action_horizon` keys: every earlier chunk
    /// and its own, nothing later.
    fn stream_velocity(
        &self,
        arena: &HipArena,
        active: &Tensor,
        num_real: usize,
        prefix: &PrefixKvCache,
        mask: Option<&PrefixMask<'_>>,
    ) -> Result<Tensor> {
        let c = &self.config;
        let act = c.action_expert;
        let chunk = c.action_horizon;
        let depth = act.depth;
        if prefix.keys.len() != depth || prefix.values.len() != depth {
            return Err(Error::Other("pi0.5 HIP: prefix cache depth mismatch".into()));
        }
        if num_real == 0 || num_real > self.modulation.len() {
            return Err(Error::Other(format!(
                "pi0.5 streaming: {num_real} real slots is outside 1..={}",
                self.modulation.len()
            )));
        }
        let ops = self.ops(arena);
        let rows = num_real * chunk;
        let style = |s: usize| &self.modulation[num_real - 1 - s];
        let arch = self.ctx.caps().base_arch();

        let mut hidden = ops.linear(active, &self.weights.action_in)?;
        let mut normalized = ops.tensor(&[rows, act.width])?;
        for s in 0..num_real {
            native::ada_rms_norm_rows(
                &self.ctx,
                &hidden,
                &style(s).attention[0],
                0,
                c.rms_norm_eps,
                &normalized,
                s * chunk,
                chunk,
            )?;
        }

        for (index, layer) in self.weights.action_layers.iter().enumerate() {
            let qkv = ops.matmul(&normalized, &layer.qkv.weight)?;
            let q = ops.tensor(&[rows, act.num_heads, act.head_dim])?;
            let rope = QkvRope {
                q_heads: act.num_heads,
                kv_heads: act.num_kv_heads,
                head_dim: act.head_dim,
                theta: c.rope_theta,
                position_offset: prefix.tokens,
            };
            if let Some(mask) = mask {
                native::split_qkv_rope_at_pos(
                    &self.ctx,
                    &qkv,
                    layer.qkv.bias.as_ref(),
                    &rope,
                    mask.action_pos_offset,
                    &q,
                    &prefix.keys[index],
                    &prefix.values[index],
                    prefix.tokens,
                )?;
            } else {
                native::split_qkv_rope(
                    &self.ctx,
                    &qkv,
                    layer.qkv.bias.as_ref(),
                    &rope,
                    &q,
                    &prefix.keys[index],
                    &prefix.values[index],
                    prefix.tokens,
                )?;
            }
            let attention = ops.tensor(&[rows, act.num_heads * act.head_dim])?;
            // One scratch serves every window: the launches are sequential on
            // this stream, so one window partials are consumed before the next
            // writes them.
            let mut geometry = AttentionGeometry {
                batch: 1,
                q_tokens: chunk,
                q_heads: act.num_heads,
                kv_heads: act.num_kv_heads,
                head_dim: act.head_dim,
                kv_tokens: prefix.tokens + chunk,
                causal_query_start: None,
            };
            let kernel = native::attention_kernel(arch, &geometry);
            let elements = native::attention_scratch_elements(&geometry, kernel);
            let scratch = (elements > 0)
                .then(|| arena.tensor(vec![elements], DType::F32))
                .transpose()?;
            for s in 0..num_real {
                geometry.kv_tokens = prefix.tokens + (s + 1) * chunk;
                if let (Some(mask), native::AttentionKernel::Folded, Some(sc)) =
                    (mask, kernel, scratch.as_ref())
                {
                    native::attention_folded_at_masked(
                        &self.ctx,
                        &q,
                        &prefix.keys[index],
                        &prefix.values[index],
                        &geometry,
                        sc,
                        &attention,
                        s * chunk,
                        s * chunk,
                        mask.gap_pair,
                    )?;
                } else {
                    native::attention_at(
                        &self.ctx,
                        &q,
                        &prefix.keys[index],
                        &prefix.values[index],
                        &geometry,
                        kernel,
                        scratch.as_ref(),
                        &attention,
                        s * chunk,
                        s * chunk,
                    )?;
                }
            }
            let projected = ops.tensor(&[rows, act.width])?;
            native::gemm(&self.ctx, &attention, &layer.output.weight, &projected)?;
            let (residual, pre_mlp) = (
                ops.tensor(&[rows, act.width])?,
                ops.tensor(&[rows, act.width])?,
            );
            for s in 0..num_real {
                native::ada_gate_residual_rms_norm_rows(
                    &self.ctx,
                    &projected,
                    &hidden,
                    &style(s).attention[index],
                    0,
                    &style(s).mlp[index],
                    0,
                    c.rms_norm_eps,
                    &residual,
                    &pre_mlp,
                    s * chunk,
                    chunk,
                )?;
            }
            let activated = ops.geglu(&pre_mlp, &layer.gate_up)?;
            let down = ops.tensor(&[rows, act.width])?;
            native::gemm(&self.ctx, &activated, &layer.down.weight, &down)?;
            let (out, out_normalized) = (
                ops.tensor(&[rows, act.width])?,
                ops.tensor(&[rows, act.width])?,
            );
            for s in 0..num_real {
                let next_norm = if index + 1 < depth {
                    &style(s).attention[index + 1]
                } else {
                    &style(s).final_norm
                };
                native::ada_gate_residual_rms_norm_rows(
                    &self.ctx,
                    &down,
                    &residual,
                    &style(s).mlp[index],
                    0,
                    next_norm,
                    0,
                    c.rms_norm_eps,
                    &out,
                    &out_normalized,
                    s * chunk,
                    chunk,
                )?;
            }
            hidden = out;
            normalized = out_normalized;
        }
        ops.linear(&normalized, &self.weights.action_out)
    }

    /// One cold-start step with `num_real` real chunks: denoise the first
    /// `num_real * action_horizon` rows of `buffer`, keep them, and put a fresh
    /// noise chunk in slot `num_real`.
    ///
    /// The slots past that are left alone. The reference zeroes them, but they
    /// are masked out of the pass and each is overwritten with noise before it
    /// becomes real, so nothing ever reads them.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_step_cold(
        &self,
        arena: &HipArena,
        patches: &Tensor,
        token_ids: &HipDeviceBytes,
        token_count: usize,
        buffer: &Tensor,
        noise: &Tensor,
        num_real: usize,
        mask: Option<&PrefixMask<'_>>,
    ) -> Result<()> {
        let c = &self.config;
        let chunk = c.action_horizon;
        let slots = c
            .num_buffer_slots
            .ok_or_else(|| Error::Other("pi0.5 cold start needs num_buffer_slots".into()))?;
        if num_real == 0 || num_real >= slots {
            return Err(Error::Other(format!(
                "pi0.5 cold start: {num_real} real slots is outside 1..{slots}"
            )));
        }
        let vision = self.encode_vision(arena, patches)?;
        let prefix = self.embed_prefix(arena, &vision, token_ids, token_count)?;
        let cache = self.prefix_forward_masked(arena, &prefix, mask)?;
        let rows = num_real * chunk;
        let active = arena.tensor(vec![rows, c.action_dim], DType::BF16)?;
        native::copy_row_range(&self.ctx, buffer, 0, rows, &active, 0)?;
        let velocity = self.stream_velocity(arena, &active, num_real, &cache, mask)?;
        let updated = arena.tensor(vec![rows, c.action_dim], DType::BF16)?;
        native::euler_update(&self.ctx, &active, &velocity, -1.0 / slots as f32, &updated)?;
        native::copy_row_range(&self.ctx, &updated, 0, rows, buffer, 0)?;
        native::copy_row_range(&self.ctx, noise, 0, chunk, buffer, num_real * chunk)?;
        Ok(())
    }

    /// One steady streaming step: the buffer is full, so every slot is
    /// denoised, the cleanest chunk is popped as the action, and the buffer
    /// shifts down by one chunk with a fresh noise chunk appended.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_step_steady(
        &self,
        arena: &HipArena,
        patches: &Tensor,
        token_ids: &HipDeviceBytes,
        token_count: usize,
        buffer: &Tensor,
        noise: &Tensor,
        output: &Tensor,
        mask: Option<&PrefixMask<'_>>,
    ) -> Result<()> {
        let c = &self.config;
        let chunk = c.action_horizon;
        let slots = c
            .num_buffer_slots
            .ok_or_else(|| Error::Other("pi0.5 streaming needs num_buffer_slots".into()))?;
        let rows = slots * chunk;
        let vision = self.encode_vision(arena, patches)?;
        let prefix = self.embed_prefix(arena, &vision, token_ids, token_count)?;
        let cache = self.prefix_forward_masked(arena, &prefix, mask)?;
        // Match official `_steady_streaming`: slot `slots - 1` already holds
        // the fresh noise chunk written by the previous step (step `slots - 2`
        // of cold start or the shift at the end of the previous steady step).
        // Denoise all `slots` chunks, pop slot 0 as output, shift 1..slots
        // down to 0..slots-1, and append this call's `noise` at `slots - 1`
        // for the *next* step.
        let velocity = self.stream_velocity(arena, buffer, slots, &cache, mask)?;
        let updated = arena.tensor(vec![rows, c.action_dim], DType::BF16)?;
        native::euler_update(&self.ctx, buffer, &velocity, -1.0 / slots as f32, &updated)?;
        native::copy_row_range(&self.ctx, &updated, 0, chunk, output, 0)?;
        native::copy_row_range(&self.ctx, &updated, chunk, rows - chunk, buffer, 0)?;
        native::copy_row_range(&self.ctx, noise, 0, chunk, buffer, (slots - 1) * chunk)?;
        Ok(())
    }

    /// The whole inference: patches, token ids and initial noise → actions
    /// `[action_horizon, action_dim]`, in the arena.
    pub fn infer(
        &self,
        arena: &HipArena,
        patches: &Tensor,
        token_ids: &HipDeviceBytes,
        token_count: usize,
        noise: &Tensor,
    ) -> Result<Tensor> {
        let vision = self.encode_vision(arena, patches)?;
        let prefix = self.embed_prefix(arena, &vision, token_ids, token_count)?;
        let cache = self.prefix_forward(arena, &prefix)?;
        let mut state = noise.clone();
        for step in 0..self.config.num_flow_steps {
            state = self.denoise_step(arena, &state, step, &cache)?;
        }
        Ok(state)
    }

    pub fn infer_rtc_approx(
        &self,
        arena: &HipArena,
        patches: &Tensor,
        token_ids: &HipDeviceBytes,
        token_count: usize,
        noise: &Tensor,
        rtc: &RtcApproxGuidance<'_>,
    ) -> Result<Tensor> {
        let c = &self.config;
        if c.streaming() {
            return Err(Error::Other(
                "π0.5 RTC guidance applies to the ordinary flow loop, not streaming".into(),
            ));
        }
        let vision = self.encode_vision(arena, patches)?;
        let prefix = self.embed_prefix(arena, &vision, token_ids, token_count)?;
        let cache = self.prefix_forward(arena, &prefix)?;
        let mut state = noise.clone();
        for step in 0..c.num_flow_steps {
            state = self.denoise_step_with_rtc_approx(arena, &state, step, &cache, Some(rtc))?;
        }
        Ok(state)
    }
}
