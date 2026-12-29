//! BF16 vision encoding, prefix KV and flow matching on MACA.
//! Compute fixed timestep modulation at load time. Each language layer
//! writes its KV into a cache with space for action rows. Denoising
//! updates just these rows and reuses the prefix throughout the request.

use std::sync::Arc;

use apxinf_core::{Error, Result, Tensor};
use apxinf_maca::native::{MacaArena, MacaDeviceBytes};
use apxinf_maca::MacaContext;

use super::checkpoint::Checkpoint;
use super::config::Config;
use super::weights::MacaPi05Weights;
use blocks::bf16::{prepare_modulation, Bf16Blocks, StepModulation};

mod blocks {
    pub(super) mod bf16;
}

/// Per-layer K and V of the prefix, `[prefix + action_horizon, kv_heads, head_dim]`.
/// Rows `[0, tokens)` hold the prefix; each denoise step overwrites the rest
/// with the action tokens' K/V before attending over all of them.
pub struct PrefixKvCache {
    pub keys: Vec<Tensor>,
    pub values: Vec<Tensor>,
    pub tokens: usize,
}

pub struct MacaPi05Model {
    ctx: Arc<MacaContext>,
    config: Arc<Config>,
    weights: MacaPi05Weights,
    modulation: Vec<StepModulation>,
}

impl MacaPi05Model {
    pub fn new(
        ctx: Arc<MacaContext>,
        config: Arc<Config>,
        checkpoint: &Checkpoint,
    ) -> Result<Self> {
        config.validate()?;
        let weights = MacaPi05Weights::from_checkpoint(checkpoint, &ctx)?;
        if weights.vision_layers.len() != config.vision_depth
            || weights.language_layers.len() != config.language.depth
            || weights.action_layers.len() != config.action_expert.depth
        {
            return Err(Error::Other(
                "π0.5 MACA: weight depth does not match the config".into(),
            ));
        }
        let modulation = prepare_modulation(&ctx, &config, &weights)?;
        ctx.synchronize()?;
        Ok(Self {
            ctx,
            config,
            weights,
            modulation,
        })
    }

    pub fn config(&self) -> &Arc<Config> {
        &self.config
    }

    pub fn context(&self) -> &Arc<MacaContext> {
        &self.ctx
    }

    fn blocks<'a>(&'a self, arena: &'a MacaArena) -> Bf16Blocks<'a> {
        Bf16Blocks {
            ctx: &self.ctx,
            config: &self.config,
            weights: &self.weights,
            arena,
        }
    }

    /// Patches `[views * patches_per_view, 3 * patch²]` → vision tokens at the
    /// language width.
    pub fn encode_vision(&self, arena: &MacaArena, patches: &Tensor) -> Result<Tensor> {
        let blocks = self.blocks(arena);
        let mut hidden = blocks.embed_patches(patches)?;
        for layer in &self.weights.vision_layers {
            hidden = blocks.vision_layer(layer, &hidden)?;
        }
        blocks.project_vision(&hidden)
    }

    /// Vision tokens followed by the scaled embeddings of the first
    /// `token_count` ids: the `[prefix, language_width]` prefix.
    pub fn embed_prefix(
        &self,
        arena: &MacaArena,
        vision: &Tensor,
        token_ids: &MacaDeviceBytes,
        token_count: usize,
    ) -> Result<Tensor> {
        if token_count == 0 || token_count > self.config.max_token_len {
            return Err(Error::Other(format!(
                "π0.5 token count must be in 1..={}, got {token_count}",
                self.config.max_token_len
            )));
        }
        self.blocks(arena)
            .embed_prefix(vision, token_ids, token_count)
    }

    /// The language model over the prefix, keeping only each layer's K/V. The
    /// last layer stops after its QKV projection: nothing reads its output.
    pub fn prefix_forward(&self, arena: &MacaArena, prefix: &Tensor) -> Result<PrefixKvCache> {
        let blocks = self.blocks(arena);
        let tokens = prefix.shape().dims()[0];
        let depth = self.config.language.depth;
        let mut hidden = prefix.clone();
        let (mut keys, mut values) = (Vec::with_capacity(depth), Vec::with_capacity(depth));
        for (index, layer) in self.weights.language_layers.iter().enumerate() {
            let (next, key, value) = blocks.language_layer(layer, &hidden, index + 1 < depth)?;
            hidden = next;
            keys.push(key);
            values.push(value);
        }
        Ok(PrefixKvCache {
            keys,
            values,
            tokens,
        })
    }

    /// One Euler step of flow `step` from `state` `[action_horizon, action_dim]`.
    pub fn denoise_step(
        &self,
        arena: &MacaArena,
        state: &Tensor,
        step: usize,
        prefix: &PrefixKvCache,
    ) -> Result<Tensor> {
        let blocks = self.blocks(arena);
        let c = &self.config;
        let modulation = self
            .modulation
            .get(step)
            .ok_or_else(|| Error::Other(format!("π0.5 flow step {step} out of range")))?;
        let depth = c.action_expert.depth;
        if prefix.keys.len() != depth || prefix.values.len() != depth {
            return Err(Error::Other(
                "π0.5 MACA: prefix cache depth mismatch".into(),
            ));
        }
        let (mut hidden, mut normalized) = blocks.action_input(state, modulation)?;
        for index in 0..depth {
            (hidden, normalized) =
                blocks.action_layer(index, &hidden, &normalized, modulation, prefix)?;
        }
        let dt = -c.flow_start_time / c.num_flow_steps as f32;
        blocks.euler_step(state, &normalized, dt)
    }

    /// The whole inference: patches, token ids and initial noise → actions
    /// `[action_horizon, action_dim]`, in the arena.
    pub fn infer(
        &self,
        arena: &MacaArena,
        patches: &Tensor,
        token_ids: &MacaDeviceBytes,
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
}
