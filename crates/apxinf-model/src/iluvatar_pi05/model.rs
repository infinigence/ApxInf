//! BF16 vision encoding, prefix KV and flow matching on Iluvatar CoreX.

use std::sync::Arc;

use apxinf_core::{Error, Result, Tensor};
use apxinf_iluvatar::native::{IluvatarArena, IluvatarDeviceBytes};
use apxinf_iluvatar::IluvatarContext;

use super::checkpoint::Checkpoint;
use super::config::Config;
use super::weights::IluvatarPi05Weights;
use blocks::bf16::{prepare_modulation, Bf16Blocks, StepModulation};

mod blocks {
    pub(super) mod bf16;
}

/// Per-layer K and V of the prefix, `[prefix + action_horizon, kv_heads, head_dim]`.
pub struct PrefixKvCache {
    pub keys: Vec<Tensor>,
    pub values: Vec<Tensor>,
    pub tokens: usize,
}

pub struct IluvatarPi05Model {
    ctx: Arc<IluvatarContext>,
    config: Arc<Config>,
    weights: IluvatarPi05Weights,
    modulation: Vec<StepModulation>,
}

impl IluvatarPi05Model {
    pub fn new(
        ctx: Arc<IluvatarContext>,
        config: Arc<Config>,
        checkpoint: &Checkpoint,
    ) -> Result<Self> {
        config.validate()?;
        let weights = IluvatarPi05Weights::from_checkpoint(checkpoint, &ctx)?;
        if weights.vision_layers.len() != config.vision_depth
            || weights.language_layers.len() != config.language.depth
            || weights.action_layers.len() != config.action_expert.depth
        {
            return Err(Error::Other(
                "π0.5 Iluvatar: weight depth does not match the config".into(),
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

    pub fn context(&self) -> &Arc<IluvatarContext> {
        &self.ctx
    }

    fn blocks<'a>(&'a self, arena: &'a IluvatarArena) -> Bf16Blocks<'a> {
        Bf16Blocks {
            ctx: &self.ctx,
            config: &self.config,
            weights: &self.weights,
            arena,
        }
    }

    pub fn encode_vision(&self, arena: &IluvatarArena, patches: &Tensor) -> Result<Tensor> {
        let blocks = self.blocks(arena);
        let mut hidden = blocks.embed_patches(patches)?;
        for layer in &self.weights.vision_layers {
            hidden = blocks.vision_layer(layer, &hidden)?;
        }
        blocks.project_vision(&hidden)
    }

    pub fn embed_prefix(
        &self,
        arena: &IluvatarArena,
        vision: &Tensor,
        token_ids: &IluvatarDeviceBytes,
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

    pub fn prefix_forward(&self, arena: &IluvatarArena, prefix: &Tensor) -> Result<PrefixKvCache> {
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

    pub fn denoise_step(
        &self,
        arena: &IluvatarArena,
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
                "π0.5 Iluvatar: prefix cache depth mismatch".into(),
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

    pub fn infer(
        &self,
        arena: &IluvatarArena,
        patches: &Tensor,
        token_ids: &IluvatarDeviceBytes,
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
