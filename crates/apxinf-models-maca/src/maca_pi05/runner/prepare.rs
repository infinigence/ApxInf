//! Fixed-shape inputs and the BF16 activation budget used before capture.

use std::cell::RefCell;
use std::rc::Rc;

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_maca::native::{self, MacaArena, MacaDeviceBytes};

use super::{image_bytes, noise_shape, patch_shape, Config, MacaPi05Model, MacaPi05Prepared};
use apxinf_model_api::vla::InferenceSpec;

impl MacaPi05Prepared {
    pub(super) fn new(model: Rc<MacaPi05Model>, spec: InferenceSpec) -> Result<Self> {
        spec.validate()?;
        let config = model.config();
        if spec.token_count > config.max_token_len {
            return Err(Error::Other(format!(
                "π0.5 token count {} exceeds maximum {}",
                spec.token_count, config.max_token_len
            )));
        }
        let ctx = model.context();
        let patches = ctx.to_device(&Tensor::zeros(patch_shape(config), DType::BF16))?;
        let noise = ctx.to_device(&Tensor::zeros(noise_shape(config), DType::BF16))?;
        let images = spec
            .image_layout
            .map(|_| MacaDeviceBytes::new(ctx, image_bytes(config)))
            .transpose()?;
        let token_ids = MacaDeviceBytes::new(ctx, spec.token_count * 4)?;
        let normal_generator = native::normal_generator(ctx, noise.clone())?;
        let arena = MacaArena::new(ctx, MacaPi05Model::arena_bytes(config, spec.token_count))?;
        Ok(Self {
            graph: None,
            fallback_reason: None,
            spec,
            model,
            arena,
            patches,
            images,
            token_ids,
            noise,
            normal_generator: RefCell::new(normal_generator),
        })
    }
}

impl MacaPi05Model {
    /// Activation budget for one prepared request. Include the full last
    /// language layer as headroom, although it stops after the KV write.
    pub fn arena_bytes(config: &Config, token_count: usize) -> usize {
        let mut total = 0usize;
        let mut add = |elements: usize| total += (elements * 2).next_multiple_of(256);
        let (vw, vm) = (config.vision_width, config.vision_mlp_dim);
        let rows = config.patch_rows();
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
        let cache_rows = prefix + config.action_horizon;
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
            for width in [2 * lang.mlp_dim, lang.mlp_dim, lang.width, lang.width] {
                add(prefix * width);
            }
        }
        // Flow steps.
        let h = config.action_horizon;
        for _ in 0..config.num_flow_steps {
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
        total
    }
}
