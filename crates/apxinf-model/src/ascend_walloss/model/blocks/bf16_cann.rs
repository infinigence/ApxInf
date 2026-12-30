use apxinf_core::{DType, Error, Result, Tensor};

use super::{
    action::{action, ActionModulations},
    math::Math,
    prefill::{prefill, Kv, PackedKv, PrefillConstants},
    vision::vision,
    Inputs,
};
use crate::ascend_walloss::{
    backend::{ops::linear_attention::GatedDeltaRule, upload, Context},
    weights::DeviceWeights,
    CheckpointGeometry, LayerKind,
};

/// Allocate one prompt + action cache pair for each full-attention layer.
fn prepare_kv(
    ctx: &Context,
    cfg: &CheckpointGeometry,
    prompt: usize,
    horizon: usize,
) -> Result<Vec<Option<Kv>>> {
    let text = cfg.text();
    let rows = prompt
        .checked_add(horizon)
        .ok_or(Error::Contract("Nano KV row count overflow"))?;
    let dims = (rows, text.num_key_value_heads, text.head_dim);
    rows.checked_mul(text.num_key_value_heads)
        .and_then(|n| n.checked_mul(text.head_dim))
        .and_then(|n| n.checked_mul(DType::BF16.size_in_bytes()))
        .ok_or(Error::Contract("Nano KV allocation overflow"))?;
    let allocate = || ctx.allocate_output(dims.into(), DType::BF16);
    #[cfg(feature = "ascend-910b-bf16-native")]
    let packed_supported = matches!(prompt, 448 | 528)
        && horizon == 16
        && text.num_key_value_heads == 2
        && text.head_dim == 256;
    text.layer_types
        .iter()
        .map(|kind| match kind {
            LayerKind::LinearAttention => Ok(None),
            LayerKind::FullAttention => {
                let key = allocate()?;
                let value = allocate()?;
                // The 384-row prefill writes prompt rows 0..383; keep the unused
                // tail rows (384..447) zero so the dense action-attention panel
                // never multiplies uninitialized memory, even when masked out.
                if prompt == 448 {
                    let kv_cols = text.num_key_value_heads * text.head_dim;
                    let tail = (64, text.num_key_value_heads, text.head_dim);
                    let zeros = Tensor::zeros(tail.clone(), DType::BF16);
                    for tensor in [&key, &value] {
                        let matrix = tensor.reshape((rows, kv_cols))?;
                        if let Some(view) =
                            crate::ascend_walloss::backend::ops::shape_ops::try_row_view(
                                ctx, &matrix, 384, 64,
                            )?
                        {
                            crate::ascend_walloss::backend::transfers::copy_cpu_to_npu(
                                &zeros,
                                &view.reshape(tail.clone())?,
                            )?;
                        }
                    }
                }
                #[cfg(feature = "ascend-910b-bf16-native")]
                let packed = if packed_supported {
                    let packed_rows = prompt / 128 * 128;
                    let packed_dims = apxinf_core::Shape::new(vec![2, 16, packed_rows, 16]);
                    Some(PackedKv {
                        key_nz: ctx.allocate_output(packed_dims.clone(), DType::BF16)?,
                        value_nz: ctx.allocate_output(packed_dims, DType::BF16)?,
                    })
                } else {
                    None
                };
                #[cfg(not(feature = "ascend-910b-bf16-native"))]
                let packed = None;
                Ok(Some(Kv { key, value, packed }))
            }
        })
        .collect()
}

pub(in crate::ascend_walloss::model) struct PreparedBlocks<'a> {
    math: Math<'a>,
    cfg: &'a CheckpointGeometry,
    recurrence: GatedDeltaRule<'a>,
    #[cfg(feature = "ascend-910b-bf16-native")]
    recurrence_short: Option<GatedDeltaRule<'a>>,
    cache: Vec<Option<Kv>>,
    prefill_constants: PrefillConstants,
    modulations: ActionModulations,
}

impl<'a> PreparedBlocks<'a> {
    pub fn prepare(
        ctx: &'a Context,
        weights: &'a DeviceWeights,
        cfg: &'a CheckpointGeometry,
        inputs: &Inputs,
    ) -> Result<Self> {
        let text = cfg.text();
        let prompt = inputs.token_ids.numel();
        let horizon = inputs.noise.shape().dims()[0];
        let text_heads = text
            .num_attention_heads
            .saturating_add(text.num_key_value_heads);
        let vision_heads = cfg.vision().num_heads.saturating_mul(2);
        // Every rotary site can use a prefix of the same adjacent-pair permutation.
        let half_rows = prompt
            .max(horizon)
            .saturating_mul(text_heads)
            .max(inputs.patches.shape().dims()[0].saturating_mul(vision_heads))
            .saturating_mul(2);
        let rotary_swap_indices = if let Ok(rows) = i32::try_from(half_rows) {
            let indices: Vec<_> = (0..rows).map(|row| row ^ 1).collect();
            Some(upload(ctx, &Tensor::from_i32((half_rows, 1), &indices)?)?)
        } else {
            None
        };
        let math = Math {
            ctx,
            weights,
            rotary_swap_indices,
        };
        let prefill_constants = PrefillConstants::prepare(&math, cfg, inputs)?;
        #[cfg(feature = "ascend-910b-bf16-native")]
        let recurrence_short = if prefill_constants.short_available() {
            GatedDeltaRule::prepare_packed_qk(
                ctx,
                384,
                text.linear_num_key_heads,
                text.linear_num_value_heads,
            )
            .ok()
            .filter(|plan| plan.supports_cann_qkv())
        } else {
            None
        };
        let modulations = ActionModulations::prepare(&math, cfg, inputs)?;
        Ok(Self {
            math,
            cfg,
            recurrence: GatedDeltaRule::prepare_packed_qk(
                ctx,
                prompt,
                text.linear_num_key_heads,
                text.linear_num_value_heads,
            )?,
            #[cfg(feature = "ascend-910b-bf16-native")]
            recurrence_short,
            cache: prepare_kv(ctx, cfg, prompt, horizon)?,
            prefill_constants,
            modulations,
        })
    }

    pub fn prefill_short(&self, inputs: &Inputs) -> bool {
        #[cfg(feature = "ascend-910b-bf16-native")]
        {
            inputs.prompt_valid <= 384
                && inputs.prompt_mask_short.is_some()
                && self.prefill_constants.short_available()
                && self.recurrence_short.is_some()
        }
        #[cfg(not(feature = "ascend-910b-bf16-native"))]
        {
            let _ = inputs;
            false
        }
    }

    pub fn forward(&mut self, inputs: &Inputs) -> Result<Tensor> {
        let vision = vision(&self.math, self.cfg, inputs)?;
        let short = self.prefill_short(inputs);
        let last = self.prefill_constants.last();
        if short {
            #[cfg(feature = "ascend-910b-bf16-native")]
            {
                let recurrence = self
                    .recurrence_short
                    .as_mut()
                    .ok_or(Error::Contract("missing short Nano recurrence plan"))?;
                prefill(
                    &self.math,
                    self.cfg,
                    inputs,
                    &vision,
                    recurrence,
                    &mut self.cache,
                    self.prefill_constants.rows(true),
                    last,
                )?;
            }
        } else {
            prefill(
                &self.math,
                self.cfg,
                inputs,
                &vision,
                &mut self.recurrence,
                &mut self.cache,
                self.prefill_constants.rows(false),
                last,
            )?;
        }
        #[cfg(feature = "ascend-910b-bf16-native")]
        for layer in self.cache.iter().flatten() {
            if let Some(packed) = &layer.packed {
                crate::ascend_walloss::backend::ops::attention::pack_prompt_kv_bf16(
                    self.math.ctx,
                    &layer.key,
                    &layer.value,
                    &packed.key_nz,
                    &packed.value_nz,
                )?;
            }
        }
        action(
            &self.math,
            self.cfg,
            inputs,
            &mut self.cache,
            &self.modulations,
        )
    }
}
