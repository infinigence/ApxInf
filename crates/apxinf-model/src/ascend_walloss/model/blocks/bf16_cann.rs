use apxinf_core::{DType, Error, Result, Tensor};

use super::{
    action::{action, ActionModulations},
    math::Math,
    prefill::{prefill, Kv, PackedKv, PrefillConstants, PrefillMode},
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
    #[cfg(feature = "ascend-910b-bf16-int8")]
    recurrence_suffix: Option<GatedDeltaRule<'a>>,
    cache: Vec<Option<Kv>>,
    /// Pointer table for the single-launch 448-prompt KV pack (table, layers).
    #[cfg(feature = "ascend-910b-bf16-native")]
    kv_pack_table: Option<(Tensor, usize)>,
    prefill_constants: PrefillConstants,
    modulations: ActionModulations,
}

#[cfg(feature = "ascend-910b-bf16-native")]
fn device_address(tensor: &Tensor) -> Option<u64> {
    match tensor.storage() {
        apxinf_core::Storage::Gpu { handle, .. } => {
            let ptr = handle.ptr();
            (ptr != 0 && ptr % 32 == 0).then_some(ptr as u64)
        }
        _ => None,
    }
}

/// Build the per-layer pointer table consumed by the batched 448-prompt KV
/// pack kernel. Returns `None` for any layer set that does not match the
/// canonical 464-row cache / 384-row packed layout so callers keep the
/// per-layer launches.
#[cfg(feature = "ascend-910b-bf16-native")]
fn build_kv_pack_table(ctx: &Context, cache: &[Option<Kv>]) -> Result<Option<(Tensor, usize)>> {
    let mut words: Vec<i32> = Vec::new();
    let mut layers = 0usize;
    for layer in cache.iter().flatten() {
        let Some(packed) = &layer.packed else {
            return Ok(None);
        };
        if layer.key.shape().dims() != [464, 2, 256]
            || layer.value.shape().dims() != [464, 2, 256]
            || packed.key_nz.shape().dims() != [2, 16, 384, 16]
            || packed.value_nz.shape().dims() != [2, 16, 384, 16]
        {
            return Ok(None);
        }
        for tensor in [&layer.key, &layer.value, &packed.key_nz, &packed.value_nz] {
            let Some(address) = device_address(tensor) else {
                return Ok(None);
            };
            words.push((address & 0xffff_ffff) as i32);
            words.push((address >> 32) as i32);
        }
        layers += 1;
    }
    if layers == 0 {
        return Ok(None);
    }
    let table = upload(ctx, &Tensor::from_i32(vec![words.len()], &words)?)?;
    Ok(Some((table, layers)))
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
            #[cfg(feature = "ascend-910b-bf16-int8")]
            int8_scratch: crate::ascend_walloss::backend::ops::gemm::allocate_int8_scratch(ctx)
                .ok(),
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
        #[cfg(feature = "ascend-910b-bf16-int8")]
        let recurrence_suffix = if prefill_constants.suffix().is_some() {
            GatedDeltaRule::prepare_packed_qk(
                ctx,
                320,
                text.linear_num_key_heads,
                text.linear_num_value_heads,
            )
            .ok()
            .filter(|plan| plan.native_320_available())
        } else {
            None
        };
        let modulations = ActionModulations::prepare(&math, cfg, inputs)?;
        let cache = prepare_kv(ctx, cfg, prompt, horizon)?;
        #[cfg(feature = "ascend-910b-bf16-native")]
        let kv_pack_table = if prompt == 448 {
            build_kv_pack_table(ctx, &cache)?
        } else {
            None
        };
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
            #[cfg(feature = "ascend-910b-bf16-int8")]
            recurrence_suffix,
            cache,
            #[cfg(feature = "ascend-910b-bf16-native")]
            kv_pack_table,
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

    /// Whether the cached-prefix 320-row suffix prefill can run for these inputs.
    pub fn suffix_ready(&self, inputs: &Inputs) -> bool {
        #[cfg(feature = "ascend-910b-bf16-int8")]
        {
            self.prefill_short(inputs)
                && self.prefill_constants.suffix().is_some()
                && self
                    .recurrence_suffix
                    .as_ref()
                    .is_some_and(|plan| plan.native_320_available())
                && self
                    .recurrence_short
                    .as_ref()
                    .is_some_and(|plan| plan.native_384_available())
        }
        #[cfg(not(feature = "ascend-910b-bf16-int8"))]
        {
            let _ = inputs;
            false
        }
    }

    /// Seed the 64-token fixed prefix cache from the validated 384-row prefill:
    /// full-attention KV rows, each DeltaNet layer's three projected convolution
    /// history rows and its FP32 recurrent state after chunk 0. Runs outside
    /// graph capture on prefix changes; the timed graph replays only the suffix.
    pub fn seed_prefix(&mut self, inputs: &Inputs) -> Result<()> {
        #[cfg(feature = "ascend-910b-bf16-int8")]
        {
            if !self.suffix_ready(inputs) {
                return Ok(());
            }
            let vision = vision(&self.math, self.cfg, inputs)?;
            let last = self.prefill_constants.last();
            let rows = self.prefill_constants.rows(true);
            let suffix = self
                .prefill_constants
                .suffix()
                .ok_or(Error::Contract("missing Nano prefix suffix scratch"))?;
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
                PrefillMode::Seed { rows, suffix },
                last,
            )
        }
        #[cfg(not(feature = "ascend-910b-bf16-int8"))]
        {
            let _ = inputs;
            Ok(())
        }
    }

    pub fn forward(&mut self, inputs: &Inputs) -> Result<Tensor> {
        let vision = vision(&self.math, self.cfg, inputs)?;
        let last = self.prefill_constants.last();
        #[cfg(feature = "ascend-910b-bf16-int8")]
        let used_suffix = if self.suffix_ready(inputs) {
            let suffix = self
                .prefill_constants
                .suffix()
                .ok_or(Error::Contract("missing Nano prefix suffix scratch"))?;
            let recurrence = self
                .recurrence_suffix
                .as_mut()
                .ok_or(Error::Contract("missing suffix Nano recurrence plan"))?;
            prefill(
                &self.math,
                self.cfg,
                inputs,
                &vision,
                recurrence,
                &mut self.cache,
                PrefillMode::Suffix(suffix),
                last,
            )?;
            true
        } else {
            false
        };
        #[cfg(not(feature = "ascend-910b-bf16-int8"))]
        let used_suffix = false;
        if !used_suffix {
            if self.prefill_short(inputs) {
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
                        PrefillMode::Normal(self.prefill_constants.rows(true)),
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
                    PrefillMode::Normal(self.prefill_constants.rows(false)),
                    last,
                )?;
            }
        }
        #[cfg(feature = "ascend-910b-bf16-native")]
        {
            let mut packed_batch = false;
            if let Some((table, layers)) = &self.kv_pack_table {
                packed_batch =
                    crate::ascend_walloss::backend::ops::attention::pack_prompt_kv_448_table_bf16(
                        self.math.ctx,
                        table,
                        *layers,
                    )?;
            }
            if !packed_batch {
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
