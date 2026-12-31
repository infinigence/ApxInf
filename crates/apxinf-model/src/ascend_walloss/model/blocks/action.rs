use apxinf_core::{DType, Result, Tensor};

use super::{
    math::Math,
    prefill::{qkv, Kv},
    Inputs,
};
use crate::ascend_walloss::{
    backend::ops::{
        gather,
        pointwise::arithmetic::Unary,
        shape_ops::{split_columns, try_row_view},
    },
    CheckpointGeometry,
};

fn condition(math: &Math<'_>, time_embedding: &Tensor) -> Result<Tensor> {
    let name = "model.action_processor";
    let first = math.unary(
        Unary::Silu,
        &math.linear(time_embedding, &format!("{name}.time_mlp_in"))?,
    )?;
    let second = math.unary(
        Unary::Silu,
        &math.linear(&first, &format!("{name}.time_mlp_out"))?,
    )?;
    math.cast(&second, DType::BF16)
}

struct Modulation {
    scale: Tensor,
    shift: Tensor,
    gate: Tensor,
}

pub(super) struct ActionModulations {
    layers: Vec<(Vec<Modulation>, Vec<Modulation>)>,
    final_norm: Vec<Modulation>,
}

fn split_steps(
    math: &Math<'_>,
    tensor: Tensor,
    steps: usize,
    rows_per_step: usize,
    width: usize,
) -> Result<Vec<Tensor>> {
    if steps == 1 {
        return Ok(vec![tensor]);
    }
    // Each step reads a contiguous row block from the same modulation batch.
    let views = (0..steps)
        .map(|step| try_row_view(math.ctx, &tensor, step * rows_per_step, rows_per_step))
        .collect::<Result<Option<Vec<_>>>>()?;
    if let Some(views) = views {
        return Ok(views);
    }
    // Fall back to the dense split if any block cannot use an aligned view.
    let flat = tensor.reshape((1, tensor.numel()))?;
    let mut parts = (0..steps)
        .map(|_| math.output((1, rows_per_step * width), tensor.dtype()))
        .collect::<Result<Vec<_>>>()?;
    split_columns(math.ctx, &flat, &mut parts.iter_mut().collect::<Vec<_>>())?;
    parts
        .into_iter()
        .map(|part| part.reshape((rows_per_step, width)))
        .collect()
}

fn prepare_modulation(
    math: &Math<'_>,
    conditions: &Tensor,
    dense: &str,
    width: usize,
    steps: usize,
) -> Result<Vec<Modulation>> {
    let packed = math.linear(conditions, dense)?;
    let [scale, shift, gate] = math.split_last(&packed, [width; 3])?;
    let scale = math.unary(Unary::AddScalar(1.0), &math.cast(&scale, DType::F32)?)?;
    let shift = math.cast(&shift, DType::F32)?;
    let rows_per_step = conditions.shape().dims()[0] / steps;
    let scale = split_steps(math, scale, steps, rows_per_step, width)?;
    let shift = split_steps(math, shift, steps, rows_per_step, width)?;
    let gate = split_steps(math, gate, steps, rows_per_step, width)?;
    Ok(scale
        .into_iter()
        .zip(shift)
        .zip(gate)
        .map(|((scale, shift), gate)| Modulation { scale, shift, gate })
        .collect())
}

fn adarms(math: &Math<'_>, x: &Tensor, modulation: &Modulation, eps: f32) -> Result<Tensor> {
    let scaled = if let [1, width] = *modulation.scale.shape().dims() {
        // A single scale row broadcasts across the action horizon. Use it
        // as the FP32 RMSNorm weight and keep the shift as a separate add.
        let weight = modulation.scale.reshape(vec![width])?;
        math.rms(x, &weight, eps)?
    } else {
        // RTC can assign different scales to pinned and unpinned rows.
        let normed = math.rms(x, math.weights.get("ones.adarms")?, eps)?;
        math.mul(&normed, &modulation.scale)?
    };
    let result = math.add(&scaled, &modulation.shift)?;
    math.cast(&result, DType::BF16)
}

fn gated_residual_and_adarms(
    math: &Math<'_>,
    residual: &Tensor,
    update: &Tensor,
    gate: &Tensor,
    modulation: &Modulation,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "ascend-910b-bf16-native")]
    if let Some(outputs) =
        crate::ascend_walloss::backend::ops::norm::try_gated_residual_adaptive_rms_bf16(
            math.ctx,
            residual,
            update,
            gate,
            [&modulation.scale, &modulation.shift],
            eps,
        )?
    {
        return Ok(outputs);
    }
    let hidden = math.add(residual, &math.mul(update, gate)?)?;
    let normalized = adarms(math, &hidden, modulation, eps)?;
    Ok((hidden, normalized))
}

fn schedule_conditions(math: &Math<'_>, input: &Inputs, steps: usize) -> Result<Tensor> {
    let conditions = condition(math, &input.times)?;
    let Some(rows) = &input.rtc_condition_rows else {
        return math.row_view_or_slice(&conditions, 0, steps);
    };
    let width = conditions.shape().dims()[1];
    let mut batch = math.output((rows.numel(), width), conditions.dtype())?;
    gather::lookup(math.ctx, &conditions, rows, &mut batch)?;
    Ok(batch)
}

fn pin(math: &Math<'_>, x: &Tensor, input: &Inputs) -> Result<Tensor> {
    let Some(prefix) = &input.pinned else {
        return Ok(x.clone());
    };
    let rows = x.shape().dims()[0];
    let delay = prefix.shape().dims()[0];
    if delay == rows {
        return Ok(prefix.clone());
    }
    math.cat(&[prefix, &math.slice(x, 0, delay, rows - delay)?], 0)
}

impl ActionModulations {
    pub(super) fn prepare(
        math: &Math<'_>,
        cfg: &CheckpointGeometry,
        input: &Inputs,
    ) -> Result<Self> {
        let language = "model.language_model";
        let steps = cfg.flow_steps().len();
        let width = cfg.action().action_hidden_size;
        // Schedule rows and the RTC prefix length are fixed for this profile.
        // The device projections still apply bias before BF16 rounding.
        let conditions = schedule_conditions(math, input, steps)?;
        let layer_count = cfg.text().layer_types.len();
        let mut layers = Vec::with_capacity(layer_count);
        for index in 0..layer_count {
            let name = format!("{language}.layers.{index}");
            let before = prepare_modulation(
                math,
                &conditions,
                &format!("{name}.input_layernorm_action.dense"),
                width,
                steps,
            )?;
            let after = prepare_modulation(
                math,
                &conditions,
                &format!("{name}.post_attention_layernorm_action.dense"),
                width,
                steps,
            )?;
            layers.push((before, after));
        }
        let final_norm = prepare_modulation(
            math,
            &conditions,
            &format!("{language}.norm_action.dense"),
            width,
            steps,
        )?;
        Ok(Self { layers, final_norm })
    }
}

pub(super) fn action(
    math: &Math<'_>,
    cfg: &CheckpointGeometry,
    input: &Inputs,
    cache: &mut [Option<Kv>],
    modulations: &ActionModulations,
) -> Result<Tensor> {
    let head = "model.action_processor";
    let language = "model.language_model";
    let eps = cfg.text().rms_norm_eps;
    let horizon = input.noise.shape().dims()[0];
    let mlp_width = cfg.action().action_mlp_intermediate_size;
    // The residual update consumes each MLP output before the next projection.
    #[cfg(feature = "ascend-910b-bf16-native")]
    let mlp_scratch = super::prefill::MlpScratch::prepare(
        math,
        horizon,
        cfg.action().action_hidden_size,
        mlp_width,
    )?;
    let project_mlp = |input: &Tensor, name: &str| {
        #[cfg(feature = "ascend-910b-bf16-native")]
        if let Some(scratch) = &mlp_scratch {
            return scratch.project(
                math,
                &super::prefill::Normed::from_bf16(input.clone()),
                name,
            );
        }
        math.mlp(input, name, mlp_width)
    };
    let prompt_capacity = input.token_ids.numel();
    let delay = input
        .pinned
        .as_ref()
        .map_or(0, |value| value.shape().dims()[0]);
    let padding = math.sub(&input.padding_action, &input.noise)?;
    let padding = math.mul(&padding, &input.uncommanded)?;
    let mut z = input.noise.clone();
    for (step, flow) in cfg.flow_steps().iter().enumerate() {
        z = pin(math, &z, input)?;
        let combined = math.cat(&[&z, &input.dof], 1)?;
        let mut x = math.cast(&math.linear(&combined, &format!("{head}.w1"))?, DType::BF16)?;
        let final_norm = &modulations.final_norm[step];
        let mut layers = cache
            .iter_mut()
            .zip(&modulations.layers)
            .enumerate()
            .peekable();
        let mut pending: Option<(Tensor, Tensor)> = None;
        #[cfg(feature = "ascend-910b-bf16-native")]
        {
            if let Some((_, (first_cache, (first_before, first_after)))) = layers.peek() {
                if first_cache.is_none() {
                    let before0 = &first_before[step];
                    let after0 = &first_after[step];
                    if let Some(outputs) =
                        crate::ascend_walloss::backend::ops::norm::try_action_adarms_initial_bf16(
                            math.ctx,
                            &x,
                            &before0.gate,
                            [&before0.scale, &before0.shift],
                            [&after0.scale, &after0.shift],
                            eps,
                        )?
                    {
                        pending = Some(outputs);
                    }
                }
            }
        }
        let mut normed = if pending.is_none() {
            let first_norm = layers
                .peek()
                .map_or(final_norm, |(_, (_, (before, _)))| &before[step]);
            adarms(math, &x, first_norm, eps)?
        } else {
            x.clone()
        };
        while let Some((index, (layer_cache, (before, after)))) = layers.next() {
            let name = format!("{language}.layers.{index}");
            let before = &before[step];
            let after = &after[step];
            let (hidden, post_attention) = if let Some(ready) = pending.take() {
                ready
            } else {
                let mixed = if let Some(layer_cache) = layer_cache {
                    let name = format!("{name}.self_attn");
                    let qkv = qkv(
                        math,
                        Some(&normed),
                        None,
                        &name,
                        "_action",
                        cfg,
                        &input.action_cos,
                        &input.action_signed_sin,
                        (layer_cache, prompt_capacity),
                    )?;
                    #[cfg(feature = "ascend-910b-bf16-native")]
                    let y = math.attention_packed(
                        &qkv.query,
                        &layer_cache.key,
                        &layer_cache.value,
                        &input.action_mask,
                        layer_cache.packed.as_ref().map(|packed| &packed.key_nz),
                        layer_cache.packed.as_ref().map(|packed| &packed.value_nz),
                    )?;
                    #[cfg(not(feature = "ascend-910b-bf16-native"))]
                    let y = math.attention(
                        &qkv.query,
                        &layer_cache.key,
                        &layer_cache.value,
                        &input.action_mask,
                    )?;
                    math.linear(
                        &math.sigmoid_mul(&y, &qkv.gate)?,
                        &format!("{name}.o_proj_action"),
                    )?
                } else {
                    normed.clone()
                };
                gated_residual_and_adarms(math, &x, &mixed, &before.gate, after, eps)?
            };
            let mlp = project_mlp(&post_attention, &format!("{name}.mlp_action_expert"))?;
            // Fuse the MLP residual with the following layer's input norm, and
            // with that layer's first residual when it has no attention mix.
            let mut fused_next = false;
            #[cfg(feature = "ascend-910b-bf16-native")]
            {
                if let Some((_, (next_cache, (next_before, next_after)))) = layers.peek() {
                    if next_cache.is_none() {
                        let before1 = &next_before[step];
                        let after1 = &next_after[step];
                        if let Some(outputs) =
                            crate::ascend_walloss::backend::ops::norm::try_action_adarms_pair_bf16(
                                math.ctx,
                                &hidden,
                                &mlp,
                                &after.gate,
                                [&before1.scale, &before1.shift],
                                &before1.gate,
                                [&after1.scale, &after1.shift],
                                eps,
                            )?
                        {
                            pending = Some(outputs);
                            fused_next = true;
                        }
                    }
                }
            }
            if !fused_next {
                let next_norm = layers
                    .peek()
                    .map_or(final_norm, |(_, (_, (before, _)))| &before[step]);
                (x, normed) =
                    gated_residual_and_adarms(math, &hidden, &mlp, &after.gate, next_norm, eps)?;
            }
        }
        let velocity = math.cast(
            &math.linear(&normed, &format!("{head}.action_proj_back"))?,
            DType::F32,
        )?;
        let velocity = math.add(&math.mul(&velocity, &input.dof)?, &padding)?;
        let displacement = math.unary(Unary::MultiplyScalar(flow.delta), &velocity)?;
        z = math.add(&z, &displacement)?;
    }
    pin(math, &z, input)
}
