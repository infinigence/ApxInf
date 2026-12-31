//! Host preparation of the canonical packed-patch request.

use apxinf_core::{DType, Device, Error, Result, Tensor};
use half::bf16;

use super::super::{
    backend::{
        prompt_ids_row_view,
        transfers::{copy_cpu_to_npu, copy_cpu_to_npu_async},
        try_action_row_view, upload, AttentionVisibility, Context,
    },
    model::{supports_vision_frame_batching, supports_vision_half_rotation, Inputs},
    CheckpointGeometry,
};
use super::ActionVisibility;

/// One packed vision patch, in merge-group order. Corners and weights are
/// checkpoint-defined vision position-table interpolation metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionPatchPosition {
    pub axes: [u32; 2],
    pub corners: [usize; 4],
    pub weights: [f32; 4],
}

/// Canonical WALL-OSS-1.0-Nano inputs. Camera resize, tokenization and pose
/// normalization happen in the policy's input adapter.
pub struct NanoBf16Request<'a> {
    pub patches: &'a Tensor,
    pub vision_positions: &'a [VisionPatchPosition],
    /// Cumulative exclusive ends, one nonempty range for each image frame.
    pub vision_frame_ends: &'a [usize],
    pub token_ids: &'a [u32],
    pub prompt_valid: usize,
    /// Already include checkpoint-specific M-RoPE layout and RTC gap.
    pub prompt_positions: &'a [[u32; 3]],
    pub action_positions: &'a [[u32; 3]],
    pub noise: &'a Tensor,
    pub dof: &'a Tensor,
    pub padding_action: &'a Tensor,
    /// Normalized FP32 RTC rows only, excluding unpinned padding.
    pub pinned: Option<&'a Tensor>,
}

/// Validated host data. A rejected request never touches the prepared buffers.
pub(super) struct HostInputs {
    image_spans: Vec<(usize, usize)>,
    tensors: InputTensors,
    vision_mask: Vec<[usize; 2]>,
    vision_frame_batched: bool,
    prompt_mask: Vec<[usize; 2]>,
    prompt_mask_short: Option<Vec<[usize; 2]>>,
    prompt_valid: usize,
    action_mask: Vec<bool>,
    pinned: Option<Tensor>,
}

struct InputTensors {
    patches: Tensor,
    vision_bias: Tensor,
    vision_cos: Tensor,
    vision_sin: Tensor,
    token_ids: Tensor,
    prompt_live: Tensor,
    prompt_cos: Tensor,
    prompt_signed_sin: Tensor,
    action_cos: Tensor,
    action_signed_sin: Tensor,
    noise: Tensor,
    dof: Tensor,
    padding_action: Tensor,
}

/// Positions and masks already materialized for a prepared execution plan.
pub(super) struct BoundLayout {
    vision_positions: Vec<VisionPatchPosition>,
    vision_frame_ends: Vec<usize>,
    prompt_valid: usize,
    prompt_positions: Vec<[u32; 3]>,
    action_positions: Vec<[u32; 3]>,
    image_spans: Vec<(usize, usize)>,
    pinned_rows: usize,
}

impl BoundLayout {
    pub(super) fn new(request: &NanoBf16Request<'_>, dst: &Inputs) -> Self {
        Self {
            vision_positions: request.vision_positions.to_vec(),
            vision_frame_ends: request.vision_frame_ends.to_vec(),
            prompt_valid: request.prompt_valid,
            prompt_positions: request.prompt_positions.to_vec(),
            action_positions: request.action_positions.to_vec(),
            image_spans: dst.image_spans.clone(),
            pinned_rows: request.pinned.map_or(0, |tensor| tensor.shape().dims()[0]),
        }
    }

    pub(super) fn matches(
        &self,
        geometry: &CheckpointGeometry,
        request: &NanoBf16Request<'_>,
    ) -> bool {
        if self.vision_positions != request.vision_positions
            || self.vision_frame_ends != request.vision_frame_ends
            || self.prompt_valid != request.prompt_valid
            || self.prompt_positions != request.prompt_positions
            || self.action_positions != request.action_positions
            || request.token_ids.len() != self.prompt_positions.len()
            || request
                .pinned
                .map(|tensor| tensor.shape().dims().first().copied())
                != (self.pinned_rows != 0).then_some(Some(self.pinned_rows))
        {
            return false;
        }
        let image_id = geometry.vision_tokens().image_token_id;
        let actual = request
            .token_ids
            .iter()
            .enumerate()
            .filter_map(|(i, &id)| (id == image_id).then_some(i));
        actual.eq(self
            .image_spans
            .iter()
            .flat_map(|&(start, count)| start..start + count))
    }
}

fn all_finite(values: &[f32]) -> bool {
    // A branch-free scan lets the compiler check several operands at once.
    values
        .iter()
        .fold(true, |finite, value| finite & value.is_finite())
}

fn validate_dynamic(request: &NanoBf16Request<'_>, action_shape: [usize; 2]) -> Result<usize> {
    let [horizon, action_dim] = action_shape;
    for binding in [request.noise, request.dof, request.padding_action] {
        if binding.device() != Device::Cpu
            || binding.dtype() != DType::F32
            || binding.shape().dims() != [horizon, action_dim]
            || !all_finite(binding.as_f32()?)
        {
            return Err(Error::Contract(
                "Nano flow operands must be finite host F32 [horizon, action dim]",
            ));
        }
    }
    let dof = request.dof.as_f32()?;
    if dof.iter().any(|&value| value != 0.0 && value != 1.0) {
        return Err(Error::Contract(
            "Nano DOF mask must contain only zero and one",
        ));
    }
    let pinned_rows = if let Some(pinned) = request.pinned {
        let &[rows, dim] = pinned.shape().dims() else {
            return Err(Error::Contract("invalid Nano RTC tensor rank"));
        };
        if pinned.device() != Device::Cpu
            || pinned.dtype() != DType::F32
            || dim != action_dim
            || rows == 0
            || rows > horizon
            || !all_finite(pinned.as_f32()?)
        {
            return Err(Error::Contract("invalid Nano RTC prefix"));
        }
        rows
    } else {
        0
    };
    Ok(pinned_rows)
}

pub(super) fn refresh_values(
    ctx: &Context,
    dst: &Inputs,
    value_staging: &mut Tensor,
    request: &NanoBf16Request<'_>,
    vocabulary: usize,
    action_shape: [usize; 2],
) -> Result<()> {
    if request.patches.device() != Device::Cpu
        || request.patches.dtype() != DType::BF16
        || request.patches.shape() != dst.patches.shape()
        || request
            .token_ids
            .iter()
            .any(|&id| id as usize >= vocabulary || id > i32::MAX as u32)
    {
        return Err(Error::Contract(
            "invalid canonical Nano patch or prompt geometry",
        ));
    }
    validate_dynamic(request, action_shape)?;
    pack_request_values(
        value_staging,
        request.token_ids.iter().map(|&id| id as i32),
        request.noise.as_f32()?,
        request.dof.as_f32()?,
        request.padding_action.as_f32()?,
    )?;
    ctx.ensure_context();
    // The request copies are queued on the execution stream; run_request
    // synchronizes the stream before returning, so the borrowed host sources
    // stay valid until the transfers complete. Any failure synchronizes here
    // before the error propagates.
    let stream = ctx.raw_stream();
    let result = (|| -> Result<()> {
        for (source, destination) in [
            (request.patches, &dst.patches),
            (value_staging, &dst.request_values),
        ] {
            copy_cpu_to_npu_async(source, destination, stream)?;
        }
        if let (Some(source), Some(destination)) = (request.pinned, &dst.pinned) {
            copy_cpu_to_npu_async(source, destination, stream)?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = ctx.synchronize();
    }
    result
}

fn pack_request_values(
    staging: &mut Tensor,
    token_ids: impl ExactSizeIterator<Item = i32>,
    noise: &[f32],
    dof: &[f32],
    padding_action: &[f32],
) -> Result<()> {
    let action_words = staging.numel() - token_ids.len();
    pack_action_inputs(
        &mut staging.as_f32_mut()?[..action_words],
        noise,
        dof,
        padding_action,
    );
    let id_bytes = &mut staging.as_cpu_bytes_mut()?[action_words * size_of::<f32>()..];
    for (bytes, id) in id_bytes.chunks_exact_mut(size_of::<i32>()).zip(token_ids) {
        bytes.copy_from_slice(&id.to_ne_bytes());
    }
    Ok(())
}

fn pack_action_inputs(packed: &mut [f32], noise: &[f32], dof: &[f32], padding_action: &[f32]) {
    let stride = packed.len() / 4;
    let len = noise.len();
    packed[..len].copy_from_slice(noise);
    packed[stride..stride + len].copy_from_slice(dof);
    for (out, &value) in packed[2 * stride..2 * stride + len].iter_mut().zip(dof) {
        *out = 1.0 - value;
    }
    packed[3 * stride..3 * stride + len].copy_from_slice(padding_action);
}

pub(super) fn prepare_inputs(
    geometry: &CheckpointGeometry,
    visual_table: &Tensor,
    vocabulary: usize,
    request: &NanoBf16Request<'_>,
    action_shape: [usize; 2],
) -> Result<HostInputs> {
    let [horizon, _] = action_shape;
    let vision = geometry.vision();
    let text = geometry.text();
    let patches = request.vision_positions.len();
    let prompt = request.token_ids.len();
    let patch_width =
        vision.in_channels * vision.temporal_patch_size * vision.patch_size * vision.patch_size;
    let merge = vision.spatial_merge_size * vision.spatial_merge_size;
    let visual_head = vision.hidden_size / vision.num_heads;
    let visual = visual_table.as_f32()?;
    if request.patches.device() != Device::Cpu
        || request.patches.dtype() != DType::BF16
        || request.patches.shape().dims() != [patches, patch_width]
        || patches == 0
        || patches % merge != 0
        || visual_head % 4 != 0
        || visual_head == 0
        || request.vision_frame_ends.last().copied() != Some(patches)
        || request.prompt_positions.len() != prompt
        || request.action_positions.len() != horizon
        || request.prompt_valid == 0
        || request.prompt_valid > prompt
        || request
            .token_ids
            .iter()
            .any(|&value| value as usize >= vocabulary || value > i32::MAX as u32)
    {
        return Err(Error::Contract(
            "invalid canonical Nano patch or prompt geometry",
        ));
    }
    let mut vision_mask = Vec::with_capacity(patches);
    let mut start = 0;
    for &end in request.vision_frame_ends {
        if end <= start || end > patches || (end - start) % merge != 0 {
            return Err(Error::Contract("invalid Nano packed frame boundaries"));
        }
        vision_mask.resize(end, [start, end]);
        start = end;
    }
    let image_id = geometry.vision_tokens().image_token_id;
    let mut image_spans: Vec<(usize, usize)> = Vec::new();
    let mut image_count = 0;
    for (index, &id) in request.token_ids.iter().enumerate() {
        if id == image_id {
            if index >= request.prompt_valid {
                return Err(Error::Contract("image token in padded Nano prompt"));
            }
            if let Some((start, count)) = image_spans
                .last_mut()
                .filter(|(start, count)| *start + *count == index)
            {
                let _ = start;
                *count += 1;
            } else {
                image_spans.push((index, 1));
            }
            image_count += 1;
        }
    }
    if image_count != patches / merge {
        return Err(Error::Contract(
            "Nano image token and patch counts disagree",
        ));
    }
    let pinned_rows = validate_dynamic(request, action_shape)?;
    let action_visibility =
        ActionVisibility::new(request.prompt_valid, prompt, horizon, pinned_rows)?;
    let prompt_mask = (1..=prompt)
        .map(|end| [0, end.min(request.prompt_valid)])
        .collect();
    let prompt_mask_short = (prompt == 448).then(|| {
        (1..=384)
            .map(|end| [0, end.min(request.prompt_valid)])
            .collect()
    });
    let visual_width = vision.hidden_size;
    let mut bias = Vec::with_capacity(patches * visual_width);
    for position in request.vision_positions {
        if position
            .corners
            .iter()
            .any(|&index| index >= vision.num_position_embeddings)
            || position
                .weights
                .iter()
                .any(|&weight| !weight.is_finite() || !(0.0..=1.0).contains(&weight))
            || (position.weights.iter().sum::<f32>() - 1.0).abs() > 1e-5
        {
            return Err(Error::Contract("invalid Nano vision interpolation"));
        }
        let [a, b, c, d] = position.corners.map(|corner| {
            let start = corner * visual_width;
            &visual[start..start + visual_width]
        });
        let [wa, wb, wc, wd] = position.weights;
        // Accumulate the four FP32 products in corner order before rounding.
        bias.extend(
            a.iter()
                .zip(b)
                .zip(c)
                .zip(d)
                .map(|(((&a, &b), &c), &d)| bf16::from_f32(((a * wa + b * wb) + c * wc) + d * wd)),
        );
    }
    let (vision_cos, mut vision_sin) = vision_rotary_tables(request.vision_positions, visual_head)?;
    if supports_vision_half_rotation(visual_head) {
        // The fused operator applies the sign itself for the first half.
        for row in vision_sin.as_f32_mut()?.chunks_exact_mut(visual_head) {
            row.copy_within(visual_head / 2.., 0);
        }
    }
    let bands = geometry.mrope_section();
    let width = geometry.rotary_dim();
    let rope_columns: Vec<_> = (0..width / 2)
        .map(|j| {
            let lane = j % 3;
            let axis = if lane > 0 && j / 3 < bands[lane] {
                lane
            } else {
                0
            };
            let inverse = 1.0
                / text
                    .rope_parameters
                    .rope_theta
                    .powf((2 * j) as f32 / width as f32);
            (axis, inverse)
        })
        .collect();
    let rope = |positions: &[[u32; 3]]| {
        rotary_tables(positions.len(), width, true, |row, j| {
            let (axis, inverse) = rope_columns[j];
            positions[row][axis] as f32 * inverse
        })
    };
    let (prompt_cos, prompt_signed_sin) = rope(request.prompt_positions)?;
    let (action_cos, action_signed_sin) = rope(request.action_positions)?;
    let ids: Vec<_> = request.token_ids.iter().map(|&id| id as i32).collect();
    let live: Vec<_> = (0..prompt)
        .map(|row| {
            if row < request.prompt_valid {
                bf16::ONE
            } else {
                bf16::ZERO
            }
        })
        .collect();
    Ok(HostInputs {
        image_spans,
        tensors: InputTensors {
            patches: request.patches.clone(),
            vision_bias: Tensor::from_bf16((patches, visual_width), &bias)?,
            vision_cos,
            vision_sin,
            token_ids: Tensor::from_i32(vec![prompt], &ids)?,
            prompt_live: Tensor::from_bf16((prompt, 1), &live)?,
            prompt_cos,
            prompt_signed_sin,
            action_cos,
            action_signed_sin,
            noise: request.noise.clone(),
            dof: request.dof.clone(),
            padding_action: request.padding_action.clone(),
        },
        vision_mask,
        vision_frame_batched: supports_vision_frame_batching(
            request.vision_frame_ends,
            vision.num_heads,
            visual_head,
        ),
        prompt_mask,
        prompt_mask_short,
        prompt_valid: request.prompt_valid,
        action_mask: action_visibility.as_slice().to_vec(),
        pinned: request.pinned.cloned(),
    })
}

impl HostInputs {
    fn pack_request_values(&self, staging: &mut Tensor) -> Result<()> {
        pack_request_values(
            staging,
            self.tensors.token_ids.as_i32()?.iter().copied(),
            self.tensors.noise.as_f32()?,
            self.tensors.dof.as_f32()?,
            self.tensors.padding_action.as_f32()?,
        )
    }

    pub(super) fn upload(
        &self,
        ctx: &Context,
        geometry: &CheckpointGeometry,
    ) -> Result<(Inputs, Tensor)> {
        let x = &self.tensors;
        let put = |tensor| upload(ctx, tensor);
        let patches = x.patches.shape().dims()[0];
        let prompt = x.token_ids.numel();
        let horizon = x.noise.shape().dims()[0];
        let text = geometry.text();
        let kv_cols = text.linear_num_value_heads * text.linear_value_head_dim;
        let times = time_embeddings(geometry, geometry.action().action_hidden_size)?;
        let len = x.noise.numel();
        // Round each slot up to a 32-byte boundary for the 910 row views.
        // The views expose only the dense operands, excluding slot padding.
        // The prompt IDs follow the four aligned action slots.
        let stride = len
            .checked_next_multiple_of(8)
            .ok_or(Error::Contract("Nano action staging size overflow"))?;
        let words = stride
            .checked_mul(4)
            .and_then(|words| words.checked_add(prompt))
            .filter(|&words| words.checked_mul(size_of::<f32>()).is_some())
            .ok_or(Error::Contract("Nano request staging size overflow"))?;
        let mut staging = Tensor::zeros((words, 1), DType::F32);
        self.pack_request_values(&mut staging)?;
        let request_values = put(&staging)?;
        let operand = |row| -> Result<Tensor> {
            try_action_row_view(ctx, &request_values, row * stride, len)?
                .ok_or(Error::Contract("unaligned Nano action operand"))?
                .reshape(x.noise.shape().clone())
        };
        let [noise, dof, uncommanded, padding_action] =
            [operand(0)?, operand(1)?, operand(2)?, operand(3)?];
        let inputs = Inputs {
            image_spans: self.image_spans.clone(),
            patches: put(&x.patches)?,
            vision_bias: put(&x.vision_bias)?,
            vision_cos: put(&x.vision_cos)?,
            vision_sin: put(&x.vision_sin)?,
            token_ids: prompt_ids_row_view(ctx, &request_values, 4 * stride, prompt)?,
            prompt_live: put(&x.prompt_live)?,
            prompt_valid: self.prompt_valid,
            prompt_cos: put(&x.prompt_cos)?,
            prompt_signed_sin: put(&x.prompt_signed_sin)?,
            action_cos: put(&x.action_cos)?,
            action_signed_sin: put(&x.action_signed_sin)?,
            request_values,
            noise,
            dof,
            uncommanded,
            padding_action,
            vision_mask: AttentionVisibility::upload_contiguous(ctx, patches, &self.vision_mask)?,
            vision_frame_batched: self.vision_frame_batched,
            prompt_mask: AttentionVisibility::upload_contiguous(ctx, prompt, &self.prompt_mask)?,
            prompt_mask_short: self
                .prompt_mask_short
                .as_ref()
                .map(|mask| AttentionVisibility::upload_contiguous(ctx, 384, mask))
                .transpose()?,
            action_mask: AttentionVisibility::upload(
                ctx,
                1,
                horizon,
                prompt + horizon,
                &self.action_mask,
            )?,
            conv_zero: put(&Tensor::zeros(
                (text.linear_conv_kernel_dim, 3 * kv_cols),
                DType::F32,
            ))?,
            times: put(&times)?,
            rtc_condition_rows: self
                .pinned
                .as_ref()
                .map(|prefix| {
                    let rows = rtc_condition_rows(
                        geometry.flow_steps().len(),
                        horizon,
                        prefix.shape().dims()[0],
                    )?;
                    upload(ctx, &rows)
                })
                .transpose()?,
            pinned: self.pinned.as_ref().map(put).transpose()?,
        };
        Ok((inputs, staging))
    }

    pub(super) fn validate_profile(&self, dst: &Inputs) -> Result<()> {
        let x = &self.tensors;
        if self.image_spans != dst.image_spans
            || x.patches.shape() != dst.patches.shape()
            || x.token_ids.shape() != dst.token_ids.shape()
            || self.pinned.as_ref().map(Tensor::shape) != dst.pinned.as_ref().map(Tensor::shape)
        {
            return Err(Error::Contract("Nano request needs a new prepared profile"));
        }
        Ok(())
    }

    pub(super) fn update(
        &self,
        ctx: &Context,
        dst: &mut Inputs,
        value_staging: &mut Tensor,
    ) -> Result<()> {
        let x = &self.tensors;
        self.pack_request_values(value_staging)?;
        ctx.ensure_context();
        for (source, destination) in [
            (&x.patches, &dst.patches),
            (&x.vision_bias, &dst.vision_bias),
            (&x.vision_cos, &dst.vision_cos),
            (&x.vision_sin, &dst.vision_sin),
            (&x.prompt_live, &dst.prompt_live),
            (&x.prompt_cos, &dst.prompt_cos),
            (&x.prompt_signed_sin, &dst.prompt_signed_sin),
            (&x.action_cos, &dst.action_cos),
            (&x.action_signed_sin, &dst.action_signed_sin),
            (value_staging, &dst.request_values),
        ] {
            copy_cpu_to_npu(source, destination)?;
        }
        if let (Some(source), Some(destination)) = (&self.pinned, &dst.pinned) {
            copy_cpu_to_npu(source, destination)?;
        }
        dst.vision_mask.update_contiguous(ctx, &self.vision_mask)?;
        dst.prompt_mask.update_contiguous(ctx, &self.prompt_mask)?;
        if let (Some(dst_mask), Some(mask)) = (&mut dst.prompt_mask_short, &self.prompt_mask_short)
        {
            dst_mask.update_contiguous(ctx, mask)?;
        }
        dst.prompt_valid = self.prompt_valid;
        dst.action_mask.update(ctx, &self.action_mask)?;
        dst.vision_frame_batched = self.vision_frame_batched;
        Ok(())
    }
}

fn vision_rotary_tables(
    positions: &[VisionPatchPosition],
    width: usize,
) -> Result<(Tensor, Tensor)> {
    let axis_width = width / 4;
    let frequencies: Vec<_> = (0..axis_width)
        .map(|j| 1.0 / 10000.0f32.powf(j as f32 / axis_width as f32))
        .collect();
    let max_coordinate = positions
        .iter()
        .flat_map(|position| position.axes)
        .max()
        .unwrap_or(0);
    // Use a dense table only when the coordinate range is small relative to
    // the patch count. Sparse or large coordinates use the direct calculation.
    if (max_coordinate as usize) >= positions.len() / 2 {
        return rotary_tables(positions.len(), width, false, |row, j| {
            positions[row].axes[j / axis_width] as f32 * frequencies[j % axis_width]
        });
    }

    let half_width = width / 2;
    let (axis_cos, axis_sin) = rotary_tables(
        max_coordinate as usize + 1,
        half_width,
        false,
        |coordinate, j| coordinate as f32 * frequencies[j],
    )?;
    let axis_cos = axis_cos.as_f32()?;
    let axis_sin = axis_sin.as_f32()?;
    let shape = (positions.len(), 1, width);
    let mut cos = Tensor::zeros(shape, DType::F32);
    let mut sin = Tensor::zeros(shape, DType::F32);
    for ((position, cos), sin) in positions
        .iter()
        .zip(cos.as_f32_mut()?.chunks_exact_mut(width))
        .zip(sin.as_f32_mut()?.chunks_exact_mut(width))
    {
        // The cached axis rows have a negative sine half and a positive half.
        let (sin_negative, sin_positive) = sin.split_at_mut(half_width);
        for (axis, coordinate) in position.axes.into_iter().enumerate() {
            let source = coordinate as usize * half_width;
            let target = axis * axis_width..(axis + 1) * axis_width;
            cos[target.clone()].copy_from_slice(&axis_cos[source..source + axis_width]);
            sin_negative[target.clone()].copy_from_slice(&axis_sin[source..source + axis_width]);
            sin_positive[target]
                .copy_from_slice(&axis_sin[source + axis_width..source + half_width]);
        }
        cos.copy_within(..half_width, half_width);
    }
    Ok((cos, sin))
}

fn rotary_tables(
    rows: usize,
    width: usize,
    round: bool,
    angle: impl Fn(usize, usize) -> f32,
) -> Result<(Tensor, Tensor)> {
    let round = |value| {
        if round {
            bf16::from_f32(value).to_f32()
        } else {
            value
        }
    };
    let half = width / 2;
    let mut cos = Vec::with_capacity(rows * width);
    let mut sin = Vec::with_capacity(rows * width);
    for row in 0..rows {
        let start = cos.len();
        for column in 0..half {
            let theta = angle(row, column);
            cos.push(round(theta.cos()));
            sin.push(round(theta.sin()));
        }
        // Both halves use the same angles. Only the first sine half changes sign.
        cos.extend_from_within(start..);
        sin.extend_from_within(start..);
        for value in &mut sin[start..start + half] {
            *value = -*value;
        }
    }
    let shape = (rows, 1, width);
    Ok((
        Tensor::from_f32(shape, &cos)?,
        Tensor::from_f32(shape, &sin)?,
    ))
}

fn rtc_condition_rows(steps: usize, horizon: usize, delay: usize) -> Result<Tensor> {
    let count = steps
        .checked_mul(horizon)
        .ok_or(Error::Contract("Nano RTC condition row count overflow"))?;
    let pinned_row =
        i32::try_from(steps).map_err(|_| Error::Contract("Nano RTC condition index overflow"))?;
    let mut rows = Vec::with_capacity(count);
    // The time-1 row follows the Euler rows. Prefix length is fixed by the
    // prepared profile, so this index tensor also stays fixed across refreshes.
    for step in 0..pinned_row {
        rows.extend(std::iter::repeat_n(pinned_row, delay));
        rows.extend(std::iter::repeat_n(step, horizon - delay));
    }
    Tensor::from_i32(vec![count], &rows)
}

fn time_embeddings(cfg: &super::super::CheckpointGeometry, width: usize) -> Result<Tensor> {
    let half = width / 2;
    let scale = 10000.0f32.ln() / (half - 1) as f32;
    let mut data = Vec::with_capacity((cfg.flow_steps().len() + 1) * width);
    for t in cfg
        .flow_steps()
        .iter()
        .map(|step| step.time)
        .chain(std::iter::once(1.0))
    {
        let phases: Vec<_> = (0..half).map(|i| t * (-scale * i as f32).exp()).collect();
        data.extend(phases.iter().map(|x| x.sin()));
        data.extend(phases.iter().map(|x| x.cos()));
    }
    Tensor::from_f32((cfg.flow_steps().len() + 1, width), &data)
}
