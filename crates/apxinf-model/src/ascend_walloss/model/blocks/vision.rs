use apxinf_core::{Result, Tensor};

use crate::ascend_walloss::backend::{
    ops::gemm::{gemm_bias_before_rounding, GemmBiasArgs},
    Context, GemmArgs,
};
use crate::ascend_walloss::weights::PatchWeights;

/// Weights for the independently replayable vision patch projection.
pub(in crate::ascend_walloss) struct PatchEmbedding(PatchWeights);

impl PatchEmbedding {
    pub fn load(
        ctx: &Context,
        checkpoint: &crate::ascend_walloss::CheckpointWeights,
    ) -> Result<Self> {
        crate::ascend_walloss::backend::ops::validate_device(ctx)?;
        Ok(Self(PatchWeights::upload(ctx, checkpoint)?))
    }

    pub fn widths(&self) -> [usize; 2] {
        [self.0.features, self.0.width]
    }

    pub fn enqueue(&self, ctx: &Context, patches: &Tensor, output: &mut Tensor) -> Result<()> {
        gemm_bias_before_rounding(
            ctx,
            GemmBiasArgs {
                gemm: GemmArgs::new(patches, &self.0.weight, output),
                bias: &self.0.bias,
            },
        )
    }
}

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(in crate::ascend_walloss) fn supports_vision_half_rotation(width: usize) -> bool {
    crate::ascend_walloss::backend::ops::rope::supports_f32_half_rotation(width)
}

#[cfg(feature = "ascend-910b-bf16-cann")]
const BATCHED_FRAME_ENDS: [usize; 3] = [308, 588, 868];

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(in crate::ascend_walloss) fn supports_vision_frame_batching(
    frame_ends: &[usize],
    heads: usize,
    width: usize,
) -> bool {
    frame_ends == BATCHED_FRAME_ENDS && heads == 16 && width == 64
}

#[cfg(feature = "ascend-910b-bf16-cann")]
fn frame_batched_attention(
    math: &super::math::Math<'_>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scratch: &mut crate::ascend_walloss::backend::ops::attention::PackedSelfAttentionScratch,
) -> Result<Option<Tensor>> {
    use crate::ascend_walloss::backend::ops::{
        attention::{self, AttentionArgs},
        shape_ops::try_row_view,
    };
    use apxinf_core::DType;

    let [first_end, second_end, tokens] = BATCHED_FRAME_ENDS;
    let matrix = (tokens, 16 * 64);
    let output = math.output(matrix, DType::BF16)?;
    #[cfg(feature = "ascend-910b-bf16-native")]
    if attention::try_packed_self_attention_bf16_with_scratch(
        math.ctx,
        q,
        k,
        v,
        &BATCHED_FRAME_ENDS.map(|end| end as i64),
        &mut output.reshape((tokens, 16, 64))?,
        scratch,
    )? {
        return Ok(Some(output));
    }
    #[cfg(not(feature = "ascend-910b-bf16-native"))]
    let _ = scratch;
    let q = q.reshape(matrix)?;
    let k = k.reshape(matrix)?;
    let v = v.reshape(matrix)?;
    // The two equal-length frames are contiguous and can share a batch.
    let group = |start, batch, rows| -> Result<Option<_>> {
        let view = |tensor| {
            try_row_view(math.ctx, tensor, start, batch * rows)?
                .map(|view| view.reshape((batch, rows, 16, 64)))
                .transpose()
        };
        match [view(&q)?, view(&k)?, view(&v)?, view(&output)?] {
            [Some(q), Some(k), Some(v), Some(out)] => Ok(Some((q, k, v, out))),
            _ => Ok(None),
        }
    };
    let (Some(first), Some(tail)) = (
        group(0, 1, first_end)?,
        group(first_end, 2, second_end - first_end)?,
    ) else {
        return Ok(None);
    };
    for (q, k, v, mut out) in [first, tail] {
        attention::attention(math.ctx, AttentionArgs::new(&q, &k, &v, &mut out))?;
    }
    Ok(Some(output))
}

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) fn vision(
    math: &super::math::Math<'_>,
    cfg: &crate::ascend_walloss::CheckpointGeometry,
    input: &super::Inputs,
) -> Result<Tensor> {
    use crate::ascend_walloss::backend::ops::pointwise::arithmetic::Unary;
    let v = cfg.vision();
    let base = "model.visual";
    let prefix = format!("{base}.patch_embed.proj");
    let mut residual = math.linear(&input.patches, &prefix)?;
    let mut update = input.vision_bias.clone();
    let depth = v.hidden_size / v.num_heads;
    #[cfg(feature = "ascend-910b-bf16-native")]
    let mut mlp_scratch =
        crate::ascend_walloss::backend::ops::gemm::try_allocate_bias_gelu_mlp_bf16_scratch(
            math.ctx,
            residual.shape().dims()[0],
            v.hidden_size,
            v.intermediate_size,
        )?;
    let mut attention_scratch =
        crate::ascend_walloss::backend::ops::attention::PackedSelfAttentionScratch::default();
    for i in 0..v.depth {
        let prefix = format!("{base}.blocks.{i}");
        let (hidden, normalized) =
            math.add_layer_norm(&residual, &update, &format!("{prefix}.norm1"))?;
        let qkv = math.linear(&normalized, &format!("{prefix}.attn.qkv"))?;
        let [q, k, values] = split_qkv(
            math,
            &qkv,
            v.num_heads,
            depth,
            &input.vision_cos,
            &input.vision_sin,
        )?;
        let batched = if input.vision_frame_batched {
            frame_batched_attention(math, &q, &k, &values, &mut attention_scratch)?
        } else {
            None
        };
        let attended = match batched {
            Some(output) => output,
            None => math.attention(&q, &k, &values, &input.vision_mask)?,
        };
        let attention_update = math.linear(&attended, &format!("{prefix}.attn.proj"))?;
        let (attention_hidden, normalized) =
            math.add_layer_norm(&hidden, &attention_update, &format!("{prefix}.norm2"))?;
        update = vision_mlp(
            math,
            &normalized,
            &prefix,
            #[cfg(feature = "ascend-910b-bf16-native")]
            mlp_scratch.as_mut(),
        )?;
        residual = attention_hidden;
    }
    let merge = v.spatial_merge_size * v.spatial_merge_size;
    let (_, normalized) =
        math.add_layer_norm(&residual, &update, &format!("{base}.merger.norm"))?;
    let rows = normalized.shape().dims()[0];
    let grouped = normalized.reshape((rows / merge, v.hidden_size * merge))?;
    let hidden = math.linear(&grouped, &format!("{base}.merger.linear_fc1"))?;
    let hidden = math.unary(Unary::GeluExact, &hidden)?;
    math.linear(&hidden, &format!("{base}.merger.linear_fc2"))
}

#[cfg(feature = "ascend-910b-bf16-cann")]
fn vision_mlp(
    math: &super::math::Math<'_>,
    input: &Tensor,
    prefix: &str,
    #[cfg(feature = "ascend-910b-bf16-native")] scratch: Option<
        &mut crate::ascend_walloss::backend::ops::gemm::BiasGeluBf16Scratch,
    >,
) -> Result<Tensor> {
    use crate::ascend_walloss::backend::ops::pointwise::arithmetic::Unary;

    let fc1 = format!("{prefix}.mlp.linear_fc1");
    let fc2 = format!("{prefix}.mlp.linear_fc2");
    #[cfg(feature = "ascend-910b-bf16-native")]
    if let (Some(up), Some(down), Some(scratch)) = (
        math.weights.vision_mlp_weight(&fc1),
        math.weights.vision_mlp_weight(&fc2),
        scratch,
    ) {
        let mut out = math.output(input.shape().clone(), input.dtype())?;
        crate::ascend_walloss::backend::ops::gemm::gemm_bias_gelu_mlp_bf16(
            math.ctx, input, up, down, scratch, &mut out,
        )?;
        return Ok(out);
    }

    let hidden = math.unary(Unary::GeluTanh, &math.linear(input, &fc1)?)?;
    math.linear(&hidden, &fc2)
}

#[cfg(feature = "ascend-910b-bf16-cann")]
fn split_qkv(
    math: &super::math::Math<'_>,
    qkv: &Tensor,
    heads: usize,
    depth: usize,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<[Tensor; 3]> {
    use crate::ascend_walloss::backend::ops::rope;
    use apxinf_core::DType;

    #[cfg(feature = "ascend-910b-bf16-native")]
    if heads == 16 && supports_vision_half_rotation(depth) {
        if let Some(outputs) = rope::try_split_qkv_rope_bf16(math.ctx, qkv, cos, sin)? {
            return Ok(outputs);
        }
    }

    let rows = qkv.shape().dims()[0];
    let hidden = heads * depth;
    let tnd = (rows, heads, depth);
    let [qk, value] = math.split_last(qkv, [2 * hidden, hidden])?;
    let qk = qk.reshape((rows, 2 * heads, depth))?;
    let [query, key] = if supports_vision_half_rotation(depth) {
        let qk = math.cast(&qk, DType::F32)?;
        let mut rotated = math.output(qk.shape().clone(), DType::F32)?;
        rope::rotate_half_f32(math.ctx, &qk, cos, sin, &mut rotated)?;
        let rotated = math.cast(&rotated, DType::BF16)?;
        let rotated = rotated.reshape((rows, 2 * hidden))?;
        let [q, k] = math.split_last(&rotated, [hidden; 2])?;
        [q.reshape(tnd)?, k.reshape(tnd)?]
    } else {
        math.rotate_qk(&qk, heads, heads, cos, sin, None)?
    };
    Ok([query, key, value.reshape(tnd)?])
}
