use std::collections::HashMap;

use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::ops::{self, Conv1dArgs, Conv1dSemantic};
use apxinf_cuda_new::{CudaContext, transfers};

use super::speaker_frontend::{HOP, SpeakerFrontend};
use super::speaker_weights::{ConvWeights, Res2Weights, SpeakerWeights};

pub struct SpeakerEncoder {
    frontend: SpeakerFrontend,
    weights: SpeakerWeights,
}

pub(super) struct SpeakerGeometry {
    stem_reflection: Tensor,
    reflection: [Tensor; 3],
    broadcast: Tensor,
}

impl SpeakerGeometry {
    pub(super) fn new(ctx: &CudaContext, samples: usize) -> Result<Self> {
        let rows = samples / HOP;
        Ok(Self {
            stem_reflection: reflection_ids(ctx, rows, 2)?,
            reflection: [
                reflection_ids(ctx, rows, 2)?,
                reflection_ids(ctx, rows, 3)?,
                reflection_ids(ctx, rows, 4)?,
            ],
            broadcast: upload_ids(ctx, &vec![0; rows])?,
        })
    }
}

impl SpeakerEncoder {
    pub fn from_weights(ctx: &CudaContext, checkpoint: &HashMap<String, Tensor>) -> Result<Self> {
        Ok(Self {
            frontend: SpeakerFrontend::load(ctx)?,
            weights: SpeakerWeights::load(ctx, checkpoint)?,
        })
    }

    pub fn encode(&self, ctx: &CudaContext, waveform: &Tensor) -> Result<Tensor> {
        let &[samples] = waveform.shape().dims() else {
            return Err(Error::Other("speaker waveform must be a vector".into()));
        };
        let geometry = SpeakerGeometry::new(ctx, samples)?;
        self.encode_with_geometry(ctx, waveform, &geometry)
    }

    pub(super) fn encode_with_geometry(
        &self,
        ctx: &CudaContext,
        waveform: &Tensor,
        geometry: &SpeakerGeometry,
    ) -> Result<Tensor> {
        let mel = self.frontend.run(ctx, waveform)?;
        let rows = mel.shape().dims()[0];
        if geometry.broadcast.shape().dims() != [rows] {
            return Err(Error::Other(
                "speaker geometry does not match waveform".into(),
            ));
        }
        let weights = &self.weights;
        let mut state = relu(
            ctx,
            &conv(ctx, &mel, &weights.stem, 1, Some(&geometry.stem_reflection))?,
        )?;
        let mut features = Vec::with_capacity(3);
        for (i, (weights, ids)) in weights.blocks.iter().zip(&geometry.reflection).enumerate() {
            state = res2net(ctx, &state, weights, i + 2, ids, &geometry.broadcast)?;
            features.push(state.clone());
        }
        let aggregate = concat(ctx, &features)?;
        let aggregate = tdnn(ctx, &aggregate, &weights.aggregate, 1)?;
        let stats = allocate(ctx, 1, 3072)?;
        ops::whisper_frontend::temporal_statistics(ctx, &aggregate, None, &stats)?;
        let stats_repeated = gather(ctx, &stats, &geometry.broadcast)?;
        let attention_input =
            ops::elementwise::concat_columns(ctx, &[&aggregate, &stats_repeated])?;
        let attention = tdnn(ctx, &attention_input, &weights.attention, 1)?;
        let activated = allocate(ctx, rows, 128)?;
        ops::whisper_frontend::tanh(ctx, &attention, &activated)?;
        let logits = conv(ctx, &activated, &weights.attention_logits, 1, None)?;
        let pooled = allocate(ctx, 1, 3072)?;
        ops::whisper_frontend::temporal_statistics(ctx, &aggregate, Some(&logits), &pooled)?;
        conv(ctx, &pooled, &weights.project, 1, None)
    }
}

fn allocate(ctx: &CudaContext, rows: usize, channels: usize) -> Result<Tensor> {
    ctx.allocate_output(Shape::new(vec![rows, channels]), DType::BF16)
}

fn concat(ctx: &CudaContext, matrices: &[Tensor]) -> Result<Tensor> {
    ops::elementwise::concat_columns(ctx, &matrices.iter().collect::<Vec<_>>())
}

fn upload_ids(ctx: &CudaContext, ids: &[i32]) -> Result<Tensor> {
    transfers::to_cuda_on(ctx, &Tensor::from_i32(vec![ids.len()], ids)?)
}

fn reflection_ids(ctx: &CudaContext, rows: usize, pad: usize) -> Result<Tensor> {
    let rows =
        i32::try_from(rows).map_err(|_| Error::Other("speaker time axis too long".into()))?;
    let pad = pad as i32;
    let end = rows
        .checked_add(pad)
        .filter(|_| rows > pad && rows <= i32::MAX / 2)
        .ok_or_else(|| Error::Other("invalid speaker reflection geometry".into()))?;
    let ids: Vec<i32> = (-pad..end)
        .map(|j| {
            if j < 0 {
                -j
            } else if j >= rows {
                2 * (rows - 1) - j
            } else {
                j
            }
        })
        .collect();
    upload_ids(ctx, &ids)
}

fn gather(ctx: &CudaContext, input: &Tensor, ids: &Tensor) -> Result<Tensor> {
    let output = allocate(ctx, ids.shape().dims()[0], input.shape().dims()[1])?;
    ops::embedding_gather(ctx, input, ids, &output)?;
    Ok(output)
}

fn conv(
    ctx: &CudaContext,
    input: &Tensor,
    weights: &ConvWeights,
    dilation: usize,
    reflect: Option<&Tensor>,
) -> Result<Tensor> {
    let rows = input.shape().dims()[0];
    let columns = input.shape().dims()[1];
    let &[channels, _, width] = weights.weight.shape().dims() else {
        return Err(Error::Other(
            "invalid speaker convolution weight rank".into(),
        ));
    };
    let padded = match (width, reflect) {
        (1, None) => input.clone(),
        (width, Some(ids)) if width > 1 => {
            if ids.shape().dims() != [rows + dilation * (width - 1)] {
                return Err(Error::Other(
                    "invalid speaker convolution reflection length".into(),
                ));
            }
            gather(ctx, input, ids)?
        }
        _ => {
            return Err(Error::Other(
                "invalid speaker convolution reflection binding".into(),
            ));
        }
    };
    let input = padded.reshape(vec![1, padded.shape().dims()[0], columns])?;
    let mut output = ctx.allocate_output(Shape::new(vec![1, rows, channels]), DType::BF16)?;
    let mut args = Conv1dArgs::new(Conv1dSemantic::Conv1d, &input, &weights.weight, &mut output)
        .with_bias(&weights.bias);
    args.dilation = dilation;
    ops::conv1d(ctx, args)?;
    output.reshape(vec![rows, channels])
}

fn relu(ctx: &CudaContext, input: &Tensor) -> Result<Tensor> {
    let output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    ops::code2wav::clamp(ctx, input, &output, 0.0, f32::INFINITY)?;
    Ok(output)
}

fn tdnn(
    ctx: &CudaContext,
    input: &Tensor,
    weights: &ConvWeights,
    dilation: usize,
) -> Result<Tensor> {
    relu(ctx, &conv(ctx, input, weights, dilation, None)?)
}

fn add(ctx: &CudaContext, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out = ctx.allocate_output(a.shape().clone(), DType::BF16)?;
    ops::elementwise_add(ctx, a, b, &out)?;
    Ok(out)
}

fn res2net(
    ctx: &CudaContext,
    residual: &Tensor,
    weights: &Res2Weights,
    dilation: usize,
    reflect: &Tensor,
    broadcast: &Tensor,
) -> Result<Tensor> {
    let input = tdnn(ctx, residual, &weights.input, 1)?;
    let mut parts = Vec::with_capacity(8);
    parts.push(transfers::narrow_columns_bf16(ctx, &input, 0, 64)?);
    for (i, weights) in weights.splits.iter().enumerate() {
        let part = transfers::narrow_columns_bf16(ctx, &input, (i + 1) * 64, 64)?;
        let part = if i == 0 {
            part
        } else {
            add(ctx, &part, &parts[i])?
        };
        parts.push(relu(
            ctx,
            &conv(ctx, &part, weights, dilation, Some(reflect))?,
        )?);
    }
    let combined = tdnn(ctx, &concat(ctx, &parts)?, &weights.output, 1)?;
    let mean = allocate(ctx, 1, 512)?;
    ops::mean_rows(ctx, &combined, &mean)?;
    let squeezed = tdnn(ctx, &mean, &weights.squeeze, 1)?;
    let gates = conv(ctx, &squeezed, &weights.excite, 1, None)?;
    let gates = gather(ctx, &gates, broadcast)?;
    use ops::attention::{OutputGateArgs, OutputGateNumerics, apply_output_gate};
    apply_output_gate(
        ctx,
        OutputGateArgs::new(&combined, &gates).with_numerics(OutputGateNumerics::RoundedSigmoid),
    )?;
    add(ctx, residual, &combined)
}
