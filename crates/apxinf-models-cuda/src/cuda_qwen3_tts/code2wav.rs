//! Qwen3-TTS speech tokenizer code2wav decoder: split RVQ, causal
//! pre-transformer, transposed-conv upsampling and the HiFi-style decoder,
//! BF16 on apxinf-cuda-new.
//!
//! Every stage reproduces the reference's per-operator BF16 rounding: one
//! rounding per torch operator call, with the bias folded only where the
//! reference folds it (convolution, `Linear`, and the `gemm_bias` epilogue
//! all write `round(acc + bias)`).
//!
//! Layout: every activation lives in a rank-2 `[rows, channels]` buffer and
//! reaches the rank-3 operators through zero-copy `reshape`
//! (`[1, rows, channels]` for convolution, `[rows, heads, head_dim]` for
//! rope and attention). Causal convolution pads symmetrically and consumes a
//! prefix view, which is exactly the reference's left fill plus zero extra
//! padding at stride 1; transposed convolution writes the full
//! `(rows - 1) * stride + kernel` window and slices `rows * stride`.

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::ops::pointwise::gelu_exact;
use apxinf_cuda_new::ops::{
    self, Conv1dArgs, Conv1dSemantic, GemmArgs, GemmBiasArgs, GemmWeightLayout, NormArgs,
};
use apxinf_cuda_new::{CudaBuffer, CudaContext as Context};

use super::code2wav_config::*;
use super::code2wav_dump::{Tap, read_f32};
use super::code2wav_weights::{DTYPE, Weights};
use super::decoder::view_rows;

fn alloc(ctx: &Context, dims: &[usize]) -> Result<Tensor> {
    ctx.allocate_output(Shape::new(dims.to_vec()), DTYPE)
}

fn gemm_kn(ctx: &Context, a: &Tensor, w: &Tensor, out: &mut Tensor) -> Result<()> {
    ops::gemm(ctx, GemmArgs::new(a, w, out)).map_err(|error| {
        Error::Other(format!(
            "code2wav gemm {:?} x {:?}: {error}",
            a.shape().dims(),
            w.shape().dims()
        ))
    })
}

/// `out = round(a @ w + bias)` with the checkpoint's `[n, k]` weight layout.
fn gemm_major(
    ctx: &Context,
    a: &Tensor,
    w: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let mut gemm = GemmArgs::new(a, w, out);
    gemm.weight_layout = GemmWeightLayout::OutputMajor;
    ops::gemm_bias(ctx, GemmBiasArgs { gemm, bias }).map_err(|error| {
        Error::Other(format!(
            "code2wav gemm_bias {:?} x {:?}: {error}",
            a.shape().dims(),
            w.shape().dims()
        ))
    })
}

#[allow(clippy::too_many_arguments)]
fn conv(
    ctx: &Context,
    semantic: Conv1dSemantic,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    out: &mut Tensor,
) -> Result<()> {
    let out_channels = out.shape().dims()[2];
    let mut args = Conv1dArgs::new(semantic, input, weight, out);
    args.direct_channel_last = matches!(semantic, Conv1dSemantic::Conv1d) || out_channels > 1;
    args.stride = stride;
    args.padding = padding;
    args.dilation = dilation;
    args.groups = groups;
    ops::conv1d(ctx, args).map_err(|error| {
        Error::Other(format!(
            "code2wav conv {semantic:?} input={:?} weight={:?} stride={stride} padding={padding} dilation={dilation} groups={groups}: {error}",
            input.shape().dims(),
            weight.shape().dims()
        ))
    })?;
    match bias {
        Some(bias) => {
            let rows = out.shape().dims()[1];
            let flat = out.reshape(Shape::new(vec![rows, out_channels]))?;
            ops::elementwise_add_bias(ctx, &flat, bias, &flat).map_err(|error| {
                Error::Other(format!(
                    "code2wav conv bias {semantic:?} rows={rows} cols={out_channels}: {error}"
                ))
            })
        }
        None => Ok(()),
    }
}

/// Causal convolution: `padding = (kernel - 1) * dilation` on both sides, then
/// the `[0, rows)` prefix, which equals the reference's left fill at stride 1.
#[allow(clippy::too_many_arguments)]
fn causal_conv(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out_channels: usize,
    dilation: usize,
    kernel: usize,
    groups: usize,
) -> Result<Tensor> {
    let padding = dilation * (kernel - 1);
    let padded = input.shape().dims()[0] + padding;
    let full = alloc(ctx, &[padded, out_channels])?;
    causal_conv_into(ctx, input, weight, bias, dilation, padding, groups, &full)
}

#[allow(clippy::too_many_arguments)]
fn causal_conv_into(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    dilation: usize,
    padding: usize,
    groups: usize,
    full: &Tensor,
) -> Result<Tensor> {
    let dims = input.shape().dims();
    let (rows, in_channels) = (dims[0], dims[1]);
    let out_channels = full.shape().dims()[1];
    let source = input.reshape(Shape::new(vec![1, rows, in_channels]))?;
    let mut destination = full.reshape(Shape::new(vec![1, rows + padding, out_channels]))?;
    conv(
        ctx,
        Conv1dSemantic::Conv1d,
        &source,
        weight,
        bias,
        1,
        padding,
        dilation,
        groups,
        &mut destination,
    )?;
    view_rows(full, 0, rows, out_channels)
}

/// Transposed convolution upsampling `rows -> rows * stride` with the
/// reference's right-hand cut (`kernel - stride` columns dropped).
#[allow(clippy::too_many_arguments)]
fn transpose_conv(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    rows: usize,
    in_channels: usize,
    out_channels: usize,
    stride: usize,
    kernel: usize,
) -> Result<Tensor> {
    let full_rows = (rows - 1) * stride + kernel;
    let full = alloc(ctx, &[full_rows, out_channels])?;
    let source = input.reshape(Shape::new(vec![1, rows, in_channels]))?;
    let mut destination = full.reshape(Shape::new(vec![1, full_rows, out_channels]))?;
    conv(
        ctx,
        Conv1dSemantic::ConvTranspose1d,
        &source,
        weight,
        Some(bias),
        stride,
        0,
        1,
        1,
        &mut destination,
    )?;
    view_rows(&full, 0, rows * stride, out_channels)
}

/// Bias-free 1x1 convolution over channel-last buffers, written in place.
fn project(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    rows: usize,
    in_channels: usize,
    out_channels: usize,
    out: &mut Tensor,
) -> Result<()> {
    let source = input.reshape(Shape::new(vec![1, rows, in_channels]))?;
    let mut destination = out.reshape(Shape::new(vec![1, rows, out_channels]))?;
    let mut args = Conv1dArgs::new(Conv1dSemantic::Conv1d, &source, weight, &mut destination);
    args.direct_channel_last = true;
    ops::conv1d(ctx, args)
        .map_err(|error| Error::Other(format!("code2wav 1x1 projection: {error}")))
}

fn rms_norm(ctx: &Context, input: &Tensor, weight: &Tensor, out: &Tensor) -> Result<()> {
    ops::norm(ctx, NormArgs::rms(input, weight, out, RMS_EPS))
        .map_err(|error| Error::Other(format!("code2wav rms norm: {error}")))
}

fn layer_norm(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    out: &Tensor,
) -> Result<()> {
    ops::norm(
        ctx,
        NormArgs::layer(input, weight, bias, out, LAYER_NORM_EPS),
    )
    .map_err(|error| Error::Other(format!("code2wav layer norm: {error}")))
}

fn add(ctx: &Context, a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    ops::elementwise_add(ctx, a, b, out)
        .map_err(|error| Error::Other(format!("code2wav add: {error}")))
}

fn channel_scale(ctx: &Context, input: &Tensor, gamma: &Tensor, out: &Tensor) -> Result<()> {
    ops::channel_scale(ctx, input, gamma, out)
        .map_err(|error| Error::Other(format!("code2wav channel scale: {error}")))
}

fn snake(ctx: &Context, input: &Tensor, alpha: &Tensor, beta: &Tensor, out: &Tensor) -> Result<()> {
    ops::codec_snake_beta(ctx, input, alpha, beta, out)
        .map_err(|error| Error::Other(format!("code2wav snake beta: {error}")))
}

fn snake_bias(
    ctx: &Context,
    input: &Tensor,
    bias: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    out: &Tensor,
) -> Result<()> {
    ops::snake_beta_bias(ctx, input, bias, alpha, beta, out)
        .map_err(|error| Error::Other(format!("code2wav snake beta bias: {error}")))
}

fn add_bias_residual(
    ctx: &Context,
    residual: &Tensor,
    current: &Tensor,
    bias: &Tensor,
    out: &Tensor,
) -> Result<()> {
    ops::add_bias_residual(ctx, residual, current, bias, out)
        .map_err(|error| Error::Other(format!("code2wav add bias residual: {error}")))
}

fn view(tensor: &Tensor, dims: &[usize]) -> Result<Tensor> {
    tensor
        .reshape(Shape::new(dims.to_vec()))
        .map_err(|error| Error::Other(format!("code2wav reshape {dims:?}: {error}")))
}

fn upload_i32(ctx: &Context, values: &[i32], dims: &[usize]) -> Result<Tensor> {
    let tensor = ctx.allocate_output(Shape::new(dims.to_vec()), DType::I32)?;
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let buffer = CudaBuffer::from_tensor(&tensor).map_err(Error::Cuda)?;
    buffer
        .copy_from_host_on(&bytes, ctx.stream())
        .map_err(|error| Error::Other(format!("code2wav i32 upload: {error}")))?;
    Ok(tensor)
}

/// Row `row` of a device `[rows, cols]` I32 tensor as a `[cols]` view.
fn i32_row(tensor: &Tensor, row: usize, cols: usize) -> Result<Tensor> {
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    let view = buffer
        .view(row * cols * 4, cols * 4)
        .map_err(|error| Error::Other(format!("code2wav i32 row view: {error}")))?;
    view.as_tensor(Shape::new(vec![cols]), DType::I32)
        .map_err(|error| Error::Other(format!("code2wav i32 row tensor: {error}")))
}

/// Stage names accepted by `--stop-after`, in forward order.
pub const STAGES: [&str; 12] = [
    "s0-quantizer",
    "s1-pre-conv",
    "s2-pre-transformer",
    "s3-upsample-0",
    "s4-upsample-1",
    "s5-decoder-0",
    "s6-decoder-1",
    "s7-decoder-2",
    "s8-decoder-3",
    "s9-decoder-4",
    "s10-decoder-5",
    "s11-decoder-6",
];

fn halts(tap: &Option<&mut Tap>, stage: &str) -> bool {
    tap.as_deref().is_some_and(|sink| sink.halt(stage))
}

macro_rules! capture {
    ($sink:expr, $ctx:expr, $name:expr, $tensor:expr) => {{
        if let Some(sink) = $sink.as_deref_mut() {
            sink.capture($ctx, $name, $tensor)?;
        }
    }};
}

pub struct Code2WavDecoder {
    ctx: Arc<Context>,
    weights: RefCell<Weights>,
}

impl Code2WavDecoder {
    pub fn load(directory: &Path, device_id: usize, autotune: bool) -> Result<Self> {
        let ctx = Arc::new(Context::new_with_autotune(device_id, autotune).map_err(Error::Cuda)?);
        let weights = Weights::load(directory)?;
        Ok(Self::from_weights(ctx, weights))
    }

    pub(super) fn load_with_encoder(
        directory: &Path,
        ctx: Arc<Context>,
    ) -> Result<(Self, super::mimi::MimiEncoder)> {
        let (weights, encoder) =
            Weights::load_with(directory, |raw| super::mimi::MimiEncoder::load(&ctx, raw))?;
        Ok((Self::from_weights(ctx, weights), encoder))
    }

    fn from_weights(ctx: Arc<Context>, weights: Weights) -> Self {
        eprintln!(
            "[qwen3-tts] code2wav weights loaded: {} bytes in {} tensors ({} HF keys consumed, {} skipped)",
            weights.total_bytes(),
            weights.tensor_keys(),
            weights.consumed_keys(),
            weights.skipped_keys()
        );
        Self {
            ctx,
            weights: RefCell::new(weights),
        }
    }

    pub fn ctx(&self) -> &Context {
        &self.ctx
    }

    pub fn weights(&self) -> std::cell::RefMut<'_, Weights> {
        self.weights.borrow_mut()
    }

    /// Samples produced by `frames` code frames.
    pub fn samples(&self, frames: usize) -> usize {
        frames * TOTAL_UPSAMPLE
    }

    /// Decode `frames` frames of `codes` (frame-major `[frames * 16]`: code
    /// `q` of frame `t` at index `t * 16 + q`) into a `[samples, 1]` BF16
    /// waveform clamped to `[-1, 1]`.
    pub fn decode(&self, codes: &[i32], frames: usize) -> Result<Tensor> {
        self.decode_tapped(codes, frames, None)
    }

    pub fn decode_tapped(
        &self,
        codes: &[i32],
        frames: usize,
        tap: Option<&mut Tap>,
    ) -> Result<Tensor> {
        let mut weights = self.weights.borrow_mut();
        forward(&self.ctx, &mut weights, codes, frames, tap)
    }

    /// Upload the index tensors one forward reads. A captured forward reuses
    /// them, so the graph carries no H2D copy.
    pub fn upload_indices(&self, codes: &[i32], frames: usize) -> Result<DecodeIndices> {
        prepare_indices(&self.ctx, codes, frames)
    }

    pub(super) fn decode_device_codes(&self, codes: &Tensor) -> Result<Tensor> {
        let &[frames, N_Q] = codes.shape().dims() else {
            return Err(Error::Other(
                "code2wav device codes must have shape [frames, 16]".into(),
            ));
        };
        let indices = DecodeIndices::allocate_chunk(&self.ctx, frames)?;
        indices.copy_frame_major(&self.ctx, codes)?;
        self.decode_indices(&indices, frames)
    }

    /// Forward over already-uploaded indices; no host copy, capture-safe.
    pub fn decode_indices(&self, indices: &DecodeIndices, frames: usize) -> Result<Tensor> {
        let mut weights = self.weights.borrow_mut();
        forward_uploaded(&self.ctx, &mut weights, indices, frames, None)
    }

    /// Reference `chunked_decode(300, 25)`: decode each chunk with 25 frames of
    /// left context, then drop the context samples from the output.
    pub fn chunked_decode(&self, codes: &[i32], frames: usize) -> Result<Vec<f32>> {
        if codes.len() != frames * N_Q {
            return Err(Error::Other(format!(
                "code2wav codes length {} does not match {frames} frames x {N_Q}",
                codes.len()
            )));
        }
        let mut samples: Vec<f32> = Vec::with_capacity(self.samples(frames));
        let mut start = 0usize;
        while start < frames {
            let end = (start + CHUNK_SIZE).min(frames);
            let context = if start > LEFT_CONTEXT {
                LEFT_CONTEXT
            } else {
                start
            };
            let begin = start - context;
            let wav = self.decode(&codes[begin * N_Q..end * N_Q], end - begin)?;
            let values = read_f32(&self.ctx, &wav)?;
            let skip = context * TOTAL_UPSAMPLE;
            let keep = (end - begin) * TOTAL_UPSAMPLE;
            samples.extend_from_slice(&values[skip..keep]);
            start = end;
        }
        Ok(samples)
    }
}

fn forward(
    ctx: &Context,
    weights: &mut Weights,
    codes: &[i32],
    frames: usize,
    tap: Option<&mut Tap>,
) -> Result<Tensor> {
    let indices = prepare_indices(ctx, codes, frames)?;
    forward_uploaded(ctx, weights, &indices, frames, tap)
}

/// Device-resident index tensors for one frame count. They are caller-owned,
/// so a captured forward never issues an H2D copy.
pub struct DecodeIndices {
    ids: Tensor,
    positions: Tensor,
}

impl DecodeIndices {
    pub(super) fn allocate_chunk(ctx: &Context, frames: usize) -> Result<Self> {
        if !(1..=CHUNK_SIZE + LEFT_CONTEXT).contains(&frames) {
            return Err(Error::Other("invalid code2wav chunk frame count".into()));
        }
        let ids = ctx.allocate_output(Shape::new(vec![N_Q, frames]), DType::I32)?;
        let positions: Vec<i32> = (0..frames as i32).collect();
        let positions = upload_i32(ctx, &positions, &[frames])?;
        Ok(Self { ids, positions })
    }

    pub(super) fn copy_frame_major(&self, ctx: &Context, codes: &Tensor) -> Result<()> {
        let frames = self.positions.shape().numel();
        if codes.shape().dims() != [frames, N_Q]
            || codes.dtype() != DType::I32
            || codes.device() != apxinf_core::Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(
                "invalid code2wav device code shape or storage".into(),
            ));
        }
        for group in 0..N_Q {
            apxinf_cuda_new::transfers::read_i32_column(
                ctx,
                codes,
                group,
                &i32_row(&self.ids, group, frames)?,
            )?;
        }
        Ok(())
    }

    /// Device ids buffer `[N_Q, frames]`, quantizer-major i32.
    ///
    /// Exposed so a caller that pre-captured a forward can rewrite the indices
    /// in place; uploading fresh tensors instead would change the addresses the
    /// captured nodes read from.
    pub fn ids(&self) -> &Tensor {
        &self.ids
    }
}

fn prepare_indices(ctx: &Context, codes: &[i32], frames: usize) -> Result<DecodeIndices> {
    if frames == 0 {
        return Err(Error::Other(
            "code2wav decode needs at least one frame".into(),
        ));
    }
    if codes.len() != frames * N_Q {
        return Err(Error::Other(format!(
            "code2wav codes length {} does not match {frames} frames x {N_Q}",
            codes.len()
        )));
    }

    // Quantizer-major code ids `[N_Q, frames]` and rope positions `[frames]`.
    let mut quantizer_major = Vec::with_capacity(frames * N_Q);
    for code in 0..N_Q {
        for frame in 0..frames {
            quantizer_major.push(codes[frame * N_Q + code]);
        }
    }
    let ids = upload_i32(ctx, &quantizer_major, &[N_Q, frames])?;
    let positions: Vec<i32> = (0..frames as i32).collect();
    let positions = upload_i32(ctx, &positions, &[frames])?;
    Ok(DecodeIndices { ids, positions })
}

fn forward_uploaded(
    ctx: &Context,
    weights: &mut Weights,
    indices: &DecodeIndices,
    frames: usize,
    mut tap: Option<&mut Tap>,
) -> Result<Tensor> {
    let DecodeIndices { ids, positions } = indices;

    // ---- S0: split residual vector quantizer ------------------------------
    let first = alloc(ctx, &[frames, CB_DIM])?;
    ops::embedding_gather(
        ctx,
        &weights.get(ctx, "quant.first.cb0")?,
        &i32_row(&ids, 0, frames)?,
        &first,
    )
    .map_err(|error| Error::Other(format!("code2wav semantic codebook: {error}")))?;
    capture!(
        tap,
        ctx,
        "quantizer.rvq_first.vq.layers.0.project_out",
        &first
    );

    let rest = alloc(ctx, &[frames, CB_DIM])?;
    ops::embedding_gather(
        ctx,
        &weights.get(ctx, "quant.rest.cb0")?,
        &i32_row(&ids, 1, frames)?,
        &rest,
    )
    .map_err(|error| Error::Other(format!("code2wav acoustic codebook 0: {error}")))?;
    capture!(
        tap,
        ctx,
        "quantizer.rvq_rest.vq.layers.0.project_out",
        &rest
    );
    let layer_values = alloc(ctx, &[frames, CB_DIM])?;
    for layer in 1..N_Q_REST {
        let table = format!("quant.rest.cb{layer}");
        ops::embedding_gather(
            ctx,
            &weights.get(ctx, &table)?,
            &i32_row(&ids, 1 + layer, frames)?,
            &layer_values,
        )
        .map_err(|error| Error::Other(format!("code2wav acoustic codebook {layer}: {error}")))?;
        capture!(
            tap,
            ctx,
            &format!("quantizer.rvq_rest.vq.layers.{layer}.project_out"),
            &layer_values
        );
        ops::add_into(ctx, &layer_values, &rest)
            .map_err(|error| Error::Other(format!("code2wav codebook accumulate: {error}")))?;
    }

    let mut first_projection = alloc(ctx, &[frames, CODEBOOK_DIM])?;
    project(
        ctx,
        &first,
        &weights.get(ctx, "quant.first.out.w")?,
        frames,
        CB_DIM,
        CODEBOOK_DIM,
        &mut first_projection,
    )?;
    capture!(
        tap,
        ctx,
        "quantizer.rvq_first.output_proj",
        &first_projection
    );
    let mut rest_projection = alloc(ctx, &[frames, CODEBOOK_DIM])?;
    project(
        ctx,
        &rest,
        &weights.get(ctx, "quant.rest.out.w")?,
        frames,
        CB_DIM,
        CODEBOOK_DIM,
        &mut rest_projection,
    )?;
    capture!(tap, ctx, "quantizer.rvq_rest.output_proj", &rest_projection);
    let quantized = alloc(ctx, &[frames, CODEBOOK_DIM])?;
    add(ctx, &first_projection, &rest_projection, &quantized)?;
    if halts(&tap, "s0-quantizer") {
        return Ok(quantized);
    }

    // ---- S1: causal 3-tap convolution to the latent width -----------------
    let latent = causal_conv(
        ctx,
        &quantized,
        &weights.get(ctx, "pre_conv.w")?,
        Some(&weights.get(ctx, "pre_conv.b")?),
        LATENT_DIM,
        1,
        3,
        1,
    )?;
    capture!(tap, ctx, "pre_conv.conv", &latent);
    if halts(&tap, "s1-pre-conv") {
        return Ok(latent);
    }

    // ---- S2: causal sliding-window pre-transformer ------------------------
    let mut hidden = alloc(ctx, &[frames, HIDDEN])?;
    gemm_major(
        ctx,
        &latent,
        &weights.get(ctx, "tf.in.w")?,
        &weights.get(ctx, "tf.in.b")?,
        &mut hidden,
    )?;
    capture!(tap, ctx, "pre_transformer.input_proj", &hidden);
    for layer in 0..LAYERS {
        let prefix = format!("tf.l{layer}");
        let stage = format!("pre_transformer.layers.{layer}");

        let normed = alloc(ctx, &[frames, HIDDEN])?;
        rms_norm(
            ctx,
            &hidden,
            &weights.get(ctx, &format!("{prefix}.iln.w"))?,
            &normed,
        )?;
        capture!(tap, ctx, &format!("{stage}.input_layernorm"), &normed);

        let mut query = alloc(ctx, &[frames, INTER])?;
        gemm_kn(
            ctx,
            &normed,
            &weights.get(ctx, &format!("{prefix}.q.w"))?,
            &mut query,
        )?;
        capture!(tap, ctx, &format!("{stage}.self_attn.q_proj"), &query);
        let mut key = alloc(ctx, &[frames, INTER])?;
        gemm_kn(
            ctx,
            &normed,
            &weights.get(ctx, &format!("{prefix}.k.w"))?,
            &mut key,
        )?;
        capture!(tap, ctx, &format!("{stage}.self_attn.k_proj"), &key);
        let mut value = alloc(ctx, &[frames, INTER])?;
        gemm_kn(
            ctx,
            &normed,
            &weights.get(ctx, &format!("{prefix}.v.w"))?,
            &mut value,
        )?;
        capture!(tap, ctx, &format!("{stage}.self_attn.v_proj"), &value);

        let query_heads = view(&query, &[frames, HEADS, HEAD_DIM])?;
        let key_heads = view(&key, &[frames, HEADS, HEAD_DIM])?;
        let value_heads = view(&value, &[frames, HEADS, HEAD_DIM])?;
        ops::partial_rope(ctx, &query_heads, &positions, HEAD_DIM, ROPE_THETA)
            .map_err(|error| Error::Other(format!("code2wav layer {layer} query rope: {error}")))?;
        ops::partial_rope(ctx, &key_heads, &positions, HEAD_DIM, ROPE_THETA)
            .map_err(|error| Error::Other(format!("code2wav layer {layer} key rope: {error}")))?;
        let attended = alloc(ctx, &[frames, HEADS, HEAD_DIM])?;
        ops::window_attention(
            ctx,
            &query_heads,
            &key_heads,
            &value_heads,
            &attended,
            WINDOW,
            ATTENTION_SCALE,
        )
        .map_err(|error| Error::Other(format!("code2wav layer {layer} attention: {error}")))?;
        capture!(tap, ctx, &format!("@attn.{layer}"), &attended);

        let attended = view(&attended, &[frames, INTER])?;
        let mut projected = alloc(ctx, &[frames, HIDDEN])?;
        gemm_kn(
            ctx,
            &attended,
            &weights.get(ctx, &format!("{prefix}.o.w"))?,
            &mut projected,
        )?;
        capture!(tap, ctx, &format!("{stage}.self_attn.o_proj"), &projected);
        let attention_scaled = alloc(ctx, &[frames, HIDDEN])?;
        channel_scale(
            ctx,
            &projected,
            &weights.get(ctx, &format!("{prefix}.lsa.w"))?,
            &attention_scaled,
        )?;
        capture!(
            tap,
            ctx,
            &format!("{stage}.self_attn_layer_scale"),
            &attention_scaled
        );
        let attention_residual = alloc(ctx, &[frames, HIDDEN])?;
        add(ctx, &hidden, &attention_scaled, &attention_residual)?;

        let normed2 = alloc(ctx, &[frames, HIDDEN])?;
        rms_norm(
            ctx,
            &attention_residual,
            &weights.get(ctx, &format!("{prefix}.pln.w"))?,
            &normed2,
        )?;
        capture!(
            tap,
            ctx,
            &format!("{stage}.post_attention_layernorm"),
            &normed2
        );

        let mut gate = alloc(ctx, &[frames, INTER])?;
        gemm_kn(
            ctx,
            &normed2,
            &weights.get(ctx, &format!("{prefix}.gate.w"))?,
            &mut gate,
        )?;
        capture!(tap, ctx, &format!("{stage}.mlp.gate_proj"), &gate);
        let mut up = alloc(ctx, &[frames, INTER])?;
        gemm_kn(
            ctx,
            &normed2,
            &weights.get(ctx, &format!("{prefix}.up.w"))?,
            &mut up,
        )?;
        capture!(tap, ctx, &format!("{stage}.mlp.up_proj"), &up);
        let activated = alloc(ctx, &[frames, INTER])?;
        ops::elementwise_activation(ctx, &gate, &activated, ops::ElementwiseActivation::Silu)
            .map_err(|error| Error::Other(format!("code2wav layer {layer} silu: {error}")))?;
        let inner = alloc(ctx, &[frames, INTER])?;
        ops::elementwise_mul(ctx, &activated, &up, &inner)
            .map_err(|error| Error::Other(format!("code2wav layer {layer} gated mlp: {error}")))?;
        let mut down = alloc(ctx, &[frames, HIDDEN])?;
        gemm_kn(
            ctx,
            &inner,
            &weights.get(ctx, &format!("{prefix}.down.w"))?,
            &mut down,
        )?;
        capture!(tap, ctx, &format!("{stage}.mlp.down_proj"), &down);
        let mlp_scaled = alloc(ctx, &[frames, HIDDEN])?;
        channel_scale(
            ctx,
            &down,
            &weights.get(ctx, &format!("{prefix}.lsm.w"))?,
            &mlp_scaled,
        )?;
        capture!(tap, ctx, &format!("{stage}.mlp_layer_scale"), &mlp_scaled);
        let next = alloc(ctx, &[frames, HIDDEN])?;
        add(ctx, &attention_residual, &mlp_scaled, &next)?;
        hidden = next;
    }
    let normed = alloc(ctx, &[frames, HIDDEN])?;
    rms_norm(ctx, &hidden, &weights.get(ctx, "tf.norm.w")?, &normed)?;
    capture!(tap, ctx, "pre_transformer.norm", &normed);
    let mut projected = alloc(ctx, &[frames, LATENT_DIM])?;
    gemm_major(
        ctx,
        &normed,
        &weights.get(ctx, "tf.out.w")?,
        &weights.get(ctx, "tf.out.b")?,
        &mut projected,
    )?;
    capture!(tap, ctx, "pre_transformer.output_proj", &projected);
    if halts(&tap, "s2-pre-transformer") {
        return Ok(projected);
    }

    // ---- S3/S4: transposed-conv upsampling with ConvNeXt blocks -----------
    let mut rows = frames;
    let mut hidden = projected;
    for (index, factor) in UPSAMPLING_RATIOS.iter().enumerate() {
        let prefix = format!("up{index}");
        let source = format!("upsample.{index}");
        let upsampled = transpose_conv(
            ctx,
            &hidden,
            &weights.get(ctx, &format!("{prefix}.tc.w"))?,
            &weights.get(ctx, &format!("{prefix}.tc.b"))?,
            rows,
            LATENT_DIM,
            LATENT_DIM,
            *factor,
            *factor,
        )?;
        rows *= factor;
        capture!(tap, ctx, &format!("{source}.0.conv"), &upsampled);

        let depthwise = causal_conv(
            ctx,
            &upsampled,
            &weights.get(ctx, &format!("{prefix}.dw.w"))?,
            Some(&weights.get(ctx, &format!("{prefix}.dw.b"))?),
            LATENT_DIM,
            1,
            CONV_KERNEL,
            LATENT_DIM,
        )?;
        capture!(tap, ctx, &format!("{source}.1.dwconv.conv"), &depthwise);

        let normalised = alloc(ctx, &[rows, LATENT_DIM])?;
        layer_norm(
            ctx,
            &depthwise,
            &weights.get(ctx, &format!("{prefix}.ln.w"))?,
            &weights.get(ctx, &format!("{prefix}.ln.b"))?,
            &normalised,
        )?;
        capture!(tap, ctx, &format!("{source}.1.norm"), &normalised);

        let mut wide = alloc(ctx, &[rows, 4 * LATENT_DIM])?;
        gemm_major(
            ctx,
            &normalised,
            &weights.get(ctx, &format!("{prefix}.p1.w"))?,
            &weights.get(ctx, &format!("{prefix}.p1.b"))?,
            &mut wide,
        )?;
        capture!(tap, ctx, &format!("{source}.1.pwconv1"), &wide);
        let activated = gelu_exact(ctx, &wide)
            .map_err(|error| Error::Other(format!("code2wav exact gelu: {error}")))?;
        let mut narrow = alloc(ctx, &[rows, LATENT_DIM])?;
        gemm_major(
            ctx,
            &activated,
            &weights.get(ctx, &format!("{prefix}.p2.w"))?,
            &weights.get(ctx, &format!("{prefix}.p2.b"))?,
            &mut narrow,
        )?;
        capture!(tap, ctx, &format!("{source}.1.pwconv2"), &narrow);
        let gamma_scaled = alloc(ctx, &[rows, LATENT_DIM])?;
        channel_scale(
            ctx,
            &narrow,
            &weights.get(ctx, &format!("{prefix}.gamma"))?,
            &gamma_scaled,
        )?;
        let block = alloc(ctx, &[rows, LATENT_DIM])?;
        add(ctx, &upsampled, &gamma_scaled, &block)?;
        hidden = block;
        let stage = if index == 0 {
            "s3-upsample-0"
        } else {
            "s4-upsample-1"
        };
        if halts(&tap, stage) {
            return Ok(hidden);
        }
    }

    // ---- S5: decoder stem -------------------------------------------------
    let mut block_input = causal_conv(
        ctx,
        &hidden,
        &weights.get(ctx, "dec0.w")?,
        Some(&weights.get(ctx, "dec0.b")?),
        DECODER_DIM,
        1,
        CONV_KERNEL,
        1,
    )?;
    capture!(tap, ctx, "decoder.0.conv", &block_input);
    if halts(&tap, "s5-decoder-0") {
        return Ok(block_input);
    }

    // ---- S6..S9: decoder blocks ------------------------------------------
    let max_padding = RESIDUAL_DILATIONS.into_iter().max().unwrap_or(0) * (CONV_KERNEL - 1);
    let mut block_rows = rows;
    let mut activation_elements = 0;
    let mut convolution_elements = 0;
    for (index, rate) in UPSAMPLE_RATES.into_iter().enumerate() {
        block_rows *= rate;
        let channels = DECODER_DIM >> (index + 1);
        activation_elements = activation_elements.max(block_rows * channels);
        convolution_elements = convolution_elements.max((block_rows + max_padding) * channels);
    }
    // The kernels use one stream. Each convolution has finished reading the
    // activation before the next one overwrites it; the two conv results have
    // disjoint lifetimes too. Keep addresses stable across prepare and capture.
    let activation_scratch = alloc(ctx, &[activation_elements])?;
    let convolution_scratch = alloc(ctx, &[convolution_elements])?;
    let residual_scratch = alloc(ctx, &[activation_elements])?;
    for block in 1..=UPSAMPLE_RATES.len() {
        let in_channels = DECODER_DIM >> (block - 1);
        let out_channels = DECODER_DIM >> block;
        let rate = UPSAMPLE_RATES[block - 1];
        let prefix = format!("dec{block}");
        let source = format!("decoder.{block}.block");

        let activated = alloc(ctx, &[rows, in_channels])?;
        snake(
            ctx,
            &block_input,
            &weights.get(ctx, &format!("{prefix}.snake0.a"))?,
            &weights.get(ctx, &format!("{prefix}.snake0.b"))?,
            &activated,
        )?;
        capture!(tap, ctx, &format!("{source}.0"), &activated);

        let mut current = transpose_conv(
            ctx,
            &activated,
            &weights.get(ctx, &format!("{prefix}.tc.w"))?,
            &weights.get(ctx, &format!("{prefix}.tc.b"))?,
            rows,
            in_channels,
            out_channels,
            rate,
            2 * rate,
        )?;
        rows *= rate;
        capture!(tap, ctx, &format!("{source}.1.conv"), &current);

        let activation = view_rows(&activation_scratch, 0, rows, out_channels)?;
        let pointwise = view_rows(&convolution_scratch, 0, rows, out_channels)?;
        let mut residual = view_rows(&residual_scratch, 0, rows, out_channels)?;
        for (slot, dilation) in RESIDUAL_DILATIONS.iter().enumerate() {
            let residual_prefix = format!("{prefix}.ru{slot}");
            let unit = format!("{source}.{}", 2 + slot);
            snake(
                ctx,
                &current,
                &weights.get(ctx, &format!("{residual_prefix}.a1.a"))?,
                &weights.get(ctx, &format!("{residual_prefix}.a1.b"))?,
                &activation,
            )?;
            capture!(tap, ctx, &format!("{unit}.act1"), &activation);

            let c1_bias = weights.get(ctx, &format!("{residual_prefix}.c1.b"))?;
            let padding = dilation * (CONV_KERNEL - 1);
            let full = view_rows(&convolution_scratch, 0, rows + padding, out_channels)?;
            let dilated = causal_conv_into(
                ctx,
                &activation,
                &weights.get(ctx, &format!("{residual_prefix}.c1.w"))?,
                None,
                *dilation,
                padding,
                1,
                &full,
            )?;
            capture!(tap, ctx, &format!("{unit}.conv1.conv"), &dilated);
            snake_bias(
                ctx,
                &dilated,
                &c1_bias,
                &weights.get(ctx, &format!("{residual_prefix}.a2.a"))?,
                &weights.get(ctx, &format!("{residual_prefix}.a2.b"))?,
                &activation,
            )?;
            capture!(tap, ctx, &format!("{unit}.act2"), &activation);

            let source_view = activation.reshape(Shape::new(vec![1, rows, out_channels]))?;
            let mut destination = pointwise.reshape(Shape::new(vec![1, rows, out_channels]))?;
            let c2_bias = weights.get(ctx, &format!("{residual_prefix}.c2.b"))?;
            conv(
                ctx,
                Conv1dSemantic::Conv1d,
                &source_view,
                &weights.get(ctx, &format!("{residual_prefix}.c2.w"))?,
                None,
                1,
                0,
                1,
                1,
                &mut destination,
            )?;
            capture!(tap, ctx, &format!("{unit}.conv2.conv"), &pointwise);

            add_bias_residual(ctx, &pointwise, &current, &c2_bias, &residual)?;
            capture!(tap, ctx, &format!("{unit}.residual"), &residual);
            std::mem::swap(&mut current, &mut residual);
        }
        block_input = current;
        let stage = format!("s{}-decoder-{}", 5 + block, block);
        if halts(&tap, &stage) {
            return Ok(block_input);
        }
    }

    // ---- S10/S11: output activation and waveform -------------------------
    let tail_channels = DECODER_DIM >> UPSAMPLE_RATES.len();
    let tail = alloc(ctx, &[rows, tail_channels])?;
    snake(
        ctx,
        &block_input,
        &weights.get(ctx, "dec5.a")?,
        &weights.get(ctx, "dec5.b")?,
        &tail,
    )?;
    capture!(tap, ctx, "decoder.5", &tail);
    if halts(&tap, "s10-decoder-5") {
        return Ok(tail);
    }

    let waveform = causal_conv(
        ctx,
        &tail,
        &weights.get(ctx, "dec6.w")?,
        Some(&weights.get(ctx, "dec6.b")?),
        1,
        1,
        CONV_KERNEL,
        1,
    )?;
    capture!(tap, ctx, "decoder.6.conv", &waveform);
    let clamped = alloc(ctx, &[rows, 1])?;
    ops::clamp(ctx, &waveform, &clamped, CLAMP_LOW, CLAMP_HIGH)
        .map_err(|error| Error::Other(format!("code2wav clamp: {error}")))?;
    capture!(tap, ctx, "final_wav", &clamped);
    Ok(clamped)
}
