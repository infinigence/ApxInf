//! Whisper encoder (eager), matching `transformers` 4.57.3
//! `WhisperEncoder.forward` in F16 on CUDA.
//!
//! Pipeline: conv stem (stride-1 then **stride-2** k=3 Conv1d with exact
//! GELU between, 3000 mel frames -> 1500 encoder positions — v3-turbo
//! downsamples x2) -> `+ sinusoidal positions`
//! -> 32 pre-norm layers -> final LayerNorm. Per layer:
//! LN -> packed-QKV self-attention (Q pre-scaled by 0.125, attention scale
//! 1.0, no mask) -> out-proj -> residual add with F16 clamp;
//! LN -> fc1 -> exact GELU -> fc2 -> residual add with F16 clamp.

use apxinf_core::{Error, Result, Shape, Tensor};
use apxinf_cuda_new::ops::{AttentionArgs, AttentionMask};
use apxinf_cuda_new::{
    whisper_add, whisper_add_layer_norm, whisper_qkv_split, whisper_qkv_split_into,
    whisper_qkv_split_scale_into, whisper_scale, CudaContext as Context,
};

use super::ops::{self, DTYPE};
use super::weights::Weights;

const HEADS: usize = 20;
const HEAD_DIM: usize = 64;
const Q_SCALE: f32 = 0.125; // head_dim^-0.5; exact power of two in F16
const LN_EPS: f32 = 1e-5;
/// Encoder sequence length after the stride-2 conv2 (max_source_positions).
pub const ENC_FRAMES: usize = 1500;
/// Encoder hidden width (d_model).
pub const EMBED: usize = 1280;

pub struct Encoder {
    num_layers: usize,
}

impl Encoder {
    pub fn new(num_layers: usize) -> Self {
        Self { num_layers }
    }

    /// Run the encoder on the frontend mel output `[1, 3000, 128]` F16 and
    /// return the encoder memory `[1, 1500, 1280]` F16 (conv2 downsamples
    /// 3000 mel frames to 1500 positions, max_source_positions = 1500).
    pub fn run(&self, ctx: &Context, weights: &mut Weights, mel: &Tensor) -> Result<Tensor> {
        let mut memory = ops::alloc(ctx, &[1, ENC_FRAMES, EMBED])?;
        self.run_into(ctx, weights, mel, &mut memory)?;
        Ok(memory)
    }

    /// [`Self::run`] into a caller-owned `[1, 1500, 1280]` F16 buffer (a
    /// persistent session buffer whose address must stay fixed).
    pub fn run_into(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        mel: &Tensor,
        memory: &mut Tensor,
    ) -> Result<Tensor> {
        let mel_dims = mel.shape().dims().to_vec();
        if mel_dims != [1, super::frontend::FRAMES, super::frontend::MELS] {
            return Err(Error::Other(format!(
                "encoder expects mel [1, 3000, 128], got {mel_dims:?}"
            )));
        }
        if mel.dtype() != DTYPE {
            return Err(Error::Other(format!(
                "encoder expects F16 mel, got {:?}",
                mel.dtype()
            )));
        }
        let memory_dims = memory.shape().dims().to_vec();
        if memory_dims != [1, ENC_FRAMES, EMBED] || memory.dtype() != DTYPE {
            return Err(Error::Other(format!(
                "encoder output must be [1, {ENC_FRAMES}, {EMBED}] {DTYPE:?}, got {memory_dims:?} {:?}",
                memory.dtype()
            )));
        }

        self.stem_into(ctx, weights, mel, memory)?;
        let dims = memory.shape().dims().to_vec();
        let (tokens, embed) = (dims[1], dims[2]);

        // Layers run in rank-2 [tokens, embed]; the final LayerNorm writes
        // back into the caller's buffer.
        let mut hidden = memory.reshape(Shape::new(vec![tokens, embed]))?;
        for layer in 0..self.num_layers {
            hidden = self.layer_pub(ctx, weights, layer, &hidden)?;
        }

        let final_w = weights.get(ctx, "encoder.final_ln.w")?;
        let final_b = weights.get(ctx, "encoder.final_ln.b")?;
        let mut flat_out = memory.reshape(Shape::new(vec![tokens, embed]))?;
        ops::layer_norm_into(ctx, &hidden, &final_w, &final_b, LN_EPS, &mut flat_out)?;
        Ok(memory.clone())
    }

    /// Conv stem + sinusoidal positions into a caller-owned `[1, 1500, 1280]`
    /// F16 buffer: mel `[1, 3000, 128]` F16 (conv2 stride 2 downsamples x2).
    pub(crate) fn stem_into(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        mel: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        // Conv stem (channel-last conv1d; conv1 stride 1, conv2 stride 2, padding 1).
        let conv1_w = weights.get(ctx, "encoder.conv1.w")?;
        let conv1_b = weights.get(ctx, "encoder.conv1.b")?;
        let x = ops::conv1d(ctx, mel, &conv1_w, Some(&conv1_b), 1, 1)?;
        let x = ops::gelu_exact(ctx, &x)?;
        let conv2_w = weights.get(ctx, "encoder.conv2.w")?;
        let conv2_b = weights.get(ctx, "encoder.conv2.b")?;
        let x = ops::conv1d(ctx, &x, &conv2_w, Some(&conv2_b), 2, 1)?; // stride 2
        let x = ops::gelu_exact(ctx, &x)?;

        // Sinusoidal positions over all frames.
        let positions = weights.get(ctx, "encoder.positions")?;
        add_positions_into(ctx, &x, &positions, out)
    }

    /// One pre-norm layer over rank-2 `[tokens, embed]` input/output.
    pub(crate) fn layer_pub(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        layer: usize,
        input: &Tensor,
    ) -> Result<Tensor> {
        let p = format!("encoder.layers.{layer}");

        // --- Self-attention block ---
        let residual = input.clone();
        let ln1_w = weights.get(ctx, &format!("{p}.ln1.w"))?;
        let ln1_b = weights.get(ctx, &format!("{p}.ln1.b"))?;
        let flat = ops::layer_norm(ctx, input, &ln1_w, &ln1_b, LN_EPS)?;
        let dims = flat.shape().dims().to_vec();
        let (tokens, embed) = (dims[0], dims[1]);
        let batch = 1usize;

        let qkv_w = weights.get(ctx, &format!("{p}.qkv.w"))?;
        let qkv_b = weights.get(ctx, &format!("{p}.qkv.b"))?;
        let qkv = ops::gemm(ctx, &flat, &qkv_w, Some(&qkv_b))?; // [T, 3E]

        let mut attn_out = ops::alloc(ctx, &[batch, tokens, HEADS, HEAD_DIM])?;
        if ops::packed_attn() {
            let qkv_rows = qkv.reshape(Shape::new(vec![batch, tokens, 3, HEADS, HEAD_DIM]))?;
            apxinf_cuda_new::ops::attention(
                ctx,
                AttentionArgs {
                    scale: Q_SCALE,
                    ..AttentionArgs::from_packed_qkv(&qkv_rows, &mut attn_out)
                },
            )
            .map_err(|e| Error::Other(format!("encoder layer {layer} attention: {e}")))?;
        } else {
            let (mut q, k, v) = whisper_qkv_split(ctx, &qkv, batch, tokens, HEADS, HEAD_DIM)?;
            // Reference order: q_proj * scaling, then attention with scale 1.0.
            whisper_scale(ctx, &mut q, Q_SCALE)?;
            apxinf_cuda_new::ops::attention(
                ctx,
                AttentionArgs {
                    mask: AttentionMask::None,
                    scale: 1.0,
                    ..AttentionArgs::new(&q, &k, &v, &mut attn_out)
                },
            )
            .map_err(|e| Error::Other(format!("encoder layer {layer} attention: {e}")))?;
        }
        let attn_flat = attn_out.reshape(apxinf_core::Shape::new(vec![batch * tokens, embed]))?;

        let o_w = weights.get(ctx, &format!("{p}.o.w"))?;
        let o_b = weights.get(ctx, &format!("{p}.o.b"))?;
        let projected = ops::gemm(ctx, &attn_flat, &o_w, Some(&o_b))?;

        let attn_residual = add_clamped(ctx, &residual, &projected)?;

        // --- FFN block ---
        let residual2 = attn_residual.clone();
        let ln2_w = weights.get(ctx, &format!("{p}.ln2.w"))?;
        let ln2_b = weights.get(ctx, &format!("{p}.ln2.b"))?;
        let flat2 = ops::layer_norm(ctx, &attn_residual, &ln2_w, &ln2_b, LN_EPS)?;

        let fc1_w = weights.get(ctx, &format!("{p}.fc1.w"))?;
        let fc1_b = weights.get(ctx, &format!("{p}.fc1.b"))?;
        let inner = ops::gemm(ctx, &flat2, &fc1_w, Some(&fc1_b))?;
        let inner = ops::gelu_exact(ctx, &inner)?;
        let fc2_w = weights.get(ctx, &format!("{p}.fc2.w"))?;
        let fc2_b = weights.get(ctx, &format!("{p}.fc2.b"))?;
        let outer = ops::gemm(ctx, &inner, &fc2_w, Some(&fc2_b))?;

        add_clamped(ctx, &residual2, &outer)
    }
}

/// Fixed-address stage buffers for one encoder pass, allocated once per
/// model load so the relaxed session's operator cache keys recur across
/// transcriptions. Layer outputs ping-pong between `hid_a` and `hid_b`, so
/// every layer reads and writes distinct buffers.
pub struct EncoderSpace {
    /// `[1, FRAMES, EMBED]` conv1 output.
    pub conv1: Tensor,
    /// `[1, FRAMES, EMBED]` GELU(conv1).
    pub conv1b: Tensor,
    /// `[1, ENC_FRAMES, EMBED]` conv2 output.
    pub conv2: Tensor,
    /// `[1, ENC_FRAMES, EMBED]` GELU(conv2), input of the positions add.
    pub conv2b: Tensor,
    /// `[ENC_FRAMES, EMBED]` LayerNorm output (reused by all three LNs).
    pub ln: Tensor,
    /// `[ENC_FRAMES, 3*EMBED]` packed QKV projection.
    pub qkv: Tensor,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub attn: Tensor,
    /// `[ENC_FRAMES, EMBED]` attention out-projection.
    pub proj: Tensor,
    /// `[ENC_FRAMES, EMBED]` attention residual sum.
    pub res: Tensor,
    /// `[ENC_FRAMES, 4*EMBED]` fc1 output.
    pub fc_in: Tensor,
    /// `[ENC_FRAMES, 4*EMBED]` GELU(fc1).
    pub gelu: Tensor,
    /// `[ENC_FRAMES, EMBED]` fc2 output.
    pub ffn: Tensor,
    /// `[ENC_FRAMES, EMBED]` layer output (even layers).
    pub hid_a: Tensor,
    /// `[ENC_FRAMES, EMBED]` layer output (odd layers).
    pub hid_b: Tensor,
}

impl EncoderSpace {
    pub fn new(ctx: &Context) -> Result<Self> {
        let f16_alloc = |dims: &[usize], label: &str| -> Result<Tensor> {
            ctx.allocate_output(Shape::new(dims.to_vec()), DTYPE)
                .map_err(|e| Error::Other(format!("whisper encoder space {label}: {e}")))
        };
        let frames = super::frontend::FRAMES;
        let heads = [1, ENC_FRAMES, HEADS, HEAD_DIM];
        Ok(Self {
            conv1: f16_alloc(&[1, frames, EMBED], "conv1")?,
            conv1b: f16_alloc(&[1, frames, EMBED], "conv1b")?,
            conv2: f16_alloc(&[1, ENC_FRAMES, EMBED], "conv2")?,
            conv2b: f16_alloc(&[1, ENC_FRAMES, EMBED], "conv2b")?,
            ln: f16_alloc(&[ENC_FRAMES, EMBED], "ln")?,
            qkv: f16_alloc(&[ENC_FRAMES, 3 * EMBED], "qkv")?,
            q: f16_alloc(&heads, "q")?,
            k: f16_alloc(&heads, "k")?,
            v: f16_alloc(&heads, "v")?,
            attn: f16_alloc(&heads, "attn")?,
            proj: f16_alloc(&[ENC_FRAMES, EMBED], "proj")?,
            res: f16_alloc(&[ENC_FRAMES, EMBED], "res")?,
            fc_in: f16_alloc(&[ENC_FRAMES, 4 * EMBED], "fc_in")?,
            gelu: f16_alloc(&[ENC_FRAMES, 4 * EMBED], "gelu")?,
            ffn: f16_alloc(&[ENC_FRAMES, EMBED], "ffn")?,
            hid_a: f16_alloc(&[ENC_FRAMES, EMBED], "hid_a")?,
            hid_b: f16_alloc(&[ENC_FRAMES, EMBED], "hid_b")?,
        })
    }
}

impl Encoder {
    /// [`Self::run_into`] over a caller-owned [`EncoderSpace`]: every
    /// intermediate stage lands in a buffer whose address recurs.
    pub fn run_into_ws(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        mel: &Tensor,
        space: &mut EncoderSpace,
        memory: &mut Tensor,
    ) -> Result<Tensor> {
        let mel_dims = mel.shape().dims().to_vec();
        if mel_dims != [1, super::frontend::FRAMES, super::frontend::MELS] {
            return Err(Error::Other(format!(
                "encoder expects mel [1, 3000, 128], got {mel_dims:?}"
            )));
        }
        if mel.dtype() != DTYPE {
            return Err(Error::Other(format!(
                "encoder expects F16 mel, got {:?}",
                mel.dtype()
            )));
        }
        let memory_dims = memory.shape().dims().to_vec();
        if memory_dims != [1, ENC_FRAMES, EMBED] || memory.dtype() != DTYPE {
            return Err(Error::Other(format!(
                "encoder output must be [1, {ENC_FRAMES}, {EMBED}] {DTYPE:?}, got {memory_dims:?} {:?}",
                memory.dtype()
            )));
        }

        let fuse = ops::fuse_boundary_ln();
        if fuse {
            self.stem_conv_into_ws(ctx, weights, mel, space)?;
            let positions = weights.get(ctx, "encoder.positions")?;
            let ln1_w = weights.get(ctx, "encoder.layers.0.ln1.w")?;
            let ln1_b = weights.get(ctx, "encoder.layers.0.ln1.b")?;
            let conv2b = space.conv2b.reshape(Shape::new(vec![ENC_FRAMES, EMBED]))?;
            let pos_head = positions.reshape(Shape::new(vec![ENC_FRAMES, EMBED]))?;
            let mut stem_hidden = memory.reshape(Shape::new(vec![ENC_FRAMES, EMBED]))?;
            whisper_add_layer_norm(
                ctx,
                &conv2b,
                &pos_head,
                &ln1_w,
                &ln1_b,
                &mut stem_hidden,
                &mut space.ln,
                ENC_FRAMES,
                EMBED,
                LN_EPS,
            )?;
        } else {
            self.stem_into_ws(ctx, weights, mel, space, memory)?;
        }

        let mut hidden = memory.reshape(Shape::new(vec![ENC_FRAMES, EMBED]))?;
        for layer in 0..self.num_layers {
            let next = if layer % 2 == 0 {
                space.hid_a.clone()
            } else {
                space.hid_b.clone()
            };
            let tail = if !fuse {
                LayerTail::Split
            } else if layer + 1 < self.num_layers {
                LayerTail::FusedNext {
                    ln_w: weights.get(ctx, &format!("encoder.layers.{}.ln1.w", layer + 1))?,
                    ln_b: weights.get(ctx, &format!("encoder.layers.{}.ln1.b", layer + 1))?,
                }
            } else {
                LayerTail::FusedFinal {
                    ln_w: weights.get(ctx, "encoder.final_ln.w")?,
                    ln_b: weights.get(ctx, "encoder.final_ln.b")?,
                    out: memory.reshape(Shape::new(vec![ENC_FRAMES, EMBED]))?,
                }
            };
            self.layer_ws(ctx, weights, layer, &hidden, space, &next, fuse, tail)?;
            hidden = next.reshape(Shape::new(vec![ENC_FRAMES, EMBED]))?;
        }

        if !fuse {
            let final_w = weights.get(ctx, "encoder.final_ln.w")?;
            let final_b = weights.get(ctx, "encoder.final_ln.b")?;
            let mut flat_out = memory.reshape(Shape::new(vec![ENC_FRAMES, EMBED]))?;
            ops::layer_norm_into(ctx, &hidden, &final_w, &final_b, LN_EPS, &mut flat_out)?;
        }
        Ok(memory.clone())
    }

    /// Conv stem + sinusoidal positions over a caller-owned [`EncoderSpace`].
    pub(crate) fn stem_into_ws(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        mel: &Tensor,
        space: &mut EncoderSpace,
        out: &mut Tensor,
    ) -> Result<()> {
        self.stem_conv_into_ws(ctx, weights, mel, space)?;
        let positions = weights.get(ctx, "encoder.positions")?;
        add_positions_into(ctx, &space.conv2b, &positions, out)
    }

    /// Conv stem only: GELU(conv2) lands in `space.conv2b`.
    pub(crate) fn stem_conv_into_ws(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        mel: &Tensor,
        space: &mut EncoderSpace,
    ) -> Result<()> {
        let conv1_w = weights.get(ctx, "encoder.conv1.w")?;
        let conv1_b = weights.get(ctx, "encoder.conv1.b")?;
        ops::conv1d_into(ctx, mel, &conv1_w, Some(&conv1_b), 1, 1, &mut space.conv1)?;
        ops::gelu_into(ctx, &space.conv1, &mut space.conv1b)?;
        let conv2_w = weights.get(ctx, "encoder.conv2.w")?;
        let conv2_b = weights.get(ctx, "encoder.conv2.b")?;
        ops::conv1d_into(
            ctx,
            &space.conv1b,
            &conv2_w,
            Some(&conv2_b),
            2,
            1,
            &mut space.conv2,
        )?;
        ops::gelu_into(ctx, &space.conv2, &mut space.conv2b)
    }

    /// One pre-norm layer over rank-2 `[tokens, embed]`, writing `out`
    /// (a caller-owned buffer distinct from `input`). With `normed_input`,
    /// `space.ln` already holds LN1(input) from the previous fused boundary.
    pub(crate) fn layer_ws(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        layer: usize,
        input: &Tensor,
        space: &mut EncoderSpace,
        out: &Tensor,
        normed_input: bool,
        tail: LayerTail,
    ) -> Result<()> {
        let p = format!("encoder.layers.{layer}");
        let dims = input.shape().dims().to_vec();
        let (tokens, embed) = (dims[0], dims[1]);
        let batch = 1usize;

        // --- Self-attention block ---
        if !normed_input {
            let ln1_w = weights.get(ctx, &format!("{p}.ln1.w"))?;
            let ln1_b = weights.get(ctx, &format!("{p}.ln1.b"))?;
            ops::layer_norm_into(ctx, input, &ln1_w, &ln1_b, LN_EPS, &mut space.ln)?;
        }

        let qkv_w = weights.get(ctx, &format!("{p}.qkv.w"))?;
        let qkv_b = weights.get(ctx, &format!("{p}.qkv.b"))?;
        ops::gemm_into(ctx, &space.ln, &qkv_w, Some(&qkv_b), &mut space.qkv)?;

        if ops::packed_attn() {
            let qkv_rows = space
                .qkv
                .reshape(Shape::new(vec![batch, tokens, 3, HEADS, HEAD_DIM]))?;
            apxinf_cuda_new::ops::attention(
                ctx,
                AttentionArgs {
                    scale: Q_SCALE,
                    ..AttentionArgs::from_packed_qkv(&qkv_rows, &mut space.attn)
                },
            )
            .map_err(|e| Error::Other(format!("encoder layer {layer} attention: {e}")))?;
        } else {
            if ops::fuse_qkv() {
                whisper_qkv_split_scale_into(
                    ctx,
                    &space.qkv,
                    batch,
                    tokens,
                    HEADS,
                    HEAD_DIM,
                    Q_SCALE,
                    &mut space.q,
                    &mut space.k,
                    &mut space.v,
                )?;
            } else {
                whisper_qkv_split_into(
                    ctx,
                    &space.qkv,
                    batch,
                    tokens,
                    HEADS,
                    HEAD_DIM,
                    &mut space.q,
                    &mut space.k,
                    &mut space.v,
                )?;
                whisper_scale(ctx, &mut space.q, Q_SCALE)?;
            }

            apxinf_cuda_new::ops::attention(
                ctx,
                AttentionArgs {
                    mask: AttentionMask::None,
                    scale: 1.0,
                    ..AttentionArgs::new(&space.q, &space.k, &space.v, &mut space.attn)
                },
            )
            .map_err(|e| Error::Other(format!("encoder layer {layer} attention: {e}")))?;
        }
        let attn_flat = space
            .attn
            .reshape(Shape::new(vec![batch * tokens, embed]))?;

        let o_w = weights.get(ctx, &format!("{p}.o.w"))?;
        let o_b = weights.get(ctx, &format!("{p}.o.b"))?;
        ops::gemm_into(ctx, &attn_flat, &o_w, Some(&o_b), &mut space.proj)?;

        // --- FFN block ---
        let ln2_w = weights.get(ctx, &format!("{p}.ln2.w"))?;
        let ln2_b = weights.get(ctx, &format!("{p}.ln2.b"))?;
        if ops::fuse_add_ln() {
            whisper_add_layer_norm(
                ctx,
                input,
                &space.proj,
                &ln2_w,
                &ln2_b,
                &mut space.res,
                &mut space.ln,
                tokens,
                embed,
                LN_EPS,
            )?;
        } else {
            whisper_add(ctx, input, &space.proj, &mut space.res)?;
            ops::layer_norm_into(ctx, &space.res, &ln2_w, &ln2_b, LN_EPS, &mut space.ln)?;
        }

        let fc1_w = weights.get(ctx, &format!("{p}.fc1.w"))?;
        let fc1_b = weights.get(ctx, &format!("{p}.fc1.b"))?;
        if ops::fuse_gelu() {
            ops::gemm_bias_gelu_into(ctx, &space.ln, &fc1_w, &fc1_b, &mut space.gelu)?;
        } else {
            ops::gemm_into(ctx, &space.ln, &fc1_w, Some(&fc1_b), &mut space.fc_in)?;
            ops::gelu_into(ctx, &space.fc_in, &mut space.gelu)?;
        }
        let fc2_w = weights.get(ctx, &format!("{p}.fc2.w"))?;
        let fc2_b = weights.get(ctx, &format!("{p}.fc2.b"))?;
        ops::gemm_into(ctx, &space.gelu, &fc2_w, Some(&fc2_b), &mut space.ffn)?;

        let mut out = out.clone();
        match tail {
            LayerTail::Split => whisper_add(ctx, &space.res, &space.ffn, &mut out),
            LayerTail::FusedNext { ln_w, ln_b } => whisper_add_layer_norm(
                ctx,
                &space.res,
                &space.ffn,
                &ln_w,
                &ln_b,
                &mut out,
                &mut space.ln,
                tokens,
                embed,
                LN_EPS,
            ),
            LayerTail::FusedFinal {
                ln_w,
                ln_b,
                out: dst,
            } => {
                let mut dst = dst;
                whisper_add_layer_norm(
                    ctx, &space.res, &space.ffn, &ln_w, &ln_b, &mut out, &mut dst, tokens, embed,
                    LN_EPS,
                )
            }
        }
    }
}

/// Where a layer's residual add lands: alone into `out`, fused with the next
/// layer's LN1 into `out` + `space.ln`, or fused with the final LayerNorm into
/// `out` (hidden scratch) + `dst` (normalized).
pub(crate) enum LayerTail {
    Split,
    FusedNext {
        ln_w: Tensor,
        ln_b: Tensor,
    },
    FusedFinal {
        ln_w: Tensor,
        ln_b: Tensor,
        out: Tensor,
    },
}

fn add_clamped(ctx: &Context, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let dims = a.shape().dims().to_vec();
    let mut out = ops::alloc(ctx, &dims)?;
    whisper_add(ctx, a, b, &mut out)?;
    Ok(out)
}

fn add_positions_into(
    ctx: &Context,
    x: &Tensor,
    positions: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    // positions [1500, 1280] (max_source_positions = 1500), broadcast over
    // batch 1.
    let x_dims = x.shape().dims().to_vec();
    let pos_dims = positions.shape().dims().to_vec();
    if pos_dims.len() != 2 || pos_dims[0] != x_dims[1] || pos_dims[1] != x_dims[2] {
        return Err(Error::Other(format!(
            "positions {pos_dims:?} incompatible with input {x_dims:?}"
        )));
    }
    let (tokens, embed) = (x_dims[1], x_dims[2]);
    let pos_head = positions.reshape(apxinf_core::Shape::new(vec![1, tokens, embed]))?;
    ops::add_into(ctx, x, &pos_head, out)
}
