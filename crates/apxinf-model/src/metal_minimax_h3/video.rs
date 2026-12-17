use apxinf_core::{Error, Result};
use apxinf_mlx::fusions::{
    ChannelAffine, ChannelResidual, GroupedRotaryF32, OrderedNormF32, PackedUnorm8, RampBlend,
    SerialLinearF32, SwiGluF32,
};
use apxinf_mlx::{load_safetensors, Array, Compiled, MlxDType, Stream};
use serde::Deserialize;
use std::path::Path;
use std::rc::Rc;

const CHANNELS: usize = 24;
const HIDDEN: usize = 2048;
const PATCH: usize = 16;
const COMPONENTS: usize = 3 * 4 * PATCH * PATCH;
const DEPTH: usize = 7;
const FRAMES: usize = 22;

#[derive(Deserialize)]
struct Config {
    latents_mean: [f32; CHANNELS],
    latents_std: [f32; CHANNELS],
    latent_channels: usize,
}

struct Axis {
    tile: usize,
    starts: Vec<usize>,
    ramps: Vec<Array>,
}

fn count(extent: usize, tile: usize) -> usize {
    1 + extent.saturating_sub(tile).div_ceil(tile - 64)
}

fn ramp(stream: &Stream, width: usize) -> Result<Array> {
    let values: Vec<_> = (0..width)
        .map(|index| index as f32 / width as f32)
        .collect();
    Array::from_f32(stream, &[width], &values)
}

impl Axis {
    fn new(stream: &Stream, extent: usize, tile: usize) -> Result<Self> {
        let steps = count(extent, tile) - 1;
        let extra = (tile + steps * (tile - 64) - extent) / PATCH;
        let mut starts = vec![0];
        let mut ramps = Vec::with_capacity(steps);
        for index in 0..steps {
            let overlap = 64 + (extra / steps + usize::from(index < extra % steps)) * PATCH;
            starts.push(starts[index] + tile - overlap);
            ramps.push(ramp(stream, overlap)?);
        }
        Ok(Self {
            tile: tile.min(extent),
            starts,
            ramps,
        })
    }

    fn keep(&self, index: usize) -> usize {
        self.tile - self.ramps.get(index).map_or(0, |array| array.shape()[0])
    }
}

fn join(
    op: &RampBlend,
    current: &Array,
    previous: &Array,
    axis: usize,
    ramp: &Array,
) -> Result<Array> {
    let overlap = ramp.shape()[0];
    let size = previous.shape()[axis];
    let left = previous.slice_axis(axis, size - overlap, size)?;
    let right = current.slice_axis(axis, 0, overlap)?;
    let blended = op.call(&left, &right, ramp, axis)?;
    Array::concat(
        &[
            &blended,
            &current.slice_axis(axis, overlap, current.shape()[axis])?,
        ],
        axis,
    )
}

struct TilePlan {
    vertical: Axis,
    horizontal: Axis,
    temporal: Array,
    cosine: Array,
    sine: Array,
}

impl TilePlan {
    fn new(stream: &Stream, height: usize, width: usize) -> Result<Self> {
        let tile = (256..=320)
            .step_by(PATCH)
            .min_by_key(|&size| count(height, size) * count(width, size) * size * size)
            .ok_or(Error::Contract("no VAE tile size"))?;
        let vertical = Axis::new(stream, height, tile)?;
        let horizontal = Axis::new(stream, width, tile)?;
        let rows = vertical.tile / PATCH;
        let columns = horizontal.tile / PATCH;
        let length = DEPTH * rows * columns + 5;
        let mut cosines = vec![1.; length * 24];
        let mut sines = vec![0.; length * 24];
        let mut offset = 0;
        let frequencies: Vec<_> = (0..8)
            .map(|index| 1. / 100_f32.powf(index as f32 * 0.125))
            .collect();
        for time in 0..DEPTH {
            for row in 0..rows {
                for col in 0..columns {
                    for (index, extent) in [(time, DEPTH), (row, rows), (col, columns)] {
                        let coordinate = 2. * ((index as f32 + 0.5) / extent as f32) - 1.;
                        for frequency in &frequencies {
                            let angle = std::f32::consts::TAU * coordinate * frequency;
                            (sines[offset], cosines[offset]) = apxinf_mlx::sin_cos_f32(angle);
                            offset += 1;
                        }
                    }
                }
            }
        }
        Ok(Self {
            vertical,
            horizontal,
            temporal: ramp(stream, 5)?,
            cosine: Array::from_f32(stream, &[length, 24], &cosines)?,
            sine: Array::from_f32(stream, &[length, 24], &sines)?,
        })
    }
}

struct BlockOps {
    norm: OrderedNormF32,
    rotary: GroupedRotaryF32,
    residual: ChannelResidual,
    activation: SwiGluF32,
}

impl BlockOps {
    fn apply(&self, inputs: &[Array]) -> Result<Array> {
        let [hidden, cosines, sines, norm1, qkv_weight, qkv_bias, out_weight, out_bias, scale1, norm2, up_weight, up_bias, down_weight, down_bias, scale2] =
            inputs
        else {
            return Err(Error::Contract("incomplete video decoder block"));
        };
        let input = self.norm.call(hidden, norm1, None)?;
        let qkv = input.mps_linear_f32(qkv_weight, Some(qkv_bias))?;
        let [query, key, value] = self.rotary.call(&qkv, 32, cosines, sines)?;
        let context = query
            .mps_self_attention_f32(&key, &value)?
            .reshape(hidden.shape())?;
        let attention = context.mps_linear_f32(out_weight, Some(out_bias))?;
        let residual = self.residual.call(hidden, &attention, scale1)?;
        let post = self.norm.call(&residual, norm2, None)?;
        let pair = post.mps_linear_f32(up_weight, Some(up_bias))?;
        let branch = self
            .activation
            .call(&pair)?
            .mps_linear_f32(down_weight, Some(down_bias))?;
        self.residual.call(&residual, &branch, scale2)
    }
}

pub struct VideoDecoder {
    stream: Stream,
    ops: Rc<BlockOps>,
    projection: SerialLinearF32,
    affine: ChannelAffine,
    blend: RampBlend,
    pack: PackedUnorm8,
    mean: Array,
    deviation: Array,
    pixel_mean: Array,
    pixel_std: Array,
    zero: Array,
    one: Array,
    post: [Array; 2],
    embedding: [Array; 2],
    suffix: Array,
    blocks: Vec<Vec<Array>>,
    norm: [Array; 2],
    head: [Array; 2],
}

impl VideoDecoder {
    pub fn load(stream: &Stream, partition: &Path) -> Result<Self> {
        let directory = partition.join("video_vae");
        let raw = std::fs::read(directory.join("config.json"))
            .map_err(|err| Error::Other(err.to_string()))?;
        let config: Config =
            serde_json::from_slice(&raw).map_err(|err| Error::Other(err.to_string()))?;
        if config.latent_channels != CHANNELS
            || config
                .latents_std
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.)
        {
            return Err(Error::Contract("invalid video latent normalization"));
        }
        let mut params = load_safetensors(
            stream,
            &[directory.join("source/model.safetensors")],
            |name| name.starts_with("decoder.") || name.starts_with("post_quant_conv."),
        )?;
        let mut take = |name: &str, shape: &[usize]| -> Result<Array> {
            let value = params
                .remove(name)
                .ok_or_else(|| Error::Other(format!("missing {name}")))?;
            if value.shape() != shape || value.dtype() != MlxDType::F32 {
                return Err(Error::Other(format!("expected F32 {shape:?} for {name}")));
            }
            Ok(value)
        };
        let mut blocks = Vec::with_capacity(36);
        for index in 0..36 {
            let mut tensors = Vec::with_capacity(12);
            for (key, shape) in [
                ("norm1.weight", &[HIDDEN][..]),
                ("attn.to_qkv.weight", &[3 * HIDDEN, HIDDEN][..]),
                ("attn.to_qkv.bias", &[3 * HIDDEN][..]),
                ("attn.to_out.weight", &[HIDDEN, HIDDEN][..]),
                ("attn.to_out.bias", &[HIDDEN][..]),
                ("scale1", &[HIDDEN][..]),
                ("norm2.weight", &[HIDDEN][..]),
                ("ff.w1.weight", &[16384, HIDDEN][..]),
                ("ff.w1.bias", &[16384][..]),
                ("ff.w2.weight", &[HIDDEN, 8192][..]),
                ("ff.w2.bias", &[HIDDEN][..]),
                ("scale2", &[HIDDEN][..]),
            ] {
                tensors.push(take(
                    &format!("decoder.transformer_blocks.{index}.{key}"),
                    shape,
                )?);
            }
            blocks.push(tensors);
        }
        let registers = take("decoder.register_tokens", &[1, 4, HIDDEN])?.reshape(&[4, HIDDEN])?;
        let suffix = Array::concat(
            &[
                &registers,
                &Array::zeros(stream, &[1, HIDDEN], MlxDType::F32)?,
            ],
            0,
        )?;
        Ok(Self {
            stream: stream.clone(),
            ops: Rc::new(BlockOps {
                norm: OrderedNormF32::new(stream)?,
                rotary: GroupedRotaryF32::new(stream)?,
                residual: ChannelResidual::new(stream)?,
                activation: SwiGluF32::new(stream)?,
            }),
            projection: SerialLinearF32::new(stream)?,
            affine: ChannelAffine::new(stream)?,
            blend: RampBlend::new(stream)?,
            pack: PackedUnorm8::new(stream)?,
            mean: Array::from_f32(stream, &[CHANNELS], &config.latents_mean)?,
            deviation: Array::from_f32(stream, &[CHANNELS], &config.latents_std)?,
            pixel_mean: Array::from_f32(stream, &[3], &[0.485, 0.456, 0.406])?,
            pixel_std: Array::from_f32(stream, &[3], &[0.229, 0.224, 0.225])?,
            zero: Array::scalar(stream, 0., MlxDType::F32)?,
            one: Array::scalar(stream, 1., MlxDType::F32)?,
            post: [
                take("post_quant_conv.weight", &[CHANNELS, CHANNELS, 1, 1, 1])?
                    .reshape(&[CHANNELS, CHANNELS])?,
                take("post_quant_conv.bias", &[CHANNELS])?,
            ],
            embedding: [
                take("decoder.x_embedder.weight", &[HIDDEN, CHANNELS])?,
                take("decoder.x_embedder.bias", &[HIDDEN])?,
            ],
            suffix,
            blocks,
            norm: [
                take("decoder.norm_out.weight", &[HIDDEN])?,
                take("decoder.norm_out.bias", &[HIDDEN])?,
            ],
            head: [
                take("decoder.proj_out.weight", &[COMPONENTS, HIDDEN])?,
                take("decoder.proj_out.bias", &[COMPONENTS])?,
            ],
        })
    }

    fn tile(
        &self,
        input: &Array,
        plan: &TilePlan,
        prepared: &mut Option<Compiled>,
    ) -> Result<Array> {
        let height = plan.vertical.tile / PATCH;
        let width = plan.horizontal.tile / PATCH;
        let rows = DEPTH * height * width;
        let flattened = input.transpose(&[1, 2, 3, 0])?.reshape(&[rows, CHANNELS])?;
        let latent = self.affine.call(&flattened, &self.deviation, &self.mean)?;
        let post = self
            .projection
            .call(&latent, &self.post[0], &self.post[1])?;
        let embedded = self
            .projection
            .call(&post, &self.embedding[0], &self.embedding[1])?;
        let mut hidden = Array::concat(&[&embedded, &self.suffix], 0)?;
        for weights in &self.blocks {
            let mut inputs = Vec::with_capacity(15);
            inputs.extend([hidden, plan.cosine.clone(), plan.sine.clone()]);
            inputs.extend_from_slice(weights);
            hidden = if let Some(compiled) = prepared {
                compiled.call(&inputs)?.remove(0)
            } else {
                let ops = self.ops.clone();
                let compiled =
                    Compiled::new(&self.stream, 1, move |args| Ok(vec![ops.apply(args)?]))?;
                let output = compiled.prepare(&inputs)?.remove(0);
                *prepared = Some(compiled);
                output
            };
        }
        let normalized = self
            .ops
            .norm
            .call(&hidden, &self.norm[0], Some(&self.norm[1]))?;
        let pixels = normalized
            .mps_linear_f32(&self.head[0], Some(&self.head[1]))?
            .slice_axis(0, 0, rows)?
            .reshape(&[DEPTH, height, width, 3, 4, PATCH, PATCH])?
            .transpose(&[0, 4, 1, 5, 2, 6, 3])?
            .reshape(&[DEPTH * 4, height * PATCH, width * PATCH, 3])?;
        let frames = Array::concat(
            &[
                &pixels.slice_axis(0, 3, 20)?,
                &pixels.slice_axis(0, 23, 28)?,
            ],
            0,
        )?;
        self.affine
            .call(&frames, &self.pixel_std, &self.pixel_mean)?
            .clip(&self.zero, &self.one)
    }

    fn chunk(
        &self,
        latents: &Array,
        time: usize,
        plan: &TilePlan,
        prepared: &mut Option<Compiled>,
    ) -> Result<Array> {
        let mut above = Vec::<Array>::new();
        let mut rows = Vec::new();
        for (row, &top) in plan.vertical.starts.iter().enumerate() {
            let mut originals = Vec::new();
            let mut pieces = Vec::new();
            for (column, &left) in plan.horizontal.starts.iter().enumerate() {
                let input = latents.slice(
                    &[0, time, top / PATCH, left / PATCH],
                    &[
                        CHANNELS,
                        time + DEPTH,
                        (top + plan.vertical.tile) / PATCH,
                        (left + plan.horizontal.tile) / PATCH,
                    ],
                )?;
                let tile = self.tile(&input, plan, prepared)?;
                tile.eval()?;
                let mut mixed = tile.clone();
                if row > 0 {
                    mixed = join(
                        &self.blend,
                        &mixed,
                        &above[column],
                        1,
                        &plan.vertical.ramps[row - 1],
                    )?;
                }
                if column > 0 {
                    mixed = join(
                        &self.blend,
                        &mixed,
                        &originals[column - 1],
                        2,
                        &plan.horizontal.ramps[column - 1],
                    )?;
                }
                pieces.push(mixed.slice(
                    &[0; 4],
                    &[
                        FRAMES,
                        plan.vertical.keep(row),
                        plan.horizontal.keep(column),
                        3,
                    ],
                )?);
                originals.push(tile);
            }
            above = originals;
            rows.push(Array::concat(&pieces.iter().collect::<Vec<_>>(), 2)?);
        }
        Array::concat(&rows.iter().collect::<Vec<_>>(), 1)
    }

    pub fn decode(&self, latent: &Array) -> Result<Vec<u8>> {
        let [CHANNELS, time, height, width] = *latent.shape() else {
            return Err(Error::Contract("expected [24,T,H,W] video latent"));
        };
        if latent.dtype() != MlxDType::F32
            || !(2..=107).contains(&time)
            || (time - 2) % 5 != 0
            || height < 2
            || width < 2
            || height % 2 != 0
            || width % 2 != 0
            || height > 4032 / width
            || (time == 2 && (height > 16 || width > 16))
        {
            return Err(Error::Contract(
                "unsupported video latent geometry or dtype",
            ));
        }
        let plan = TilePlan::new(&self.stream, height * PATCH, width * PATCH)?;
        let chunks = (time - 2) / 5;
        let padded = if time == 2 {
            let last = latent.slice_axis(1, 1, 2)?.repeat(5, 1)?;
            Array::concat(&[latent, &last], 1)?
        } else {
            latent.clone()
        };
        let mut prepared = None;
        let mut bytes = Vec::with_capacity((chunks * 17 + 5) * height * width * PATCH * PATCH * 3);
        let mut tail = None;
        for chunk in 0..chunks.max(1) {
            let mut frames = self.chunk(&padded, chunk * 5, &plan, &mut prepared)?;
            if let Some(previous) = tail.take() {
                frames = join(&self.blend, &frames, &previous, 0, &plan.temporal)?;
            }
            let end = if chunks == 0 {
                5
            } else if chunk + 1 == chunks {
                22
            } else {
                17
            };
            if end == 17 {
                tail = Some(frames.slice_axis(0, 17, 22)?.contiguous()?);
            }
            let packed = self.pack.call(&frames.slice_axis(0, 0, end)?)?;
            bytes.extend_from_slice(&packed.to_bytes()?);
        }
        Ok(bytes)
    }
}
