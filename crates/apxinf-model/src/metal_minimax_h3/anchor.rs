use crate::FrameConditionedVideo;
use apxinf_core::{Error, Result};
use apxinf_mlx::fusions::{RampBlend, SpatialGroupNormSilu};
use apxinf_mlx::{load_safetensors, Array, Compiled, MlxDType, Stream};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

const TILE: usize = 256;
const STEP: usize = 192;
const RATIO: usize = 16;

#[derive(Deserialize)]
struct LatentConfig {
    latents_mean: [f32; 24],
    latents_std: [f32; 24],
    vae_tile_size: usize,
    vae_tile_overlap_min: usize,
}

struct Parameters(HashMap<String, Array>);

impl Parameters {
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Array> {
        let array = self
            .0
            .remove(name)
            .ok_or_else(|| Error::Other(format!("missing {name}")))?;
        if array.shape() != shape || array.dtype() != MlxDType::F32 {
            return Err(Error::Other(format!("expected F32 {shape:?} for {name}")));
        }
        Ok(array)
    }

    fn conv(
        &mut self,
        name: &str,
        input: usize,
        output: usize,
        kernel: usize,
        stride: usize,
    ) -> Result<Conv> {
        let weights = self.take(
            &format!("{name}.weight"),
            &[output, input, kernel, kernel, kernel],
        )?;
        Ok(Conv {
            filter: weights,
            bias: self.take(&format!("{name}.bias"), &[output])?,
            stride,
        })
    }

    fn norm(&mut self, name: &str, channels: usize) -> Result<Norm> {
        Ok(Norm {
            weight: self.take(&format!("{name}.weight"), &[channels])?,
            bias: self.take(&format!("{name}.bias"), &[channels])?,
        })
    }
}

struct Conv {
    filter: Array,
    bias: Array,
    stride: usize,
}

impl Conv {
    fn apply(&self, input: &Array) -> Result<Array> {
        let mut source = input.clone();
        let kernel = self.filter.shape()[2];
        if kernel == 3 {
            for axis in [1, 2] {
                let size = source.shape()[axis];
                let tail = source.slice_axis(axis, size - 2, size - 1)?;
                source = if self.stride == 1 {
                    Array::concat(&[&source.slice_axis(axis, 1, 2)?, &source, &tail], axis)?
                } else {
                    Array::concat(&[&source, &tail], axis)?
                };
            }
        }
        let [batch, height, width, channels] = *source.shape() else {
            return Err(Error::Contract("anchor convolution expects NHWC"));
        };
        let frame = source.reshape(&[batch, 1, height, width, channels])?;
        let volume = if kernel == 3 {
            frame.pad(&[0, 2, 0, 0, 0], &[0; 5])?
        } else {
            frame
        };
        let output = volume.conv3d_f32(&self.filter, &self.bias, [1, self.stride, self.stride])?;
        output.reshape(&[
            batch,
            output.shape()[2],
            output.shape()[3],
            output.shape()[4],
        ])
    }
}

struct Norm {
    weight: Array,
    bias: Array,
}

impl Norm {
    fn apply(&self, op: &SpatialGroupNormSilu, input: &Array) -> Result<Array> {
        op.call(input, &self.weight, &self.bias, 32)
    }
}

struct Residual {
    first: (Norm, Conv),
    second: (Norm, Conv),
    shortcut: Option<Conv>,
}

struct Level {
    blocks: Vec<Residual>,
    downsample: Option<Conv>,
}

struct TileEncoder {
    normalize: SpatialGroupNormSilu,
    scale: Array,
    mean: Array,
    deviation: Array,
    input: Conv,
    levels: Vec<Level>,
    output_norm: Norm,
    output: Conv,
    quant: Conv,
    latent_mean: Array,
    latent_std: Array,
}

impl TileEncoder {
    fn load(stream: &Stream, partition: &Path) -> Result<Self> {
        let root = partition.join("video_vae");
        let config =
            std::fs::read(root.join("config.json")).map_err(|err| Error::Other(err.to_string()))?;
        let config: LatentConfig =
            serde_json::from_slice(&config).map_err(|err| Error::Other(err.to_string()))?;
        if config.vae_tile_size != TILE
            || config.vae_tile_overlap_min != TILE - STEP
            || config
                .latents_std
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.)
        {
            return Err(Error::Contract(
                "unsupported video VAE tiling or normalization",
            ));
        }
        let mut params = Parameters(load_safetensors(
            stream,
            &[root.join("source/model.safetensors")],
            |key| key.starts_with("encoder.") || key.starts_with("quant_conv."),
        )?);
        let mut levels = Vec::new();
        let mut previous = 128;
        for (level, channels) in [128, 256, 256, 512, 512, 1024].into_iter().enumerate() {
            let mut blocks = Vec::new();
            for block in 0..2 {
                let prefix = format!("encoder.down.{level}.block.{block}");
                blocks.push(Residual {
                    first: (
                        params.norm(&format!("{prefix}.norm1"), previous)?,
                        params.conv(&format!("{prefix}.conv1"), previous, channels, 3, 1)?,
                    ),
                    second: (
                        params.norm(&format!("{prefix}.norm2"), channels)?,
                        params.conv(&format!("{prefix}.conv2"), channels, channels, 3, 1)?,
                    ),
                    shortcut: (previous != channels)
                        .then(|| {
                            params.conv(&format!("{prefix}.nin_shortcut"), previous, channels, 1, 1)
                        })
                        .transpose()?,
                });
                previous = channels;
            }
            let downsample = (level < 4)
                .then(|| {
                    params.conv(
                        &format!("encoder.down.{level}.downsample.conv"),
                        channels,
                        channels,
                        3,
                        2,
                    )
                })
                .transpose()?;
            levels.push(Level { blocks, downsample });
        }
        Ok(Self {
            normalize: SpatialGroupNormSilu::new(stream)?,
            scale: Array::scalar(stream, 1. / 255., MlxDType::F32)?,
            mean: Array::from_f32(stream, &[3], &[0.485, 0.456, 0.406])?,
            deviation: Array::from_f32(stream, &[3], &[0.229, 0.224, 0.225])?,
            input: params.conv("encoder.conv_in", 3, 128, 3, 1)?,
            levels,
            output_norm: params.norm("encoder.norm_out", 1024)?,
            output: params.conv("encoder.conv_out", 1024, 48, 3, 1)?,
            quant: params.conv("quant_conv", 48, 48, 1, 1)?,
            latent_mean: Array::from_f32(stream, &[24], &config.latents_mean)?,
            latent_std: Array::from_f32(stream, &[24], &config.latents_std)?,
        })
    }

    fn encode(&self, rgb: &Array) -> Result<Array> {
        let normalized = rgb
            .mul(&self.scale)?
            .sub(&self.mean)?
            .div(&self.deviation)?;
        let mut hidden = self.input.apply(&normalized)?;
        for level in &self.levels {
            for block in &level.blocks {
                let mut branch = hidden.clone();
                for (norm, conv) in [&block.first, &block.second] {
                    branch = conv.apply(&norm.apply(&self.normalize, &branch)?)?;
                }
                let skip = match &block.shortcut {
                    Some(conv) => conv.apply(&hidden)?,
                    None => hidden,
                };
                hidden = skip.add(&branch)?;
            }
            if let Some(conv) = &level.downsample {
                hidden = conv.apply(&hidden)?;
            }
        }
        let output = self
            .output
            .apply(&self.output_norm.apply(&self.normalize, &hidden)?)?;
        self.quant
            .apply(&output)?
            .slice_axis(3, 0, 24)?
            .sub(&self.latent_mean)?
            .div(&self.latent_std)
    }
}

#[derive(Debug, PartialEq)]
struct Tile {
    start: usize,
    overlap: usize,
    keep: usize,
}

fn tiles(extent: usize) -> Result<Vec<Tile>> {
    if !(TILE..=1920).contains(&extent) || extent % 32 != 0 {
        return Err(Error::Contract(
            "anchor extent must be 256..1920 and divisible by 32",
        ));
    }
    let steps = (extent - TILE).div_ceil(STEP);
    let extra = (TILE + steps * STEP - extent) / RATIO;
    let mut start = 0;
    let mut overlap = 0;
    let mut tiles = Vec::with_capacity(steps + 1);
    for index in 0..=steps {
        let keep = if index == steps {
            TILE / RATIO
        } else {
            STEP / RATIO - extra / steps - usize::from(index < extra % steps)
        };
        tiles.push(Tile {
            start,
            overlap,
            keep,
        });
        start += keep * RATIO;
        overlap = TILE / RATIO - keep;
    }
    Ok(tiles)
}

fn blend(
    op: &RampBlend,
    current: &Array,
    neighbor: &Array,
    axis: usize,
    ramp: &Array,
) -> Result<Array> {
    let size = TILE / RATIO;
    let overlap = ramp.shape()[0];
    let earlier = neighbor.slice_axis(axis, size - overlap, size)?;
    let later = current.slice_axis(axis, 0, overlap)?;
    Array::concat(
        &[
            &op.call(&earlier, &later, ramp, axis)?,
            &current.slice_axis(axis, overlap, size)?,
        ],
        axis,
    )
}

pub struct AnchorEncoder {
    stream: Stream,
    blend: RampBlend,
    ramps: Vec<Array>,
    encoder: Rc<TileEncoder>,
    compiled: Option<Compiled>,
}

impl AnchorEncoder {
    pub fn load(stream: &Stream, partition: &Path) -> Result<Self> {
        let ramps = (1..TILE / RATIO)
            .map(|width| {
                let weights: Vec<_> = (0..width)
                    .map(|index| index as f32 / width as f32)
                    .collect();
                Array::from_f32(stream, &[width], &weights)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            stream: stream.clone(),
            blend: RampBlend::new(stream)?,
            ramps,
            encoder: Rc::new(TileEncoder::load(stream, partition)?),
            compiled: None,
        })
    }

    pub fn prepare(&mut self) -> Result<()> {
        let encoder = self.encoder.clone();
        let compiled = Compiled::new(&self.stream, 1, move |inputs| {
            Ok(vec![encoder.encode(&inputs[0])?])
        })?;
        compiled.prepare(&[Array::zeros(
            &self.stream,
            &[1, TILE, TILE, 3],
            MlxDType::F32,
        )?])?;
        self.compiled = Some(compiled);
        Ok(())
    }

    pub fn encode(&self, request: &FrameConditionedVideo<'_>) -> Result<Vec<Array>> {
        let canvas = request.request();
        let vertical = tiles(canvas.height)?;
        let horizontal = tiles(canvas.width)?;
        std::iter::once(request.first_rgb())
            .chain(request.last_rgb())
            .map(|rgb| {
                let pixels: Vec<_> = rgb.iter().map(|&value| f32::from(value)).collect();
                let input =
                    Array::from_f32(&self.stream, &[1, canvas.height, canvas.width, 3], &pixels)?;
                self.stitch(&input, &vertical, &horizontal)
            })
            .collect()
    }

    fn stitch(&self, input: &Array, vertical: &[Tile], horizontal: &[Tile]) -> Result<Array> {
        let mut above = Vec::<Array>::new();
        let mut rows = Vec::new();
        for row in vertical {
            let mut originals = Vec::new();
            let mut pieces = Vec::new();
            for (index, column) in horizontal.iter().enumerate() {
                let patch = input
                    .slice(
                        &[0, row.start, column.start, 0],
                        &[1, row.start + TILE, column.start + TILE, 3],
                    )?
                    .contiguous()?;
                let encoded = match &self.compiled {
                    Some(compiled) => compiled.call(&[patch])?.remove(0),
                    None => self.encoder.encode(&patch)?,
                };
                encoded.eval()?;
                let mut blended = encoded.clone();
                if row.overlap > 0 {
                    blended = blend(
                        &self.blend,
                        &blended,
                        &above[index],
                        1,
                        &self.ramps[row.overlap - 1],
                    )?;
                }
                if column.overlap > 0 {
                    blended = blend(
                        &self.blend,
                        &blended,
                        &originals[index - 1],
                        2,
                        &self.ramps[column.overlap - 1],
                    )?;
                }
                pieces.push(blended.slice(&[0; 4], &[1, row.keep, column.keep, 24])?);
                originals.push(encoded);
            }
            above = originals;
            rows.push(Array::concat(&pieces.iter().collect::<Vec<_>>(), 2)?);
        }
        let latent = Array::concat(&rows.iter().collect::<Vec<_>>(), 1)?;
        let height = latent.shape()[1] / 2;
        let width = latent.shape()[2] / 2;
        latent
            .reshape(&[height, 2, width, 2, 24])?
            .transpose(&[0, 2, 4, 1, 3])?
            .reshape(&[height * width, 96])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covers_canvas_and_distributes_extra_overlap() -> Result<()> {
        assert_eq!(
            tiles(896)?
                .iter()
                .map(|tile| tile.start)
                .collect::<Vec<_>>(),
            [0, 160, 320, 480, 640]
        );
        for extent in (256..=1920).step_by(32) {
            let axis = tiles(extent)?;
            assert_eq!(axis.last().unwrap().start + TILE, extent);
            assert_eq!(
                axis.iter().map(|tile| tile.keep * RATIO).sum::<usize>(),
                extent
            );
            for pair in axis.windows(2) {
                assert_eq!(
                    pair[0].start + TILE,
                    pair[1].start + pair[1].overlap * RATIO
                );
                assert!(pair[1].overlap >= 4);
            }
        }
        assert!(tiles(255).is_err());
        assert!(tiles(300).is_err());
        Ok(())
    }
}
