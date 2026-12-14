use apxinf_core::{Error, Result};
use apxinf_mlx::fusions::{AliasFreeSnake, ChannelAffine, ScaledAddF32, WeightNorm};
use apxinf_mlx::{load_safetensors, Array, Compiled, MlxDType, Stream};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

#[derive(Deserialize)]
struct Config {
    sample_rate: usize,
    latent_channels: usize,
    output_channel: usize,
    latents_mean: [f32; 32],
    latents_std: [f32; 32],
}

struct Conv {
    weight: Array,
    bias: Option<Array>,
    stride: usize,
    padding: usize,
    dilation: usize,
}

impl Conv {
    fn apply(&self, input: &Array) -> Result<Array> {
        input.mps_conv1d_f32(
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.stride > 1,
        )
    }
}

struct Activation {
    alpha: Array,
    beta: Array,
}

struct Residual {
    first: (Activation, Conv),
    second: (Activation, Conv),
}

struct Stage {
    upsample: Conv,
    branches: Vec<Vec<Residual>>,
}

struct Parameters {
    tensors: HashMap<String, Array>,
    normalize: WeightNorm,
}

impl Parameters {
    fn take(&mut self, key: &str, shape: &[usize]) -> Result<Array> {
        let tensor = self
            .tensors
            .remove(key)
            .ok_or_else(|| Error::Other(format!("missing {key}")))?;
        if tensor.shape() != shape || tensor.dtype() != MlxDType::F32 {
            return Err(Error::Other(format!("expected F32 {shape:?} for {key}")));
        }
        Ok(tensor)
    }

    fn conv(
        &mut self,
        prefix: &str,
        inputs: usize,
        outputs: usize,
        kernel: usize,
        stride: usize,
        dilation: usize,
    ) -> Result<Conv> {
        let (outer, inner) = if stride > 1 {
            (inputs, outputs)
        } else {
            (outputs, inputs)
        };
        let vector = self.take(&format!("{prefix}.weight_v"), &[outer, inner, kernel])?;
        let magnitude = self.take(&format!("{prefix}.weight_g"), &[outer, 1, 1])?;
        let weight = self.normalize.call(&vector, &magnitude)?;
        let bias = if prefix == "decoder.conv_post" {
            None
        } else {
            Some(self.take(&format!("{prefix}.bias"), &[outputs])?)
        };
        Ok(Conv {
            weight,
            bias,
            stride,
            padding: dilation * (kernel - stride) / 2,
            dilation,
        })
    }

    fn activation(&mut self, prefix: &str, channels: usize) -> Result<Activation> {
        Ok(Activation {
            alpha: self.take(&format!("{prefix}.act.alpha"), &[channels])?,
            beta: self.take(&format!("{prefix}.act.beta"), &[channels])?,
        })
    }

    fn stage(&mut self, stage: usize, stride: usize, kernel: usize) -> Result<Stage> {
        let channels = 512 >> stage;
        let upsample = self.conv(
            &format!("decoder.ups.{stage}.0"),
            channels * 2,
            channels,
            kernel,
            stride,
            1,
        )?;
        let mut branches = Vec::with_capacity(3);
        for (branch, size) in [3, 7, 11].into_iter().enumerate() {
            let prefix = format!("decoder.resblocks.{}", stage * 3 + branch);
            let mut pairs = Vec::with_capacity(3);
            for (pair, dilation) in [1, 3, 5].into_iter().enumerate() {
                pairs.push(Residual {
                    first: (
                        self.activation(&format!("{prefix}.activations.{}", pair * 2), channels)?,
                        self.conv(
                            &format!("{prefix}.convs1.{pair}"),
                            channels,
                            channels,
                            size,
                            1,
                            dilation,
                        )?,
                    ),
                    second: (
                        self.activation(
                            &format!("{prefix}.activations.{}", pair * 2 + 1),
                            channels,
                        )?,
                        self.conv(
                            &format!("{prefix}.convs2.{pair}"),
                            channels,
                            channels,
                            size,
                            1,
                            1,
                        )?,
                    ),
                });
            }
            branches.push(pairs);
        }
        Ok(Stage { upsample, branches })
    }
}

struct Decoder {
    affine: ChannelAffine,
    mean: Array,
    deviation: Array,
    projection: Conv,
    pre: Conv,
    stages: Vec<Stage>,
    snake: AliasFreeSnake,
    filters: [Array; 2],
    scaled: ScaledAddF32,
    thirds: Array,
    activation: Activation,
    post: Conv,
    low: Array,
    high: Array,
}

impl Decoder {
    fn load(stream: &Stream, partition: &Path) -> Result<Self> {
        let root = partition.join("audio_vae");
        let raw =
            std::fs::read(root.join("config.json")).map_err(|err| Error::Other(err.to_string()))?;
        let config: Config =
            serde_json::from_slice(&raw).map_err(|err| Error::Other(err.to_string()))?;
        if config.sample_rate != 32000
            || config.output_channel != 2
            || config.latent_channels != 32
            || config
                .latents_std
                .iter()
                .any(|std| !std.is_finite() || *std <= 0.)
        {
            return Err(Error::Contract(
                "unsupported MiniMax-H3 audio geometry or normalization",
            ));
        }
        let mut params = Parameters {
            tensors: load_safetensors(stream, &[root.join("model.safetensors")], |key| {
                key.starts_with("dec_in_proj.") || key.starts_with("decoder.")
            })?,
            normalize: WeightNorm::new(stream)?,
        };
        let projection = Conv {
            weight: params.take("dec_in_proj.weight", &[2048, 32, 1])?,
            bias: Some(params.take("dec_in_proj.bias", &[2048])?),
            stride: 1,
            padding: 0,
            dilation: 1,
        };
        let pre = params.conv("decoder.conv_pre", 2048, 1024, 7, 1, 1)?;
        let mut stages = Vec::with_capacity(7);
        for index in 0..7 {
            let (rate, size) = if index < 2 { (5, 9) } else { (2, 4) };
            let stage = params.stage(index, rate, size)?;
            let mut normalized = vec![stage.upsample.weight.clone()];
            for pair in stage.branches.iter().flatten() {
                normalized.extend([pair.first.1.weight.clone(), pair.second.1.weight.clone()]);
            }
            stream.eval(&normalized)?;
            stages.push(stage);
        }
        let post = params.conv("decoder.conv_post", 8, 1, 7, 1, 1)?;
        stream.eval(&[pre.weight.clone(), post.weight.clone()])?;
        Ok(Self {
            affine: ChannelAffine::new(stream)?,
            mean: Array::from_f32(stream, &[32], &config.latents_mean)?,
            deviation: Array::from_f32(stream, &[32], &config.latents_std)?,
            projection,
            pre,
            stages,
            snake: AliasFreeSnake::new(stream)?,
            filters: [
                params.take("decoder.activation_post.upsample.filter", &[1, 1, 12])?,
                params.take(
                    "decoder.activation_post.downsample.lowpass.filter",
                    &[1, 1, 12],
                )?,
            ],
            scaled: ScaledAddF32::new(stream)?,
            thirds: Array::from_f32(stream, &[2], &[1. / 3., 1. / 3.])?,
            activation: params.activation("decoder.activation_post", 8)?,
            post,
            low: Array::scalar(stream, -1., MlxDType::F32)?,
            high: Array::scalar(stream, 1., MlxDType::F32)?,
        })
    }

    fn activate(&self, input: &Array, params: &Activation) -> Result<Array> {
        self.snake.call(
            input,
            &params.alpha,
            &params.beta,
            &self.filters[0],
            &self.filters[1],
        )
    }

    fn input(&self, latent: &Array) -> Result<Array> {
        let rows = latent.transpose(&[1, 2, 0])?;
        let input = self.affine.call(&rows, &self.deviation, &self.mean)?;
        self.pre.apply(&self.projection.apply(&input)?)
    }

    fn stage(&self, input: &Array, stage: &Stage) -> Result<Array> {
        let expanded = stage.upsample.apply(input)?;
        let mut results = Vec::with_capacity(3);
        for branch in &stage.branches {
            let mut residual = expanded.clone();
            for pair in branch {
                let first = pair
                    .first
                    .1
                    .apply(&self.activate(&residual, &pair.first.0)?)?;
                let second = pair
                    .second
                    .1
                    .apply(&self.activate(&first, &pair.second.0)?)?;
                residual = residual.add(&second)?;
            }
            results.push(residual);
        }
        let sum = results[0].add(&results[1])?;
        self.scaled.call(&results[2], &sum, &self.thirds)
    }

    fn forward(&self, latent: &Array) -> Result<Array> {
        let mut hidden = self.input(latent)?;
        for stage in &self.stages {
            hidden = self.stage(&hidden, stage)?;
        }
        let pcm = self
            .post
            .apply(&self.activate(&hidden, &self.activation)?)?
            .clip(&self.low, &self.high)?;
        pcm.reshape(&[2, latent.shape()[2] * 800])?
            .transpose(&[1, 0])?
            .contiguous()
    }
}

pub struct AudioDecoder {
    stream: Stream,
    network: Rc<Decoder>,
    prepared: Option<(usize, Compiled)>,
}

impl AudioDecoder {
    pub fn load(stream: &Stream, partition: &Path) -> Result<Self> {
        Ok(Self {
            stream: stream.clone(),
            network: Rc::new(Decoder::load(stream, partition)?),
            prepared: None,
        })
    }

    pub fn decode(&mut self, latent: &Array) -> Result<Array> {
        let [32, 2, length] = *latent.shape() else {
            return Err(Error::Contract(
                "MiniMax-H3 audio latent must be [32,2,time]",
            ));
        };
        if !(1..=603).contains(&length) || latent.dtype() != MlxDType::F32 {
            return Err(Error::Contract(
                "invalid MiniMax-H3 audio length or precision",
            ));
        }
        let inputs = std::slice::from_ref(latent);
        if let Some((size, compiled)) = &self.prepared {
            if length == *size {
                return Ok(compiled.call(inputs)?.remove(0));
            }
        }
        let network = self.network.clone();
        let compiled = Compiled::new(&self.stream, 1, move |args| {
            Ok(vec![network.forward(&args[0])?])
        })?;
        let pcm = compiled.prepare(inputs)?.remove(0);
        self.prepared = Some((length, compiled));
        Ok(pcm)
    }
}
