use super::lora::Lora;
use super::schedule::DenoisingSchedule;
use apxinf_core::{Error, Result};
use apxinf_loader::safetensors::safetensors_files;
use apxinf_mlx::fusions::{PackedInt8Rows, RowInt8, SiluF32};
use apxinf_mlx::{load_safetensors, Array, MlxDType, Stream};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::rc::Rc;

pub(super) const HIDDEN: usize = 5376;
pub(super) const INNER: usize = 56 * 128;
pub(super) const FFN: usize = 14336;
pub(super) const BLOCKS: usize = 50;
const TIME_WIDTH: usize = 2688;

#[derive(Deserialize)]
struct Geometry {
    #[serde(rename = "_class_name")]
    class: String,
    num_layers: usize,
    hidden_size: usize,
    num_attention_heads: usize,
    attention_head_dim: usize,
    ffn_hidden_size: usize,
}

pub struct DitWeights {
    stream: Stream,
    shards: Vec<PathBuf>,
    quantizer: RowInt8,
    lora: Lora,
    cache_budget: usize,
    cached_layers: Option<Rc<[Layer]>>,
    modulation: Option<(Vec<f32>, Modulation)>,
}

pub(super) struct Layer {
    pub weights: DitProjections,
    pub norms: NormWeights,
}

impl Layer {
    fn storage_bytes(&self) -> usize {
        let w = &self.weights;
        let n = &self.norms;
        let bytes = |a: &Array| a.numel() * a.dtype().size_in_bytes();
        [&w.qkv, &w.attention_out, &w.gate_up, &w.down]
            .into_iter()
            .map(|p| bytes(p.words()) + bytes(p.scales()))
            .sum::<usize>()
            + [&n.attention, &n.mlp, &n.query, &n.key]
                .into_iter()
                .map(bytes)
                .sum::<usize>()
    }
}

pub struct DitProjections {
    pub qkv: PackedInt8Rows,
    pub attention_out: PackedInt8Rows,
    pub gate_up: PackedInt8Rows,
    pub down: PackedInt8Rows,
}

pub(super) struct NormWeights {
    pub attention: Array,
    pub mlp: Array,
    pub query: Array,
    pub key: Array,
}

pub(super) struct PatchWeights {
    pub video_in: [Array; 2],
    pub audio_in: [Array; 2],
    pub video_out: [Array; 2],
    pub audio_out: [Array; 2],
    pub final_gain: Array,
}

pub struct Modulation {
    pub blocks: Vec<Array>,
    pub output: Array,
}

impl DitWeights {
    pub(super) fn patch_weights(&self) -> Result<PatchWeights> {
        let key = "final_layer.norm.weight";
        let mut tensors = load_safetensors(&self.stream, &self.shards, |name| name == key)?;
        let final_gain = tensors
            .remove(key)
            .ok_or(Error::Contract("missing final DiT RMS gain"))?;
        if final_gain.shape() != [HIDDEN] || final_gain.dtype() != MlxDType::BF16 {
            return Err(Error::Contract("invalid final DiT RMS gain"));
        }
        let output = |prefix: &str, channels: usize| -> Result<[Array; 2]> {
            let [weight, bias] = self.affine(prefix, channels, HIDDEN, MlxDType::F32)?;
            Ok([weight.cast(MlxDType::BF16)?, bias.cast(MlxDType::BF16)?])
        };
        Ok(PatchWeights {
            video_in: self.affine("video_patch_proj", HIDDEN, 96, MlxDType::F32)?,
            audio_in: self.affine("audio_patch_proj", HIDDEN, 32, MlxDType::F32)?,
            video_out: output("final_layer.video_out", 96)?,
            audio_out: output("final_layer.audio_out", 32)?,
            final_gain,
        })
    }

    fn affine(
        &self,
        prefix: &str,
        outputs: usize,
        inputs: usize,
        dtype: MlxDType,
    ) -> Result<[Array; 2]> {
        let weight_key = format!("{prefix}.weight");
        let bias_key = format!("{prefix}.bias");
        let mut params = load_safetensors(&self.stream, &self.shards, |key| {
            key == weight_key || key == bias_key
        })?;
        let mut take = |key: &str, shape: &[usize]| -> Result<Array> {
            let tensor = params
                .remove(key)
                .ok_or_else(|| Error::Other(format!("missing {key}")))?;
            if tensor.shape() != shape || tensor.dtype() != dtype {
                return Err(Error::Other(format!(
                    "expected {dtype:?} {shape:?} for {key}"
                )));
            }
            Ok(tensor)
        };
        Ok([
            take(&weight_key, &[outputs, inputs])?,
            take(&bias_key, &[outputs])?,
        ])
    }

    pub fn rotary_frequencies(&self) -> Result<[f32; 16]> {
        let mut tensors =
            load_safetensors(&self.stream, &self.shards, |key| key == "rope.inv_freq")?;
        let tensor = tensors
            .remove("rope.inv_freq")
            .ok_or(Error::Contract("missing RoPE frequencies"))?;
        if tensor.shape() != [16] || tensor.dtype() != MlxDType::F32 {
            return Err(Error::Contract("invalid DiT RoPE frequencies"));
        }
        tensor
            .to_f32_vec()?
            .try_into()
            .map_err(|_| Error::Contract("invalid RoPE table size"))
    }

    fn timestep_embedding(&self, schedule: &DenoisingSchedule) -> Result<Array> {
        let features = schedule.features(&self.stream)?;
        let [input_weight, input_bias] =
            self.affine("time_embedder.proj_in", HIDDEN, 256, MlxDType::F32)?;
        let [output_weight, output_bias] =
            self.affine("time_embedder.proj_out", TIME_WIDTH, HIDDEN, MlxDType::F32)?;
        let silu = SiluF32::new(&self.stream)?;
        let hidden = features.mps_linear_f32(&input_weight, Some(&input_bias))?;
        let time = silu
            .call(&hidden)?
            .mps_linear_f32(&output_weight, Some(&output_bias))?
            .cast(MlxDType::BF16)?
            .cast(MlxDType::F32)?;
        let embedding = silu.call(&time)?.cast(MlxDType::BF16)?;
        embedding.eval()?;
        Ok(embedding)
    }

    pub(super) fn modulation(&mut self, schedule: &DenoisingSchedule) -> Result<&Modulation> {
        if !self
            .modulation
            .as_ref()
            .is_some_and(|(times, _)| times == schedule.times())
        {
            let table = self.build_modulation(schedule)?;
            self.modulation = Some((schedule.times().to_vec(), table));
        }
        Ok(&self.modulation.as_ref().unwrap().1)
    }

    fn build_modulation(&self, schedule: &DenoisingSchedule) -> Result<Modulation> {
        let time = self.timestep_embedding(schedule)?;
        let rows = time.shape()[0];
        let project = |prefix: &str, columns: usize| -> Result<Array> {
            let [weight, bias] = self.affine(prefix, columns, TIME_WIDTH, MlxDType::BF16)?;
            let result = time.mps_linear_bf16(&weight, Some(&bias))?;
            result.eval()?;
            Ok(result)
        };
        let mut blocks = Vec::with_capacity(BLOCKS);
        for block in 0..BLOCKS {
            let name = format!("blocks.{block}.adaln_proj.linear");
            blocks.push(project(&name, 3 * 6 * HIDDEN)?.reshape(&[rows * 3, 6, HIDDEN])?);
        }
        let output =
            project("final_layer.adaln_proj.linear", 2 * HIDDEN)?.reshape(&[rows, 2, HIDDEN])?;
        Ok(Modulation { blocks, output })
    }

    pub(super) fn open(
        stream: &Stream,
        partition: &Path,
        lora: Lora,
        cache_budget: usize,
    ) -> Result<Self> {
        let directory = partition.join("transformer");
        let config = directory.join("config.json");
        let raw = std::fs::read(&config)
            .map_err(|err| Error::Other(format!("{}: {err}", config.display())))?;
        let geometry: Geometry = serde_json::from_slice(&raw)
            .map_err(|err| Error::Other(format!("{}: {err}", config.display())))?;
        if geometry.class != "MiniMaxH3DiTModel"
            || geometry.num_layers != BLOCKS
            || geometry.hidden_size != HIDDEN
            || geometry.num_attention_heads != 56
            || geometry.attention_head_dim != 128
            || geometry.ffn_hidden_size != FFN
        {
            return Err(Error::Contract("unsupported MiniMax-H3 DiT geometry"));
        }
        Ok(Self {
            stream: stream.clone(),
            shards: safetensors_files(&directory).map_err(Error::Other)?,
            quantizer: RowInt8::new(stream)?,
            lora,
            cache_budget,
            cached_layers: None,
            modulation: None,
        })
    }

    pub(super) fn lora(&self) -> &Lora {
        &self.lora
    }

    pub(super) fn set_lora(&mut self, slot: &str, file: Option<(&Path, f32)>) -> Result<()> {
        self.lora.replace(&self.stream, slot, file)?;
        self.cached_layers = None;
        // Modulation depends only on the time grid, checked separately at lookup.
        Ok(())
    }

    pub(super) fn layers(&mut self) -> Result<Rc<[Layer]>> {
        if let Some(layers) = &self.cached_layers {
            return Ok(Rc::clone(layers));
        }
        let layers: Rc<[Layer]> = (0..BLOCKS)
            .map(|index| self.prepare_block(index))
            .collect::<Result<Vec<_>>>()?
            .into();
        if self.cache_budget != 0
            && layers.iter().map(Layer::storage_bytes).sum::<usize>() <= self.cache_budget
        {
            self.cached_layers = Some(Rc::clone(&layers));
        }
        Ok(layers)
    }

    fn prepare_block(&self, block: usize) -> Result<Layer> {
        if block >= BLOCKS {
            return Err(Error::Contract("MiniMax-H3 DiT block out of range"));
        }
        let prefix = format!("blocks.{block}.");
        let mut tensors = load_safetensors(&self.stream, &self.shards, |name| {
            name.strip_prefix(&prefix).is_some_and(|suffix| {
                suffix.ends_with(".weight") && !suffix.starts_with("adaln_proj.")
            })
        })?;
        let mut take = |suffix: &str, shape: &[usize]| -> Result<Array> {
            let name = format!("{prefix}{suffix}.weight");
            let tensor = tensors
                .remove(&name)
                .ok_or_else(|| Error::Other(format!("missing MiniMax-H3 weight {name}")))?;
            if tensor.dtype() != MlxDType::BF16 || tensor.shape() != shape {
                return Err(Error::Other(format!("expected BF16 {shape:?} for {name}")));
            }
            self.lora.merge(&name, tensor)
        };
        let norms = NormWeights {
            attention: take("norm1", &[HIDDEN])?,
            mlp: take("norm2", &[HIDDEN])?,
            query: take("attn.q_norm", &[128])?,
            key: take("attn.k_norm", &[128])?,
        };
        let mut pack = |suffix: &str, shape: [usize; 2]| -> Result<PackedInt8Rows> {
            let packed = self.quantizer.pack(&take(suffix, &shape)?)?;
            self.stream
                .eval(&[packed.words().clone(), packed.scales().clone()])?;
            Ok(packed)
        };
        let weights = DitProjections {
            qkv: pack("attn.qkv_proj", [3 * INNER, HIDDEN])?,
            attention_out: pack("attn.out_proj", [HIDDEN, INNER])?,
            gate_up: pack("mlp.fc1", [2 * FFN, HIDDEN])?,
            down: pack("mlp.fc2", [HIDDEN, FFN])?,
        };
        Ok(Layer { weights, norms })
    }
}
