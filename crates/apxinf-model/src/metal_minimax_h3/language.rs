use apxinf_core::{Error, Result};
use apxinf_loader::safetensors::safetensors_files;
use apxinf_mlx::fusions::{CausalGqa, OrderedRmsNorm, SplitHeadNormRope};
use apxinf_mlx::{load_safetensors, Array, Compiled, MlxDType, Stream};
use apxinf_tokenizer::Tokenizer;
use half::bf16;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;

const WIDTH: usize = 5120;
const QUERY: usize = 8192;
const KV: usize = 1024;
const FFN: usize = 25600;
const LAYERS: usize = 50;
const VOCAB: usize = 151936;
const EMBEDDING: &str = "model.language_model.embed_tokens.weight";
const PARAMETERS: [(&str, &[usize]); 11] = [
    ("input_layernorm", &[WIDTH]),
    ("self_attn.q_proj", &[QUERY, WIDTH]),
    ("self_attn.k_proj", &[KV, WIDTH]),
    ("self_attn.v_proj", &[KV, WIDTH]),
    ("self_attn.q_norm", &[128]),
    ("self_attn.k_norm", &[128]),
    ("self_attn.o_proj", &[WIDTH, QUERY]),
    ("post_attention_layernorm", &[WIDTH]),
    ("mlp.gate_proj", &[FFN, WIDTH]),
    ("mlp.up_proj", &[FFN, WIDTH]),
    ("mlp.down_proj", &[WIDTH, FFN]),
];

pub struct VisionFeatures {
    pub merged: Array,
    pub deepstack: [Array; 3],
    pub merged_height: usize,
    pub merged_width: usize,
}

pub struct PromptFeatures {
    pub hidden: Array,
    pub tags: Vec<u8>,
}

struct Presentation {
    ids: Vec<i32>,
    positions: Vec<[u32; 3]>,
    tags: Vec<u8>,
    spans: Vec<Range<usize>>,
}

impl Presentation {
    fn new(tokenizer: &Tokenizer, prompt: &str, images: &[VisionFeatures]) -> Result<Self> {
        if images.len() > 2 || (!images.is_empty() && prompt.is_empty()) {
            return Err(Error::Contract(
                "expected a prompt and at most two frame anchors",
            ));
        }
        let mut ids = Vec::new();
        let mut positions = Vec::new();
        let mut tags = Vec::new();
        let mut spans = Vec::new();
        let mut cursor = 0_u32;
        for (index, image) in images.iter().enumerate() {
            let height = image.merged_height;
            let width = image.merged_width;
            let count = height
                .checked_mul(width)
                .filter(|&size| (1..=4096).contains(&size))
                .ok_or(Error::Contract("invalid vision grid"))?;
            if std::iter::once(&image.merged)
                .chain(&image.deepstack)
                .any(|tensor| tensor.dtype() != MlxDType::BF16 || tensor.shape() != [count, WIDTH])
            {
                return Err(Error::Contract(
                    "invalid vision embedding or deepstack geometry",
                ));
            }
            for token in tokenizer.encode(&format!("<Picture {}>: ", index + 1))? {
                ids.push(token as i32);
                positions.push([cursor; 3]);
                tags.push(1);
                cursor += 1;
            }
            ids.push(151652);
            positions.push([cursor; 3]);
            tags.push(0);
            cursor += 1;
            let start = ids.len();
            for row in 0..height {
                for column in 0..width {
                    ids.push(151655);
                    positions.push([cursor, cursor + row as u32, cursor + column as u32]);
                    tags.push(0);
                }
            }
            spans.push(start..ids.len());
            cursor += height.max(width) as u32;
            ids.push(151653);
            positions.push([cursor; 3]);
            tags.push(0);
            cursor += 1;
        }
        let mut text = tokenizer.encode(prompt)?;
        if images.is_empty() && text.is_empty() {
            text.push(151643);
        }
        if ids.len() + text.len() > 4096 {
            return Err(Error::Contract(
                "MiniMax-H3 presentation exceeds 4096 tokens",
            ));
        }
        for token in text {
            ids.push(token as i32);
            tags.push(1);
            positions.push([cursor; 3]);
            cursor += 1;
        }
        if ids.iter().any(|&token| !(0..VOCAB as i32).contains(&token)) {
            return Err(Error::Contract(
                "MiniMax-H3 token outside embedding vocabulary",
            ));
        }
        Ok(Self {
            ids,
            positions,
            tags,
            spans,
        })
    }

    fn rope(&self, stream: &Stream) -> Result<[Array; 2]> {
        let inverse: Vec<_> = (0..64)
            .map(|channel| 1.0_f32 / 5_000_000_f32.powf(channel as f32 / 64.))
            .collect();
        let mut cosines = Vec::with_capacity(self.ids.len() * 64);
        let mut sines = Vec::with_capacity(self.ids.len() * 64);
        let round = |value: f32| {
            if self.spans.is_empty() {
                value
            } else {
                bf16::from_f32(value).to_f32()
            }
        };
        for position in &self.positions {
            for (channel, freq) in inverse.iter().enumerate() {
                let axis = if channel < 60 { channel % 3 } else { 0 };
                let angle = position[axis] as f32 * freq;
                let (sine, cosine) = apxinf_mlx::sin_cos_f32(angle);
                cosines.push(round(cosine));
                sines.push(round(sine));
            }
        }
        let shape = [self.ids.len(), 64];
        Ok([
            Array::from_f32(stream, &shape, &cosines)?,
            Array::from_f32(stream, &shape, &sines)?,
        ])
    }

    fn splice(&self, base: &Array, inserts: impl Iterator<Item = Array>) -> Result<Array> {
        if self.spans.is_empty() {
            return Ok(base.clone());
        }
        let mut previous = 0;
        let mut chunks = Vec::new();
        for (span, insert) in self.spans.iter().zip(inserts) {
            chunks.push(base.slice_axis(0, previous, span.start)?);
            chunks.push(insert);
            previous = span.end;
        }
        chunks.push(base.slice_axis(0, previous, self.ids.len())?);
        Array::concat(&chunks.iter().collect::<Vec<_>>(), 0)
    }
}

struct LanguageBlock {
    norm: OrderedRmsNorm,
    rotate: SplitHeadNormRope,
    attention: CausalGqa,
    one: Array,
}

impl LanguageBlock {
    fn apply(&self, inputs: &[Array]) -> Result<Array> {
        let [hidden, cosines, sines, input_gain, query_weight, key_weight, value_weight, query_gain, key_gain, output_weight, post_gain, gate_weight, up_weight, down_weight] =
            inputs
        else {
            return Err(Error::Contract("incomplete language block"));
        };
        let normalized = self.norm.call(hidden, input_gain)?;
        let query = self.rotate.call(
            &normalized.mps_linear_bf16(query_weight, None)?,
            query_gain,
            cosines,
            sines,
        )?;
        let key = self.rotate.call(
            &normalized.mps_linear_bf16(key_weight, None)?,
            key_gain,
            cosines,
            sines,
        )?;
        let value = normalized.mps_linear_bf16(value_weight, None)?;
        let context = self.attention.call(&query, &key, &value)?;
        let residual = hidden.add(&context.mps_linear_bf16(output_weight, None)?)?;
        let post = self.norm.call(&residual, post_gain)?;
        let gate = post
            .mps_linear_bf16(gate_weight, None)?
            .cast(MlxDType::F32)?;
        let up = post.mps_linear_bf16(up_weight, None)?.cast(MlxDType::F32)?;
        let activated = gate
            .div(&self.one.add(&gate.neg()?.exp()?)?)?
            .mul(&up)?
            .cast(MlxDType::BF16)?;
        residual.add(&activated.mps_linear_bf16(down_weight, None)?)
    }
}

pub struct LanguageEncoder {
    stream: Stream,
    tokenizer: Tokenizer,
    shards: Vec<PathBuf>,
    block: Rc<LanguageBlock>,
}

impl LanguageEncoder {
    pub fn load(stream: &Stream, partition: &Path) -> Result<Self> {
        let block = Rc::new(LanguageBlock {
            norm: OrderedRmsNorm::new(stream)?,
            rotate: SplitHeadNormRope::new(stream)?,
            attention: CausalGqa::new(stream)?,
            one: Array::scalar(stream, 1., MlxDType::F32)?,
        });
        Ok(Self {
            stream: stream.clone(),
            tokenizer: Tokenizer::from_file(partition.join("tokenizer/tokenizer.json"))?,
            shards: safetensors_files(&partition.join("text_encoder")).map_err(Error::Other)?,
            block,
        })
    }

    fn embedding(&self, presentation: &Presentation, images: &[VisionFeatures]) -> Result<Array> {
        let mut params = load_safetensors(&self.stream, &self.shards, |name| name == EMBEDDING)?;
        let weight = params
            .remove(EMBEDDING)
            .ok_or(Error::Contract("missing text embedding"))?;
        if weight.shape() != [VOCAB, WIDTH] || weight.dtype() != MlxDType::BF16 {
            return Err(Error::Contract(
                "unexpected text embedding geometry or dtype",
            ));
        }
        let ids = Array::from_i32(&self.stream, &[presentation.ids.len()], &presentation.ids)?;
        let hidden = presentation.splice(
            &weight.take(&ids, 0)?,
            images.iter().map(|image| image.merged.clone()),
        )?;
        hidden.eval()?;
        Ok(hidden)
    }

    fn layer(&self, index: usize) -> Result<Vec<Array>> {
        let prefix = format!("model.language_model.layers.{index}.");
        let mut params =
            load_safetensors(&self.stream, &self.shards, |name| name.starts_with(&prefix))?;
        PARAMETERS
            .iter()
            .map(|(key, shape)| {
                let name = format!("{prefix}{key}.weight");
                let array = params
                    .remove(&name)
                    .ok_or_else(|| Error::Other(format!("missing {name}")))?;
                if array.shape() != *shape || array.dtype() != MlxDType::BF16 {
                    return Err(Error::Other(format!("expected BF16 {shape:?} for {name}")));
                }
                Ok(array)
            })
            .collect()
    }

    pub fn encode(&self, prompt: &str, images: &[VisionFeatures]) -> Result<PromptFeatures> {
        let presentation = Presentation::new(&self.tokenizer, prompt, images)?;
        let [cosines, sines] = presentation.rope(&self.stream)?;
        let mut hidden = self.embedding(&presentation, images)?;
        let block = self.block.clone();
        let compiled = Compiled::new(&self.stream, 1, move |inputs| {
            Ok(vec![block.apply(inputs)?])
        })?;
        for index in 0..LAYERS {
            let mut inputs = vec![hidden, cosines.clone(), sines.clone()];
            inputs.extend(self.layer(index)?);
            let mut output = if index == 0 {
                compiled.prepare(&inputs)?
            } else {
                compiled.call(&inputs)?
            };
            hidden = output.remove(0);
            if index < 3 && !images.is_empty() {
                let zeros = Array::zeros(&self.stream, hidden.shape(), MlxDType::BF16)?;
                let residual = presentation.splice(
                    &zeros,
                    images.iter().map(|image| image.deepstack[index].clone()),
                )?;
                hidden = hidden.add(&residual)?;
            }
            hidden.eval()?;
        }
        Ok(PromptFeatures {
            hidden,
            tags: presentation.tags,
        })
    }
}
