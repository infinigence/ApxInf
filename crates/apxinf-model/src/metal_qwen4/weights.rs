//! Host mapping and device upload.
//!
//! The routed experts are block-scaled FP8 on disk and shared-exponent 8-bit at
//! run time. Only one representation is ever resident: the loader decodes each
//! expert's FP8 bytes, multiplies by the 128x128 block scale **in F32**, and
//! asks MLX to requantize to a 32-column shared-exponent layout. No BF16
//! expert copy is ever materialized.
//!
//! Rounding is load-bearing. Requantizing from the F32 product reproduces the
//! reference bytes exactly; inserting a BF16 round first changes ~3.6% of the
//! weight bytes and some scale groups.

use super::config::{Config, EXPONENT_GROUP, FP8_BLOCK};
use apxinf_core::{Error, Result};
use apxinf_mlx::{Array, MlxDType, QuantMode, Stream};
use std::collections::HashMap;
use std::path::Path;

pub(crate) const EXPERT_BITS: i32 = 8;
pub(crate) const EXPERT_GROUP: i32 = EXPONENT_GROUP as i32;

/// A dense BF16 projection stored as `[out, in]`, used transposed.
#[derive(Clone)]
pub(crate) struct Linear {
    pub weight: Array,
}

impl Linear {
    pub fn call(&self, x: &Array) -> Result<Array> {
        x.matmul(&self.weight.transpose(&[1, 0])?)
    }
}

/// A stacked routed-expert projection in shared-exponent 8-bit form.
#[derive(Clone)]
pub(crate) struct ExpertProjection {
    pub weight: Array,
    pub scales: Array,
}

impl ExpertProjection {
    /// One row per routed expert, selected by `indices`.
    pub fn gather(&self, x: &Array, indices: &Array) -> Result<Array> {
        self.gather_with_sort(x, indices, false)
    }

    /// One row per routed expert, with optional pre-sorted expert indices.
    pub fn gather_with_sort(&self, x: &Array, indices: &Array, sorted: bool) -> Result<Array> {
        x.gather_qmm(
            &self.weight,
            &self.scales,
            None,
            None,
            indices,
            true,
            EXPERT_GROUP,
            EXPERT_BITS,
            QuantMode::Mxfp8,
            sorted,
        )
    }
}

/// Depthwise convolution kernel, `[channels, kernel, 1]`.
#[derive(Clone)]
pub(crate) struct DepthwiseConv {
    pub weight: Array,
}

/// Hyper-connection mixer weights.
#[derive(Clone)]
pub(crate) struct HyperConnection {
    pub norm: Array,
    pub down: Linear,
    pub up: Linear,
    /// Absent on the final mixer, which produces no injection gate.
    pub inject: Option<Linear>,
}

/// Gated-delta recurrence weights.
#[derive(Clone)]
pub(crate) struct GatedDelta {
    pub qkv: Linear,
    pub z: Linear,
    /// Concatenated `[qkv, z]` backing tensor; `qkv` and `z` above are zero-copy slices.
    pub qkv_z: Linear,
    pub b: Linear,
    pub a: Linear,
    pub out: Linear,
    pub conv: DepthwiseConv,
    pub a_log: Array,
    pub dt_bias: Array,
    pub norm: Array,
}

/// Sparse-attention weights.
#[derive(Clone)]
pub(crate) struct SparseAttention {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub q_norm: Array,
    pub k_norm: Array,
    pub index_qk: Linear,
    /// Concatenated `[q, k, v, index_qk]` backing tensor; the four linears above are zero-copy slices.
    pub qkv_idx: Linear,
    pub index_q_norm: Array,
    pub index_k_norm: Array,
}

/// Per-layer embedding weights.
#[derive(Clone)]
pub(crate) struct PerLayerEmbedding {
    /// One byte table per shard, kept on the host. Only the rows a request
    /// actually addresses are read, so the table is never resident twice.
    pub shards: std::sync::Arc<Vec<Vec<u8>>>,
    pub shard_rows: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub head_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub multipliers: Vec<i64>,
    pub key: Linear,
    pub value: Linear,
    pub norm_key: Array,
    pub norm_query: Array,
    pub norm_conv: Array,
    pub conv: DepthwiseConv,
}

#[derive(Clone)]
pub(crate) struct ExpertBlock {
    pub gate: Linear,
    pub gate_proj: ExpertProjection,
    pub up_proj: ExpertProjection,
    pub down_proj: ExpertProjection,
    pub shared_gate: Linear,
    pub shared_up: Linear,
    pub shared_down: Linear,
    pub shared_expert_gate: Linear,
    /// Concatenated `[gate, shared_gate, shared_up, shared_expert_gate]` backing
    /// tensor; the four individual linears above are zero-copy slices of it.
    pub proj_all: Linear,
}

pub(crate) enum Mixer {
    GatedDelta(GatedDelta),
    SparseAttention(SparseAttention),
}

pub(crate) struct Layer {
    pub attn_hc: HyperConnection,
    pub mlp_hc: HyperConnection,
    pub mixer: Mixer,
    pub experts: ExpertBlock,
    pub ple: Option<PerLayerEmbedding>,
}

pub(crate) struct Weights {
    pub embed: Array,
    pub lm_head: Linear,
    pub mixer: HyperConnection,
    pub layers: Vec<Layer>,
}

/// Strict reader: every requested tensor must exist with the expected dtype
/// and shape, and nothing requested may be left over.
struct Take {
    map: HashMap<String, Array>,
}

impl Take {
    fn pop(&mut self, name: &str) -> Result<Array> {
        self.map
            .remove(name)
            .ok_or_else(|| Error::Other(format!("checkpoint is missing `{name}`")))
    }

    fn array(&mut self, name: &str, dtype: MlxDType, shape: &[usize]) -> Result<Array> {
        let array = self.pop(name)?;
        if array.dtype() != dtype || array.shape() != shape {
            return Err(Error::Other(format!(
                "`{name}`: expected {dtype:?} {shape:?}, got {:?} {:?}",
                array.dtype(),
                array.shape()
            )));
        }
        Ok(array)
    }

    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Array> {
        self.array(name, MlxDType::BF16, shape)
    }

    /// Residual norm scale: this checkpoint stores these weights centred on
    /// zero and the runtime applies `1 + w`. The addition is done in FP32
    /// because a BF16 sum loses information for direct gammas below 0.5.
    fn norm(&mut self, name: &str, len: usize) -> Result<Array> {
        let weight = self.bf16(name, &[len])?.cast(MlxDType::F32)?;
        Ok(weight.add(&Array::scalar(weight.stream(), 1.0, MlxDType::F32)?)?)
    }

    fn linear(&mut self, name: &str, out: usize, input: usize) -> Result<Linear> {
        Ok(Linear {
            weight: self.bf16(&format!("{name}.weight"), &[out, input])?,
        })
    }

    /// The checkpoint stores depthwise kernels as `[channels, 1, taps]`; the
    /// convolution kernel wants `[channels, taps, 1]`.
    fn conv(&mut self, name: &str, channels: usize, kernel: usize) -> Result<DepthwiseConv> {
        let weight = self
            .bf16(&format!("{name}.weight"), &[channels, 1, kernel])?
            .transpose(&[0, 2, 1])?;
        if weight.shape() != [channels, kernel, 1] {
            return Err(Error::Other(format!(
                "`{name}` convolved weight has shape {:?}, expected [{channels}, {kernel}, 1]",
                weight.shape()
            )));
        }
        Ok(DepthwiseConv { weight })
    }
}

/// Decode E4M3 float8 bytes to F32 on the host.
///
/// The encoding has no infinities and one NaN pattern; the reference decodes
/// through MLX's `from_fp8`, whose saturation behaviour is reproduced here.
fn decode_e4m3(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len());
    for &b in bytes {
        let sign = (b >> 7) & 1;
        let exp = ((b >> 3) & 0xF) as i32;
        let man = (b & 0x7) as f32;
        let magnitude = if exp == 0 {
            man / 8.0 * 2f32.powi(-6)
        } else {
            (1.0 + man / 8.0) * 2f32.powi(exp - 7)
        };
        let value = if sign == 1 { -magnitude } else { magnitude };
        // 0x7F / 0xFF are NaN in E4M3; MLX propagates NaN rather than a number.
        out.push(if (b & 0x7F) == 0x7F { f32::NAN } else { value });
    }
    out
}

/// Decode one expert projection and requantize it to the runtime layout.
///
/// `weight` is `[rows, cols]` E4M3 bytes and `scale` is the `[rows/128,
/// cols/128]` F32 block scale. The product is formed in F32 and handed to MLX's
/// own quantizer, which is what the reference path does.
fn requantize_expert(
    stream: &Stream,
    weight: &[u8],
    scale: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Array, Array)> {
    let values = decode_e4m3(weight);
    let scale_rows = rows.div_ceil(FP8_BLOCK);
    let scale_cols = cols.div_ceil(FP8_BLOCK);
    if scale.len() != scale_rows * scale_cols {
        return Err(Error::Other(format!(
            "block scale has {} entries, expected {scale_rows}x{scale_cols}",
            scale.len()
        )));
    }
    let mut scaled = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let sr = (r / FP8_BLOCK) * scale_cols;
        for c in 0..cols {
            scaled.push(values[r * cols + c] * scale[sr + c / FP8_BLOCK]);
        }
    }
    let dense = Array::from_f32(stream, &[1, rows, cols], &scaled)?;
    // The shared-exponent layout is the whole point: an affine quantization
    // would produce different bytes and a different resident size.
    let [packed, scales, _] = dense.quantize_mode(EXPERT_GROUP, EXPERT_BITS, QuantMode::Mxfp8)?;
    // `quantize` in affine mode returns biases; the shared-exponent layout has
    // none, so the third output is ignored rather than retained.
    stream.eval(&[packed.clone(), scales.clone()])?;
    if packed.dtype() != MlxDType::U32 || scales.dtype() != MlxDType::U8 {
        return Err(Error::Other(format!(
            "requantized expert has dtypes {:?}/{:?}, expected uint32 packed weights and uint8 shared exponents",
            packed.dtype(),
            scales.dtype()
        )));
    }
    Ok((packed, scales))
}

/// Read a raw tensor's bytes straight from a safetensors shard.
struct ShardReader {
    directory: std::path::PathBuf,
    index: HashMap<String, String>,
}

impl ShardReader {
    fn new(directory: &Path) -> Result<Self> {
        let index_path = directory.join("model.safetensors.index.json");
        let text = std::fs::read_to_string(&index_path).map_err(|e| {
            Error::Other(format!("cannot read {}: {e}", index_path.display()))
        })?;
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| Error::Other(format!("cannot parse checkpoint index: {e}")))?;
        let map = value
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| Error::Other("checkpoint index has no weight_map".into()))?;
        let index = map
            .iter()
            .map(|(k, v)| {
                v.as_str()
                    .map(|s| (k.clone(), s.to_owned()))
                    .ok_or_else(|| Error::Other(format!("index entry `{k}` is not a string")))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        Ok(Self {
            directory: directory.to_path_buf(),
            index,
        })
    }

    /// Return `(bytes, shape, dtype)` for one tensor without decoding it.
    fn raw(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>, String)> {
        let file = self
            .index
            .get(name)
            .ok_or_else(|| Error::Other(format!("checkpoint index has no `{name}`")))?;
        let path = self.directory.join(file);
        let mut reader = std::fs::File::open(&path)
            .map_err(|e| Error::Other(format!("cannot open {}: {e}", path.display())))?;
        use std::io::{Read, Seek, SeekFrom};
        let mut header_len = [0u8; 8];
        reader
            .read_exact(&mut header_len)
            .map_err(|e| Error::Other(format!("cannot read {} header: {e}", path.display())))?;
        let len = u64::from_le_bytes(header_len) as usize;
        let mut header = vec![0u8; len];
        reader
            .read_exact(&mut header)
            .map_err(|e| Error::Other(format!("cannot read {} header: {e}", path.display())))?;
        let parsed: serde_json::Value = serde_json::from_slice(&header)
            .map_err(|e| Error::Other(format!("cannot parse {} header: {e}", path.display())))?;
        let entry = parsed
            .get(name)
            .ok_or_else(|| Error::Other(format!("{} has no `{name}`", path.display())))?;
        let dtype = entry
            .get("dtype")
            .and_then(|d| d.as_str())
            .ok_or_else(|| Error::Other(format!("`{name}` has no dtype")))?
            .to_owned();
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| Error::Other(format!("`{name}` has no shape")))?
            .iter()
            .map(|d| d.as_u64().unwrap_or(0) as usize)
            .collect();
        let offsets = entry
            .get("data_offsets")
            .and_then(|o| o.as_array())
            .ok_or_else(|| Error::Other(format!("`{name}` has no data_offsets")))?;
        let start = offsets[0].as_u64().unwrap_or(0) as usize;
        let end = offsets[1].as_u64().unwrap_or(0) as usize;
        reader
            .seek(SeekFrom::Start(8 + len as u64 + start as u64))
            .map_err(|e| Error::Other(format!("cannot seek {}: {e}", path.display())))?;
        let mut bytes = vec![0u8; end - start];
        reader
            .read_exact(&mut bytes)
            .map_err(|e| Error::Other(format!("cannot read `{name}`: {e}")))?;
        Ok((bytes, shape, dtype))
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (bytes, _, dtype) = self.raw(name)?;
        if dtype != "F32" {
            return Err(Error::Other(format!("`{name}` is {dtype}, expected F32")));
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn u8(&self, name: &str) -> Result<Vec<u8>> {
        let (bytes, _, dtype) = self.raw(name)?;
        if dtype != "F8_E4M3" {
            return Err(Error::Other(format!(
                "`{name}` is {dtype}, expected F8_E4M3"
            )));
        }
        Ok(bytes)
    }

    fn i64(&self, name: &str) -> Result<Vec<i64>> {
        let (bytes, _, dtype) = self.raw(name)?;
        if dtype != "I64" {
            return Err(Error::Other(format!("`{name}` is {dtype}, expected I64")));
        }
        Ok(bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }

    fn f32_scalar(&self, name: &str) -> Result<f32> {
        let (bytes, _, dtype) = self.raw(name)?;
        if dtype != "BF16" || bytes.len() != 2 {
            return Err(Error::Other(format!(
                "`{name}` is {dtype} ({} bytes), expected a BF16 scalar",
                bytes.len()
            )));
        }
        let bits = u16::from_le_bytes([bytes[0], bytes[1]]) as u32;
        Ok(f32::from_bits(bits << 16))
    }
}

/// Stack one projection across every expert of a layer.
fn stack_experts(
    stream: &Stream,
    reader: &ShardReader,
    prefix: &str,
    projection: &str,
    experts: usize,
    rows: usize,
    cols: usize,
) -> Result<ExpertProjection> {
    let mut packed = Vec::with_capacity(experts);
    let mut scales = Vec::with_capacity(experts);
    for expert in 0..experts {
        let base = format!("{prefix}.experts.{expert}.{projection}");
        let weight = reader.u8(&format!("{base}.weight"))?;
        let scale = reader.f32(&format!("{base}.weight_scale_inv"))?;
        if weight.len() != rows * cols {
            return Err(Error::Other(format!(
                "`{base}.weight` has {} bytes, expected {rows}x{cols}",
                weight.len()
            )));
        }
        let (p, s) = requantize_expert(stream, &weight, &scale, rows, cols)?;
        packed.push(p);
        scales.push(s);
    }
    // Each expert quantizes as `[1, rows, cols]` with the last axis packed, so
    // concatenating along the leading axis yields `[experts, rows, cols/4]`
    // directly. No axis has to be dropped.
    let weight = Array::concat(&packed.iter().collect::<Vec<_>>(), 0)?;
    let scales = Array::concat(&scales.iter().collect::<Vec<_>>(), 0)?;
    let want_weight = [experts, rows, cols / 4];
    let want_scales = [experts, rows, cols / EXPONENT_GROUP];
    if weight.shape() != want_weight || scales.shape() != want_scales {
        return Err(Error::Other(format!(
            "stacked expert projection has shape {:?}/{:?}, expected {want_weight:?}/{want_scales:?}",
            weight.shape(),
            scales.shape()
        )));
    }
    stream.eval(&[weight.clone(), scales.clone()])?;
    Ok(ExpertProjection { weight, scales })
}

impl Weights {
    pub fn load(stream: &Stream, directory: &Path, config: &Config) -> Result<Self> {
        let t = &config.text;
        let reader = ShardReader::new(directory)?;
        let hidden = t.hidden_size;
        let hc_hidden = config.hc_hidden();
        let prefix = "model.language_model";

        // Only tensors the text decode path consumes are read. The vision
        // tower and the multi-token-prediction head stay on disk.
        let shards = apxinf_loader::safetensors::safetensors_files(directory)
            .map_err(Error::Other)?;
        // The per-layer embedding table and the routed experts are read
        // through the raw shard reader, not the device loader, so they are
        // excluded here as well as skipped by name.
        let keep = |name: &str| {
            (name.starts_with(prefix) || name == "lm_head.weight")
                && !name.contains(".experts.")
                && !name.contains(".ple_embedding.")
                && !name.starts_with("model.visual")
                && !name.contains(".mtp.")
        };
        let map = apxinf_mlx::load_safetensors(stream, &shards, keep)?;
        let mut take = Take { map };

        let embed = take.bf16(&format!("{prefix}.embed_tokens.weight"), &[t.vocab_size, hidden])?;
        let lm_head = take.linear("lm_head", t.vocab_size, hidden)?;

        let hyper = |take: &mut Take, base: &str, with_inject: bool| -> Result<HyperConnection> {
            Ok(HyperConnection {
                norm: take.norm(&format!("{base}.hc_norm.weight"), hc_hidden)?,
                down: take.linear(&format!("{base}.input_mix_weight_down"), t.hc_lowrank, hc_hidden)?,
                up: take.linear(&format!("{base}.input_mix_weight_up"), hc_hidden, t.hc_lowrank)?,
                inject: if with_inject {
                    Some(take.linear(
                        &format!("{base}.block_inject_weight"),
                        t.hc_count,
                        hc_hidden,
                    )?)
                } else {
                    None
                },
            })
        };

        let mixer = hyper(&mut take, &format!("{prefix}.hyper_connection_mixer"), false)?;

        let key_dim = config.key_dim();
        let value_dim = config.value_dim();
        let conv_dim = config.conv_dim();
        let heads = t.num_attention_heads;
        let kv_heads = t.num_key_value_heads;
        let head_dim = t.head_dim;
        let index_dim = t.indexer_head_dim;
        let index_heads = t.indexer_n_heads;

        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for index in 0..t.num_hidden_layers {
            let base = format!("{prefix}.layers.{index}");
            let attn_hc = hyper(&mut take, &format!("{base}.attn_hyper_connection"), true)?;
            let mlp_hc = hyper(&mut take, &format!("{base}.mlp_hyper_connection"), true)?;

            let mixer_block = if config.is_attention(index) {
                let q_rows = heads * head_dim * 2;
                let k_rows = kv_heads * head_dim;
                let v_rows = kv_heads * head_dim;
                let idx_rows = (index_heads + t.indexer_kv_heads) * index_dim;
                let q_w = take.bf16(&format!("{base}.self_attn.q_proj.weight"), &[q_rows, hidden])?;
                let k_w = take.bf16(&format!("{base}.self_attn.k_proj.weight"), &[k_rows, hidden])?;
                let v_w = take.bf16(&format!("{base}.self_attn.v_proj.weight"), &[v_rows, hidden])?;
                let idx_w = take.bf16(
                    &format!("{base}.self_attn.indexer.index_qk_proj.weight"),
                    &[idx_rows, hidden],
                )?;
                let qkv_idx_w = Array::concat(&[&q_w, &k_w, &v_w, &idx_w], 0)?;
                stream.eval(std::slice::from_ref(&qkv_idx_w))?;
                let o1 = q_rows;
                let o2 = o1 + k_rows;
                let o3 = o2 + v_rows;
                let o4 = o3 + idx_rows;
                Mixer::SparseAttention(SparseAttention {
                    // The query projection carries a fused output gate, so it is
                    // twice the head width.
                    q: Linear { weight: qkv_idx_w.slice_axis(0, 0, o1)? },
                    k: Linear { weight: qkv_idx_w.slice_axis(0, o1, o2)? },
                    v: Linear { weight: qkv_idx_w.slice_axis(0, o2, o3)? },
                    o: take.linear(&format!("{base}.self_attn.o_proj"), hidden, heads * head_dim)?,
                    q_norm: take.norm(&format!("{base}.self_attn.q_norm.weight"), head_dim)?,
                    k_norm: take.norm(&format!("{base}.self_attn.k_norm.weight"), head_dim)?,
                    index_qk: Linear { weight: qkv_idx_w.slice_axis(0, o3, o4)? },
                    qkv_idx: Linear { weight: qkv_idx_w },
                    index_q_norm: take.norm(
                        &format!("{base}.self_attn.indexer.q_layernorm.weight"),
                        index_dim,
                    )?,
                    index_k_norm: take.norm(
                        &format!("{base}.self_attn.indexer.k_layernorm.weight"),
                        index_dim,
                    )?,
                })
            } else {
                let qkv_w = take.bf16(&format!("{base}.linear_attn.in_proj_qkv.weight"), &[conv_dim, hidden])?;
                let z_w = take.bf16(&format!("{base}.linear_attn.in_proj_z.weight"), &[value_dim, hidden])?;
                let qkv_z_w = Array::concat(&[&qkv_w, &z_w], 0)?;
                stream.eval(std::slice::from_ref(&qkv_z_w))?;
                Mixer::GatedDelta(GatedDelta {
                    qkv: Linear { weight: qkv_z_w.slice_axis(0, 0, conv_dim)? },
                    z: Linear { weight: qkv_z_w.slice_axis(0, conv_dim, conv_dim + value_dim)? },
                    qkv_z: Linear { weight: qkv_z_w },
                    b: take.linear(
                        &format!("{base}.linear_attn.in_proj_b"),
                        t.linear_num_value_heads,
                        hidden,
                    )?,
                    a: take.linear(
                        &format!("{base}.linear_attn.in_proj_a"),
                        t.linear_num_value_heads,
                        hidden,
                    )?,
                    out: take.linear(&format!("{base}.linear_attn.out_proj"), hidden, value_dim)?,
                    conv: take.conv(
                        &format!("{base}.linear_attn.conv1d"),
                        conv_dim,
                        t.linear_conv_kernel_dim,
                    )?,
                    a_log: take.bf16(&format!("{base}.linear_attn.A_log"), &[t.linear_num_value_heads])?,
                    dt_bias: take.bf16(&format!("{base}.linear_attn.dt_bias"), &[t.linear_num_value_heads])?,
                    norm: take.bf16(
                        &format!("{base}.linear_attn.norm.weight"),
                        &[t.linear_value_head_dim],
                    )?,
                })
            };

            let ple = if config.ple_layer() == Some(index) {
                let ple_base = format!("{base}.ple");
                let emb_base = format!("{ple_base}.ple_embedding");
                let ngram = format!("{emb_base}.ngram_embedding");
                let parts = t.split_ngram_parts;
                let shard_rows = reader
                    .raw(&format!("{ngram}.shard_0.weight"))?
                    .1
                    .first()
                    .copied()
                    .ok_or_else(|| Error::Other("per-layer embedding shard has no rows".into()))?;
                let head_dim = config.ple_dim() / config.ngram_heads();
                let mut shards = Vec::with_capacity(parts);
                for part in 0..parts {
                    let bytes = reader.u8(&format!("{ngram}.shard_{part}.weight"))?;
                    if bytes.len() != shard_rows * head_dim {
                        return Err(Error::Other(format!(
                            "per-layer embedding shard {part} has {} bytes, expected {shard_rows}x{head_dim}",
                            bytes.len()
                        )));
                    }
                    shards.push(bytes);
                }
                Some(PerLayerEmbedding {
                    shards: std::sync::Arc::new(shards),
                    shard_rows,
                    head_dim,
                    scale: reader.f32_scalar(&format!("{ngram}.weight_scale"))?,
                    head_sizes: reader.i64(&format!("{emb_base}.ngram_heads_vocab_sizes"))?,
                    head_offsets: reader.i64(&format!("{emb_base}.ngram_heads_offsets"))?,
                    multipliers: reader.i64(&format!("{emb_base}.layer_multipliers"))?,
                    key: take.linear(&format!("{ple_base}.key_proj"), hc_hidden, hidden)?,
                    value: take.linear(&format!("{ple_base}.value_proj"), hidden, hidden)?,
                    norm_key: take.norm(&format!("{ple_base}.norm_key.weight"), hc_hidden)?,
                    norm_query: take.norm(&format!("{ple_base}.norm_query.weight"), hc_hidden)?,
                    norm_conv: take.norm(&format!("{ple_base}.norm_conv.weight"), hc_hidden)?,
                    conv: take.conv(
                        &format!("{ple_base}.conv1d"),
                        hc_hidden,
                        t.ple_conv_kernel_size,
                    )?,
                })
            } else {
                None
            };

            let mlp = format!("{base}.mlp");
            let inter = t.moe_intermediate_size;
            let shared = t.shared_expert_intermediate_size;
            let gate_proj = stack_experts(
                stream, &reader, &mlp, "gate_proj", t.num_experts, inter, hidden,
            )?;
            let up_proj = stack_experts(
                stream, &reader, &mlp, "up_proj", t.num_experts, inter, hidden,
            )?;
            let down_proj = stack_experts(
                stream, &reader, &mlp, "down_proj", t.num_experts, hidden, inter,
            )?;
            let gate_w = take.bf16(&format!("{mlp}.gate.weight"), &[t.num_experts, hidden])?;
            let sg_w = take.bf16(&format!("{mlp}.shared_expert.gate_proj.weight"), &[shared, hidden])?;
            let su_w = take.bf16(&format!("{mlp}.shared_expert.up_proj.weight"), &[shared, hidden])?;
            let seg_w = take.bf16(&format!("{mlp}.shared_expert_gate.weight"), &[1, hidden])?;
            let w_all = Array::concat(&[&gate_w, &sg_w, &su_w, &seg_w], 0)?;
            stream.eval(std::slice::from_ref(&w_all))?;
            let s1 = t.num_experts;
            let s2 = s1 + shared;
            let s3 = s2 + shared;
            let experts = ExpertBlock {
                gate: Linear {
                    weight: w_all.slice_axis(0, 0, s1)?,
                },
                gate_proj,
                up_proj,
                down_proj,
                shared_gate: Linear {
                    weight: w_all.slice_axis(0, s1, s2)?,
                },
                shared_up: Linear {
                    weight: w_all.slice_axis(0, s2, s3)?,
                },
                shared_down: take.linear(&format!("{mlp}.shared_expert.down_proj"), hidden, shared)?,
                shared_expert_gate: Linear {
                    weight: w_all.slice_axis(0, s3, s3 + 1)?,
                },
                proj_all: Linear { weight: w_all },
            };

            layers.push(Layer {
                attn_hc,
                mlp_hc,
                mixer: mixer_block,
                experts,
                ple,
            });
        }

        // Anything still held was neither consumed nor deliberately skipped.
        if !take.map.is_empty() {
            let mut extra: Vec<_> = take.map.into_keys().collect();
            extra.sort();
            extra.truncate(8);
            return Err(Error::Other(format!(
                "checkpoint has unrecognized text tensors: {}",
                extra.join(", ")
            )));
        }

        Ok(Self {
            embed,
            lm_head,
            mixer,
            layers,
        })
    }
}

/// Device-free checks, callable from a host harness.
pub fn run_tests(passed: &mut usize, failed: &mut usize) {
    let mut check = |name: &str, ok: bool| {
        if ok { *passed += 1; println!("ok   {name}"); }
        else { *failed += 1; println!("FAIL {name}"); }
    };
    check("e4m3_decodes_the_documented_grid", e4m3_grid());
    check("e4m3_sign_applies_to_zero_exponent", e4m3_sign());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t_e4m3_grid() { assert!(e4m3_grid()); }

    #[test]
    fn t_e4m3_sign() { assert!(e4m3_sign()); }
}

fn e4m3_grid() -> bool {
    // 0x00 is +0, 0x38 is 1.0, 0xB8 is -1.0, 0x7F is NaN.
    decode_e4m3(&[0x00])[0] == 0.0
        && decode_e4m3(&[0x38])[0] == 1.0
        && decode_e4m3(&[0xB8])[0] == -1.0
        && decode_e4m3(&[0x7F])[0].is_nan()
        // Subnormal: exponent 0, mantissa 1 -> 2^-9.
        && decode_e4m3(&[0x01])[0] == 2f32.powi(-9)
}

fn e4m3_sign() -> bool {
    decode_e4m3(&[0x80])[0] == 0.0
        && decode_e4m3(&[0x80])[0].is_sign_negative()
        && decode_e4m3(&[0x81])[0] == -2f32.powi(-9)
}
