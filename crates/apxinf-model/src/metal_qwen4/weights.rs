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

use super::config::{Config, QuantLaneConfig, EXPONENT_GROUP, FP8_BLOCK};
use apxinf_core::{Error, Result};
use apxinf_mlx::{Array, MlxDType, QuantMode, Stream};
use std::collections::HashMap;
use std::path::Path;

pub(crate) const EXPERT_BITS: i32 = 8;
/// Routed-expert width of the opt-in 4-bit layout. The default lane is 8-bit
/// and nothing but a named preset selects this width.
pub(crate) const EXPERT_BITS_Q4: i32 = 4;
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

/// An affine weight-only quantized projection stored as packed `[out, in_packed]`
/// U32 weights with `[out, in / group_size]` BF16 scales and biases.
#[derive(Clone)]
pub(crate) struct QuantizedLinear {
    pub weight: Array,
    pub scales: Array,
    pub biases: Array,
    pub group_size: i32,
    pub bits: i32,
}

impl QuantizedLinear {
    pub fn from_bf16(stream: &Stream, weight: &Array, group_size: i32, bits: i32) -> Result<Self> {
        let [packed, scales, biases] = weight.quantize_mode(group_size, bits, QuantMode::Affine)?;
        stream.eval(&[packed.clone(), scales.clone(), biases.clone()])?;
        Ok(Self {
            weight: packed,
            scales,
            biases,
            group_size,
            bits,
        })
    }

    pub fn call(&self, x: &Array) -> Result<Array> {
        x.quantized_matmul(
            &self.weight,
            &self.scales,
            &self.biases,
            true,
            self.group_size,
            self.bits,
        )
    }

    pub fn nbytes(&self) -> usize {
        self.weight.numel() * self.weight.dtype().size_in_bytes()
            + self.scales.numel() * self.scales.dtype().size_in_bytes()
            + self.biases.numel() * self.biases.dtype().size_in_bytes()
    }
}

/// A dense projection holding exclusively either BF16 or affine quantized weights.
#[derive(Clone)]
pub(crate) enum DenseLinear {
    Bf16(Linear),
    Affine(QuantizedLinear),
}

impl DenseLinear {
    pub fn call(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Bf16(l) => l.call(x),
            Self::Affine(q) => q.call(x),
        }
    }

    pub fn as_bf16(&self) -> Option<&Linear> {
        match self {
            Self::Bf16(l) => Some(l),
            Self::Affine(_) => None,
        }
    }

    pub fn as_affine(&self) -> Option<&QuantizedLinear> {
        match self {
            Self::Bf16(_) => None,
            Self::Affine(q) => Some(q),
        }
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::Affine(_))
    }

    pub fn quant_bytes(&self) -> usize {
        match self {
            Self::Bf16(_) => 0,
            Self::Affine(q) => q.nbytes(),
        }
    }
}

/// A stacked routed-expert projection in shared-exponent form: 8-bit by
/// default, 4-bit only in the opt-in presets.
#[derive(Clone)]
pub(crate) struct ExpertProjection {
    pub weight: Array,
    pub scales: Array,
    pub bits: i32,
}

impl ExpertProjection {
    fn mode(&self) -> QuantMode {
        if self.bits == EXPERT_BITS_Q4 {
            QuantMode::Mxfp4
        } else {
            QuantMode::Mxfp8
        }
    }

    /// Whether this projection is the opt-in 4-bit layout.
    pub fn is_q4(&self) -> bool {
        self.bits == EXPERT_BITS_Q4
    }

    pub fn nbytes(&self) -> usize {
        self.weight.numel() * self.weight.dtype().size_in_bytes()
            + self.scales.numel() * self.scales.dtype().size_in_bytes()
    }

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
            self.bits,
            self.mode(),
            sorted,
        )
    }
}

/// Depthwise convolution kernel, `[channels, kernel, 1]`.
#[derive(Clone)]
pub(crate) struct DepthwiseConv {
    pub weight: Array,
}

/// Hyper-connection projection weights: either lossless BF16 or opt-in
/// affine quantized (`bits in {4, 8}`, `group_size in {32, 64, 128}`) with
/// superseded BF16 dropped immediately.
#[derive(Clone)]
pub(crate) enum HcProjWeights {
    Bf16 {
        down: Linear,
        up: Linear,
        /// Absent on the final mixer, which produces no injection gate.
        inject: Option<Linear>,
    },
    Quant {
        /// Concatenated `[down; inject]` (inject sites) or `[down]` (final mixer).
        down_inj: QuantizedLinear,
        up: QuantizedLinear,
        has_inject: bool,
        down_rows: usize,
    },
}

/// Hyper-connection mixer weights.
#[derive(Clone)]
pub(crate) struct HyperConnection {
    pub norm: Array,
    pub proj: HcProjWeights,
}

impl HyperConnection {
    pub fn has_inject(&self) -> bool {
        match &self.proj {
            HcProjWeights::Bf16 { inject, .. } => inject.is_some(),
            HcProjWeights::Quant { has_inject, .. } => *has_inject,
        }
    }

    pub fn quantize_from_bf16(&self, stream: &Stream, bits: i32, group_size: i32) -> Result<Self> {
        let HcProjWeights::Bf16 { down, up, inject } = &self.proj else {
            return Err(Error::Contract("HyperConnection::quantize_from_bf16 expects BF16"));
        };
        let down_rows = down.weight.shape()[0];
        let down_inj_w = match inject {
            Some(inj) => Array::concat(&[&down.weight, &inj.weight], 0)?,
            None => down.weight.clone(),
        };
        let down_inj = QuantizedLinear::from_bf16(stream, &down_inj_w, group_size, bits)?;
        drop(down_inj_w);
        let up_q = QuantizedLinear::from_bf16(stream, &up.weight, group_size, bits)?;
        Ok(Self {
            norm: self.norm.clone(),
            proj: HcProjWeights::Quant {
                down_inj,
                up: up_q,
                has_inject: inject.is_some(),
                down_rows,
            },
        })
    }

    pub fn quant_buffer_count(&self) -> usize {
        match &self.proj {
            HcProjWeights::Bf16 { .. } => 0,
            HcProjWeights::Quant { .. } => 2,
        }
    }

    pub fn quant_bytes(&self) -> usize {
        match &self.proj {
            HcProjWeights::Bf16 { .. } => 0,
            HcProjWeights::Quant { down_inj, up, .. } => down_inj.nbytes() + up.nbytes(),
        }
    }
}

/// Gated-delta input projections: either lossless BF16 or a single concatenated
/// quantized `[qkv, z, b, a]` matrix (superseded BF16 tensors dropped).
#[derive(Clone)]
pub(crate) enum GdnInputProj {
    Bf16 {
        qkv: Linear,
        z: Linear,
        /// Concatenated `[qkv, z]` backing tensor; `qkv` and `z` above are zero-copy slices.
        qkv_z: Linear,
        b: Linear,
        a: Linear,
    },
    QuantCat {
        qkv_zba: QuantizedLinear,
        conv_dim: usize,
        value_dim: usize,
        num_v_heads: usize,
    },
}

/// Gated-delta recurrence weights.
#[derive(Clone)]
pub(crate) struct GatedDelta {
    pub input: GdnInputProj,
    pub out: DenseLinear,
    pub conv: DepthwiseConv,
    pub a_log: Array,
    pub dt_bias: Array,
    pub norm: Array,
}

/// Sparse-attention input projections: either lossless BF16 or a single
/// concatenated quantized `[q, k, v, index_qk]` matrix (superseded BF16 dropped).
#[derive(Clone)]
pub(crate) enum QsaInputProj {
    Bf16 {
        q: Linear,
        k: Linear,
        v: Linear,
        index_qk: Linear,
        /// Concatenated `[q, k, v, index_qk]` backing tensor; the four linears above are zero-copy slices.
        qkv_idx: Linear,
    },
    QuantCat {
        qkv_idx: QuantizedLinear,
        q_rows: usize,
        k_rows: usize,
        v_rows: usize,
        idx_rows: usize,
    },
}

/// Sparse-attention weights.
#[derive(Clone)]
pub(crate) struct SparseAttention {
    pub input: QsaInputProj,
    pub o: DenseLinear,
    pub q_norm: Array,
    pub k_norm: Array,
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

/// Router and shared-expert input projections: either lossless BF16 or an
/// opt-in quantized shared-expert layout with superseded BF16 dropped.
#[derive(Clone)]
pub(crate) enum ExpertInputProj {
    Bf16 {
        gate: Linear,
        shared_gate: Linear,
        shared_up: Linear,
        shared_expert_gate: Linear,
        /// Concatenated `[gate, shared_gate, shared_up, shared_expert_gate]` backing
        /// tensor; the four individual linears above are zero-copy slices of it.
        proj_all: Linear,
    },
    SplitRouterBf16 {
        gate: Linear,
        /// Concatenated `[shared_gate, shared_up, shared_expert_gate]` affine W8.
        sgu_q: QuantizedLinear,
        shared_dim: usize,
    },
    Cat4W8 {
        /// Concatenated `[gate, shared_gate, shared_up, shared_expert_gate]` affine W8.
        proj_all_q: QuantizedLinear,
        num_experts: usize,
        shared_dim: usize,
    },
}

#[derive(Clone)]
pub(crate) struct ExpertBlock {
    pub input: ExpertInputProj,
    pub num_experts: usize,
    pub hidden_size: usize,
    pub shared_dim: usize,
    pub gate_proj: ExpertProjection,
    pub up_proj: ExpertProjection,
    pub down_proj: ExpertProjection,
    pub shared_down: DenseLinear,
}

#[derive(Clone)]
pub(crate) enum Mixer {
    GatedDelta(GatedDelta),
    SparseAttention(SparseAttention),
}

#[derive(Clone)]
pub(crate) struct Layer {
    pub attn_hc: HyperConnection,
    pub mlp_hc: HyperConnection,
    pub mixer: Mixer,
    pub experts: ExpertBlock,
    pub ple: Option<PerLayerEmbedding>,
}

#[derive(Clone)]
pub(crate) struct Weights {
    pub embed: Array,
    pub lm_head: DenseLinear,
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
    bits: i32,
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
    let mode = if bits == EXPERT_BITS_Q4 {
        QuantMode::Mxfp4
    } else {
        QuantMode::Mxfp8
    };
    let [packed, scales, _] = dense.quantize_mode(EXPERT_GROUP, bits, mode)?;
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
    bits: i32,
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
        let (p, s) = requantize_expert(stream, &weight, &scale, rows, cols, bits)?;
        packed.push(p);
        scales.push(s);
    }
    // Each expert quantizes as `[1, rows, cols]` with the last axis packed, so
    // concatenating along the leading axis yields `[experts, rows, cols/4]`
    // directly. No axis has to be dropped.
    let weight = Array::concat(&packed.iter().collect::<Vec<_>>(), 0)?;
    let scales = Array::concat(&scales.iter().collect::<Vec<_>>(), 0)?;
    let want_weight = [experts, rows, cols * bits as usize / 32];
    let want_scales = [experts, rows, cols / EXPONENT_GROUP];
    if weight.shape() != want_weight || scales.shape() != want_scales {
        return Err(Error::Other(format!(
            "stacked expert projection has shape {:?}/{:?}, expected {want_weight:?}/{want_scales:?}",
            weight.shape(),
            scales.shape()
        )));
    }
    stream.eval(&[weight.clone(), scales.clone()])?;
    Ok(ExpertProjection {
        weight,
        scales,
        bits,
    })
}

impl Weights {
    pub fn load(stream: &Stream, directory: &Path, config: &Config) -> Result<Self> {
        Self::load_with_quant(stream, directory, config, &QuantLaneConfig::default())
    }

    /// Load weights directly into the selected lane (`Default-Lossless` when
    /// `quant.is_off()`, or opt-in quantized). Superseded BF16 tensors are
    /// dropped immediately after quantization so both lanes are never resident
    /// simultaneously; Default-Lossless allocates zero quant buffers.
    pub fn load_with_quant(
        stream: &Stream,
        directory: &Path,
        config: &Config,
        quant: &QuantLaneConfig,
    ) -> Result<Self> {
        let t = &config.text;
        let reader = ShardReader::new(directory)?;
        let hidden = t.hidden_size;
        let hc_hidden = config.hc_hidden();
        let prefix = "model.language_model";
        let q_proj = quant.quantizes_projections();
        let q_full = quant.quantizes_full();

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
        let lm_head = {
            let lm_bf16 = take.linear("lm_head", t.vocab_size, hidden)?;
            if q_full {
                let q = QuantizedLinear::from_bf16(
                    stream,
                    &lm_bf16.weight,
                    quant.lm_group_size,
                    quant.lm_bits,
                )?;
                drop(lm_bf16);
                DenseLinear::Affine(q)
            } else {
                DenseLinear::Bf16(lm_bf16)
            }
        };

        let hyper = |take: &mut Take, base: &str, with_inject: bool| -> Result<HyperConnection> {
            let norm = take.norm(&format!("{base}.hc_norm.weight"), hc_hidden)?;
            let down = take.linear(&format!("{base}.input_mix_weight_down"), t.hc_lowrank, hc_hidden)?;
            let up = take.linear(&format!("{base}.input_mix_weight_up"), hc_hidden, t.hc_lowrank)?;
            let inject = if with_inject {
                Some(take.linear(
                    &format!("{base}.block_inject_weight"),
                    t.hc_count,
                    hc_hidden,
                )?)
            } else {
                None
            };
            if quant.hc_quant {
                let down_inj_w = match &inject {
                    Some(inj) => Array::concat(&[&down.weight, &inj.weight], 0)?,
                    None => down.weight.clone(),
                };
                drop((down, inject));
                let down_inj = QuantizedLinear::from_bf16(
                    stream,
                    &down_inj_w,
                    quant.hc_group_size,
                    quant.hc_bits,
                )?;
                drop(down_inj_w);
                let up_q = QuantizedLinear::from_bf16(
                    stream,
                    &up.weight,
                    quant.hc_group_size,
                    quant.hc_bits,
                )?;
                drop(up);
                Ok(HyperConnection {
                    norm,
                    proj: HcProjWeights::Quant {
                        down_inj,
                        up: up_q,
                        has_inject: with_inject,
                        down_rows: t.hc_lowrank,
                    },
                })
            } else {
                Ok(HyperConnection {
                    norm,
                    proj: HcProjWeights::Bf16 { down, up, inject },
                })
            }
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
                drop((q_w, k_w, v_w, idx_w));
                let o_bf16 = take.linear(&format!("{base}.self_attn.o_proj"), hidden, heads * head_dim)?;
                let (input, o) = if q_proj {
                    let q_in = QuantizedLinear::from_bf16(
                        stream,
                        &qkv_idx_w,
                        quant.proj_group_size,
                        quant.proj_bits,
                    )?;
                    drop(qkv_idx_w);
                    let q_o = QuantizedLinear::from_bf16(
                        stream,
                        &o_bf16.weight,
                        quant.proj_group_size,
                        quant.proj_bits,
                    )?;
                    drop(o_bf16);
                    (
                        QsaInputProj::QuantCat {
                            qkv_idx: q_in,
                            q_rows,
                            k_rows,
                            v_rows,
                            idx_rows,
                        },
                        DenseLinear::Affine(q_o),
                    )
                } else {
                    stream.eval(std::slice::from_ref(&qkv_idx_w))?;
                    let o1 = q_rows;
                    let o2 = o1 + k_rows;
                    let o3 = o2 + v_rows;
                    let o4 = o3 + idx_rows;
                    (
                        QsaInputProj::Bf16 {
                            // The query projection carries a fused output gate, so it is
                            // twice the head width.
                            q: Linear { weight: qkv_idx_w.slice_axis(0, 0, o1)? },
                            k: Linear { weight: qkv_idx_w.slice_axis(0, o1, o2)? },
                            v: Linear { weight: qkv_idx_w.slice_axis(0, o2, o3)? },
                            index_qk: Linear { weight: qkv_idx_w.slice_axis(0, o3, o4)? },
                            qkv_idx: Linear { weight: qkv_idx_w },
                        },
                        DenseLinear::Bf16(o_bf16),
                    )
                };
                Mixer::SparseAttention(SparseAttention {
                    input,
                    o,
                    q_norm: take.norm(&format!("{base}.self_attn.q_norm.weight"), head_dim)?,
                    k_norm: take.norm(&format!("{base}.self_attn.k_norm.weight"), head_dim)?,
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
                let b_lin = take.linear(
                    &format!("{base}.linear_attn.in_proj_b"),
                    t.linear_num_value_heads,
                    hidden,
                )?;
                let a_lin = take.linear(
                    &format!("{base}.linear_attn.in_proj_a"),
                    t.linear_num_value_heads,
                    hidden,
                )?;
                let out_bf16 = take.linear(&format!("{base}.linear_attn.out_proj"), hidden, value_dim)?;
                let (input, out) = if q_proj {
                    let qkv_zba_w = Array::concat(&[&qkv_w, &z_w, &b_lin.weight, &a_lin.weight], 0)?;
                    drop((qkv_w, z_w, b_lin, a_lin));
                    let q_in = QuantizedLinear::from_bf16(
                        stream,
                        &qkv_zba_w,
                        quant.proj_group_size,
                        quant.proj_bits,
                    )?;
                    drop(qkv_zba_w);
                    let q_out = QuantizedLinear::from_bf16(
                        stream,
                        &out_bf16.weight,
                        quant.proj_group_size,
                        quant.proj_bits,
                    )?;
                    drop(out_bf16);
                    (
                        GdnInputProj::QuantCat {
                            qkv_zba: q_in,
                            conv_dim,
                            value_dim,
                            num_v_heads: t.linear_num_value_heads,
                        },
                        DenseLinear::Affine(q_out),
                    )
                } else {
                    let qkv_z_w = Array::concat(&[&qkv_w, &z_w], 0)?;
                    drop((qkv_w, z_w));
                    stream.eval(std::slice::from_ref(&qkv_z_w))?;
                    (
                        GdnInputProj::Bf16 {
                            qkv: Linear { weight: qkv_z_w.slice_axis(0, 0, conv_dim)? },
                            z: Linear { weight: qkv_z_w.slice_axis(0, conv_dim, conv_dim + value_dim)? },
                            qkv_z: Linear { weight: qkv_z_w },
                            b: b_lin,
                            a: a_lin,
                        },
                        DenseLinear::Bf16(out_bf16),
                    )
                };
                Mixer::GatedDelta(GatedDelta {
                    input,
                    out,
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
            let expert_bits = quant.expert_bits;
            let gate_proj = stack_experts(
                stream, &reader, &mlp, "gate_proj", t.num_experts, inter, hidden, expert_bits,
            )?;
            let up_proj = stack_experts(
                stream, &reader, &mlp, "up_proj", t.num_experts, inter, hidden, expert_bits,
            )?;
            let down_proj = stack_experts(
                stream, &reader, &mlp, "down_proj", t.num_experts, hidden, inter, expert_bits,
            )?;
            let gate_w = take.bf16(&format!("{mlp}.gate.weight"), &[t.num_experts, hidden])?;
            let sg_w = take.bf16(&format!("{mlp}.shared_expert.gate_proj.weight"), &[shared, hidden])?;
            let su_w = take.bf16(&format!("{mlp}.shared_expert.up_proj.weight"), &[shared, hidden])?;
            let seg_w = take.bf16(&format!("{mlp}.shared_expert_gate.weight"), &[1, hidden])?;
            let sdown_bf16 = take.linear(&format!("{mlp}.shared_expert.down_proj"), hidden, shared)?;
            let (exp_input, shared_down) = if q_full {
                let sdown_q = QuantizedLinear::from_bf16(
                    stream,
                    &sdown_bf16.weight,
                    quant.shared_group_size,
                    8,
                )?;
                drop(sdown_bf16);
                let input = if quant.router_w8 {
                    let w_all = Array::concat(&[&gate_w, &sg_w, &su_w, &seg_w], 0)?;
                    drop((gate_w, sg_w, su_w, seg_w));
                    let proj_all_q = QuantizedLinear::from_bf16(
                        stream,
                        &w_all,
                        quant.shared_group_size,
                        8,
                    )?;
                    drop(w_all);
                    ExpertInputProj::Cat4W8 {
                        proj_all_q,
                        num_experts: t.num_experts,
                        shared_dim: shared,
                    }
                } else {
                    let sgu_w = Array::concat(&[&sg_w, &su_w, &seg_w], 0)?;
                    drop((sg_w, su_w, seg_w));
                    let sgu_q = QuantizedLinear::from_bf16(
                        stream,
                        &sgu_w,
                        quant.shared_group_size,
                        8,
                    )?;
                    drop(sgu_w);
                    ExpertInputProj::SplitRouterBf16 {
                        gate: Linear { weight: gate_w },
                        sgu_q,
                        shared_dim: shared,
                    }
                };
                (input, DenseLinear::Affine(sdown_q))
            } else {
                let w_all = Array::concat(&[&gate_w, &sg_w, &su_w, &seg_w], 0)?;
                drop((gate_w, sg_w, su_w, seg_w));
                stream.eval(std::slice::from_ref(&w_all))?;
                let s1 = t.num_experts;
                let s2 = s1 + shared;
                let s3 = s2 + shared;
                (
                    ExpertInputProj::Bf16 {
                        gate: Linear {
                            weight: w_all.slice_axis(0, 0, s1)?,
                        },
                        shared_gate: Linear {
                            weight: w_all.slice_axis(0, s1, s2)?,
                        },
                        shared_up: Linear {
                            weight: w_all.slice_axis(0, s2, s3)?,
                        },
                        shared_expert_gate: Linear {
                            weight: w_all.slice_axis(0, s3, s3 + 1)?,
                        },
                        proj_all: Linear { weight: w_all },
                    },
                    DenseLinear::Bf16(sdown_bf16),
                )
            };
            let experts = ExpertBlock {
                input: exp_input,
                num_experts: t.num_experts,
                hidden_size: hidden,
                shared_dim: shared,
                gate_proj,
                up_proj,
                down_proj,
                shared_down,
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

    /// Build a quantized view over an already-loaded BF16 `Weights`, sharing
    /// `embed`, MXFP8 routed experts, host `Arc` PLE shards, and norms while
    /// replacing only the selected lane's dense weights with quantized buffers.
    pub fn quantize_from_bf16(
        &self,
        stream: &Stream,
        config: &Config,
        quant: &QuantLaneConfig,
    ) -> Result<Self> {
        if quant.is_off() {
            return Ok(self.clone());
        }
        if quant.quantizes_routed_experts() {
            // This view shares the already-loaded routed experts, which are
            // 8-bit. Silently sharing them under a 4-bit preset would run a
            // different lane than the one that was asked for.
            return Err(Error::Contract(
                "a 4-bit routed-expert preset must be loaded with load_with_quant",
            ));
        }
        let t = &config.text;
        let q_proj = quant.quantizes_projections();
        let q_full = quant.quantizes_full();
        let lm_head = if q_full {
            let bf16 = self
                .lm_head
                .as_bf16()
                .ok_or_else(|| Error::Contract("quantize_from_bf16 expects BF16 lm_head"))?;
            DenseLinear::Affine(QuantizedLinear::from_bf16(
                stream,
                &bf16.weight,
                quant.lm_group_size,
                quant.lm_bits,
            )?)
        } else {
            self.lm_head.clone()
        };
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let mixer = match &layer.mixer {
                Mixer::GatedDelta(g) => {
                    let (input, out) = if q_proj {
                        let GdnInputProj::Bf16 { qkv_z, b, a, .. } = &g.input else {
                            return Err(Error::Contract("quantize_from_bf16 expects BF16 GDN"));
                        };
                        let qkv_zba_w = Array::concat(&[&qkv_z.weight, &b.weight, &a.weight], 0)?;
                        let q_in = QuantizedLinear::from_bf16(
                            stream,
                            &qkv_zba_w,
                            quant.proj_group_size,
                            quant.proj_bits,
                        )?;
                        drop(qkv_zba_w);
                        let out_bf16 = g
                            .out
                            .as_bf16()
                            .ok_or_else(|| Error::Contract("quantize_from_bf16 expects BF16 GDN out"))?;
                        let q_out = QuantizedLinear::from_bf16(
                            stream,
                            &out_bf16.weight,
                            quant.proj_group_size,
                            quant.proj_bits,
                        )?;
                        (
                            GdnInputProj::QuantCat {
                                qkv_zba: q_in,
                                conv_dim: config.conv_dim(),
                                value_dim: config.value_dim(),
                                num_v_heads: t.linear_num_value_heads,
                            },
                            DenseLinear::Affine(q_out),
                        )
                    } else {
                        (g.input.clone(), g.out.clone())
                    };
                    Mixer::GatedDelta(GatedDelta {
                        input,
                        out,
                        conv: g.conv.clone(),
                        a_log: g.a_log.clone(),
                        dt_bias: g.dt_bias.clone(),
                        norm: g.norm.clone(),
                    })
                }
                Mixer::SparseAttention(a) => {
                    let (input, o) = if q_proj {
                        let QsaInputProj::Bf16 {
                            q,
                            k,
                            v,
                            index_qk,
                            qkv_idx,
                        } = &a.input
                        else {
                            return Err(Error::Contract("quantize_from_bf16 expects BF16 QSA"));
                        };
                        let q_in = QuantizedLinear::from_bf16(
                            stream,
                            &qkv_idx.weight,
                            quant.proj_group_size,
                            quant.proj_bits,
                        )?;
                        let o_bf16 = a
                            .o
                            .as_bf16()
                            .ok_or_else(|| Error::Contract("quantize_from_bf16 expects BF16 QSA o"))?;
                        let q_o = QuantizedLinear::from_bf16(
                            stream,
                            &o_bf16.weight,
                            quant.proj_group_size,
                            quant.proj_bits,
                        )?;
                        (
                            QsaInputProj::QuantCat {
                                qkv_idx: q_in,
                                q_rows: q.weight.shape()[0],
                                k_rows: k.weight.shape()[0],
                                v_rows: v.weight.shape()[0],
                                idx_rows: index_qk.weight.shape()[0],
                            },
                            DenseLinear::Affine(q_o),
                        )
                    } else {
                        (a.input.clone(), a.o.clone())
                    };
                    Mixer::SparseAttention(SparseAttention {
                        input,
                        o,
                        q_norm: a.q_norm.clone(),
                        k_norm: a.k_norm.clone(),
                        index_q_norm: a.index_q_norm.clone(),
                        index_k_norm: a.index_k_norm.clone(),
                    })
                }
            };

            let experts = if q_full {
                let ExpertInputProj::Bf16 {
                    gate,
                    shared_gate,
                    shared_up,
                    shared_expert_gate,
                    proj_all,
                } = &layer.experts.input
                else {
                    return Err(Error::Contract("quantize_from_bf16 expects BF16 experts"));
                };
                let sdown_bf16 = layer
                    .experts
                    .shared_down
                    .as_bf16()
                    .ok_or_else(|| Error::Contract("quantize_from_bf16 expects BF16 shared_down"))?;
                let sdown_q = QuantizedLinear::from_bf16(
                    stream,
                    &sdown_bf16.weight,
                    quant.shared_group_size,
                    8,
                )?;
                let input = if quant.router_w8 {
                    let proj_all_q = QuantizedLinear::from_bf16(
                        stream,
                        &proj_all.weight,
                        quant.shared_group_size,
                        8,
                    )?;
                    ExpertInputProj::Cat4W8 {
                        proj_all_q,
                        num_experts: layer.experts.num_experts,
                        shared_dim: layer.experts.shared_dim,
                    }
                } else {
                    let sgu_w = Array::concat(
                        &[&shared_gate.weight, &shared_up.weight, &shared_expert_gate.weight],
                        0,
                    )?;
                    let sgu_q = QuantizedLinear::from_bf16(
                        stream,
                        &sgu_w,
                        quant.shared_group_size,
                        8,
                    )?;
                    drop(sgu_w);
                    ExpertInputProj::SplitRouterBf16 {
                        gate: gate.clone(),
                        sgu_q,
                        shared_dim: layer.experts.shared_dim,
                    }
                };
                ExpertBlock {
                    input,
                    num_experts: layer.experts.num_experts,
                    hidden_size: layer.experts.hidden_size,
                    shared_dim: layer.experts.shared_dim,
                    gate_proj: layer.experts.gate_proj.clone(),
                    up_proj: layer.experts.up_proj.clone(),
                    down_proj: layer.experts.down_proj.clone(),
                    shared_down: DenseLinear::Affine(sdown_q),
                }
            } else {
                layer.experts.clone()
            };

            let (attn_hc, mlp_hc) = if quant.hc_quant {
                (
                    layer
                        .attn_hc
                        .quantize_from_bf16(stream, quant.hc_bits, quant.hc_group_size)?,
                    layer
                        .mlp_hc
                        .quantize_from_bf16(stream, quant.hc_bits, quant.hc_group_size)?,
                )
            } else {
                (layer.attn_hc.clone(), layer.mlp_hc.clone())
            };

            layers.push(Layer {
                attn_hc,
                mlp_hc,
                mixer,
                experts,
                ple: layer.ple.clone(),
            });
        }
        let mixer_hc = if quant.hc_quant {
            self.mixer
                .quantize_from_bf16(stream, quant.hc_bits, quant.hc_group_size)?
        } else {
            self.mixer.clone()
        };
        Ok(Self {
            embed: self.embed.clone(),
            lm_head,
            mixer: mixer_hc,
            layers,
        })
    }

    /// Count resident opt-in quantized projection tensors (must be 0 on Default-Lossless).
    pub fn quant_buffer_count(&self) -> usize {
        let mut n = usize::from(self.lm_head.is_quantized()) + self.mixer.quant_buffer_count();
        for layer in &self.layers {
            n += layer.attn_hc.quant_buffer_count() + layer.mlp_hc.quant_buffer_count();
            match &layer.mixer {
                Mixer::GatedDelta(g) => {
                    if matches!(g.input, GdnInputProj::QuantCat { .. }) {
                        n += 1;
                    }
                    n += usize::from(g.out.is_quantized());
                }
                Mixer::SparseAttention(a) => {
                    if matches!(a.input, QsaInputProj::QuantCat { .. }) {
                        n += 1;
                    }
                    n += usize::from(a.o.is_quantized());
                }
            }
            if !matches!(layer.experts.input, ExpertInputProj::Bf16 { .. }) {
                n += 1;
            }
            n += usize::from(layer.experts.shared_down.is_quantized());
            if layer.experts.gate_proj.is_q4() {
                n += 3;
            }
        }
        n
    }

    /// Total resident bytes held by opt-in quantized dense buffers (0 on Default-Lossless).
    pub fn quant_bytes(&self) -> usize {
        let mut bytes = self.lm_head.quant_bytes() + self.mixer.quant_bytes();
        for layer in &self.layers {
            bytes += layer.attn_hc.quant_bytes() + layer.mlp_hc.quant_bytes();
            match &layer.mixer {
                Mixer::GatedDelta(g) => {
                    if let GdnInputProj::QuantCat { qkv_zba, .. } = &g.input {
                        bytes += qkv_zba.nbytes();
                    }
                    bytes += g.out.quant_bytes();
                }
                Mixer::SparseAttention(a) => {
                    if let QsaInputProj::QuantCat { qkv_idx, .. } = &a.input {
                        bytes += qkv_idx.nbytes();
                    }
                    bytes += a.o.quant_bytes();
                }
            }
            match &layer.experts.input {
                ExpertInputProj::Bf16 { .. } => {}
                ExpertInputProj::SplitRouterBf16 { sgu_q, .. } => bytes += sgu_q.nbytes(),
                ExpertInputProj::Cat4W8 { proj_all_q, .. } => bytes += proj_all_q.nbytes(),
            }
            bytes += layer.experts.shared_down.quant_bytes();
            if layer.experts.gate_proj.is_q4() {
                bytes += layer.experts.gate_proj.nbytes()
                    + layer.experts.up_proj.nbytes()
                    + layer.experts.down_proj.nbytes();
            }
        }
        bytes
    }

    /// Resident bytes of the routed-expert stacks, by projection.
    #[allow(dead_code)]
    pub fn routed_expert_bytes(&self) -> (usize, usize, usize) {
        self.layers
            .iter()
            .fold((0, 0, 0), |(g, u, d), layer| {
                (
                    g + layer.experts.gate_proj.nbytes(),
                    u + layer.experts.up_proj.nbytes(),
                    d + layer.experts.down_proj.nbytes(),
                )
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
