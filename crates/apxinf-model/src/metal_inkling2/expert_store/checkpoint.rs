//! Metadata-only preflight for the converted Small text layout.

use super::{StreamingInfo, EXPERTS};
use crate::metal_inkling2::config::{Config, QuantSpec};
use apxinf_core::{Error, Result};
use apxinf_mlx::{FileRows, MlxDType, QuantMode};
use serde::{
    de::{MapAccess, Visitor},
    Deserialize, Deserializer,
};
use std::{
    collections::HashMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

// A normal map deserializer silently replaces duplicate tensor names.
struct Header;
impl<'de> Visitor<'de> for Header {
    type Value = HashMap<String, TensorInfo>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a SafeTensors header")
    }

    fn visit_map<M: MapAccess<'de>>(
        self,
        mut map: M,
    ) -> std::result::Result<Self::Value, M::Error> {
        let mut tensors = HashMap::new();
        while let Some(name) = map.next_key::<String>()? {
            if name == "__metadata__" {
                map.next_value::<serde::de::IgnoredAny>()?;
            } else if tensors
                .insert(name.clone(), map.next_value::<TensorInfo>()?)
                .is_some()
            {
                return Err(serde::de::Error::custom(format!("duplicate tensor {name}")));
            }
        }
        Ok(tensors)
    }
}

fn read_header(path: &Path, file: usize, tensors: &mut HashMap<String, FileRows>) -> Result<()> {
    let mut input = File::open(path)?;
    let size = input.metadata()?.len() as usize;
    let mut prefix = [0; 8];
    input.read_exact(&mut prefix)?;
    let length = u64::from_le_bytes(prefix) as usize;
    if length > 4 * 1024 * 1024 || length > size.saturating_sub(8) {
        return Err(Error::Contract("invalid Small SafeTensors header size"));
    }
    let mut bytes = vec![0; length];
    input.read_exact(&mut bytes)?;
    let mut parser = serde_json::Deserializer::from_slice(&bytes);
    let entries = parser
        .deserialize_map(Header)
        .and_then(|entries| parser.end().map(|_| entries))
        .map_err(|e| Error::Other(format!("invalid SafeTensors header: {e}")))?;
    let base = 8 + length;
    let mut intervals = Vec::with_capacity(entries.len());
    for (name, info) in entries {
        let dtype = match info.dtype.as_str() {
            "BF16" => MlxDType::BF16,
            "F32" => MlxDType::F32,
            "U32" => MlxDType::U32,
            "U8" => MlxDType::U8,
            _ => return Err(Error::Other(format!("unsupported dtype for {name}"))),
        };
        let [start, end] = info.data_offsets;
        let bytes = info
            .shape
            .iter()
            .try_fold(dtype.size_in_bytes(), |n, &v| n.checked_mul(v));
        if start >= end || end > size - base || bytes != Some(end - start) {
            return Err(Error::Other(format!("invalid byte range for {name}")));
        }
        intervals.push((start, end));
        let field = FileRows {
            file,
            offset: base + start,
            shape: info.shape,
            dtype,
        };
        if tensors.insert(name.clone(), field).is_some() {
            return Err(Error::Other(format!("duplicate tensor {name}")));
        }
    }
    intervals.sort_unstable();
    let mut cursor = 0;
    for (start, end) in intervals {
        if start != cursor {
            return Err(Error::Contract("overlapping or missing SafeTensors bytes"));
        }
        cursor = end;
    }
    if cursor != size - base {
        return Err(Error::Contract("incomplete SafeTensors index"));
    }
    Ok(())
}

pub(super) struct Layer {
    pub fields: Vec<FileRows>,
    pub spec: QuantSpec,
}

pub(super) struct Layout {
    pub paths: Vec<PathBuf>,
    pub resident: Vec<(String, FileRows)>,
    pub layers: Vec<Layer>,
    pub info: StreamingInfo,
}

pub(crate) fn validate_config(config: &Config) -> Result<()> {
    let t = &config.text_config;
    if config.model_type != "inkling2"
        || !config.is_mlx_quantized()
        || t.loop_config.is_some()
        || t.num_hidden_layers != 48
        || t.hidden_size != 4608
        || t.intermediate_size != 2304
        || t.n_routed_experts != EXPERTS
        || t.num_experts_per_tok != 8
        || t.n_shared_experts != 0
        || t.vocab_size != 201024
        || t.num_attention_heads != 48
        || t.num_key_value_heads != 8
        || t.head_dim != 128
        || t.swa_num_attention_heads.unwrap_or(48) != 48
        || t.swa_num_key_value_heads.unwrap_or(8) != 8
        || t.swa_head_dim.unwrap_or(128) != 128
        || t.d_rel != 16
        || t.rel_extent != 1024
        || t.sconv_kernel_size != 4
        || t.n_layers_per_attn_res_block != 6
        || t.sliding_window_size != 1024
        || !t.attn_res_normalize_values
        || !t.use_value_norm_no_gamma
        || config.unpadded_vocab_size() > t.vocab_size
        || config.eos_token_id as usize >= config.unpadded_vocab_size()
        || !t.use_gate_bias
    {
        return Err(Error::Contract(
            "oq4e-stream requires the non-looped Inkling-2-Small oQ4e text layout",
        ));
    }
    Ok(())
}

// Select the resident inventory by name and shape. In particular, a misspelled
// or extra expert tensor must never fall through to an eager resident load.
struct Index {
    remaining: HashMap<String, FileRows>,
    fixed: Vec<(String, FileRows)>,
}

impl Index {
    fn take(&mut self, key: &str, dtype: MlxDType, shape: &[usize]) -> Result<FileRows> {
        let t = self
            .remaining
            .remove(key)
            .ok_or_else(|| Error::Other(format!("missing Small tensor {key}")))?;
        if t.dtype != dtype || t.shape != shape {
            return Err(Error::Other(format!("unexpected dtype or shape for {key}")));
        }
        Ok(t)
    }

    fn fixed(&mut self, key: &str, dtype: MlxDType, shape: &[usize]) -> Result<()> {
        let tensor = self.take(key, dtype, shape)?;
        self.fixed.push((key.into(), tensor));
        Ok(())
    }

    fn linear(&mut self, config: &Config, key: &str, n: usize, k: usize, group: i32) -> Result<()> {
        let q8 = QuantSpec {
            mode: QuantMode::Affine,
            bits: 8,
            group_size: group,
        };
        if config.quant_spec_for(key)? != Some(q8) {
            return Err(Error::Other(format!(
                "expected affine Q8/g{group} for {key}"
            )));
        }
        self.fixed(&format!("{key}.weight"), MlxDType::U32, &[n, k / 4])?;
        for part in ["scales", "biases"] {
            self.fixed(
                &format!("{key}.{part}"),
                MlxDType::BF16,
                &[n, k / group as usize],
            )?;
        }
        Ok(())
    }

    fn layer(&mut self, config: &Config, i: usize) -> Result<Layer> {
        use MlxDType::{BF16, F32};
        let t = &config.text_config;
        let (h, f) = (t.hidden_size, t.intermediate_size);
        let p = format!("model.layers.{i}");
        let sliding = config.is_sliding(i);
        if i != 0 {
            self.fixed(
                &format!("{p}.attn_input.query"),
                F32,
                &[if sliding { 1 } else { 3 }, h],
            )?;
        }
        self.fixed(&format!("{p}.mlp_input.query"), F32, &[1, h])?;
        self.fixed(&format!("{p}.mlp_norm.weight"), BF16, &[h])?;
        self.fixed(&format!("{p}.mlp.router_weight"), F32, &[EXPERTS, h])?;
        self.fixed(&format!("{p}.mlp.router_bias"), F32, &[EXPERTS])?;
        for part in ["attn_conv", "mlp_conv"] {
            self.fixed(&format!("{p}.{part}"), BF16, &[h, 4])?;
        }
        let q = t.num_attention_heads * t.head_dim;
        let kv = t.num_key_value_heads * t.head_dim;
        // Q, relative features, attention gate and per-head scaling.
        let query_rows = 2 * q + t.num_attention_heads * (t.d_rel + 1);
        let dynamic_kv_rows = kv + t.num_key_value_heads * t.sconv_kernel_size;
        self.fixed(
            &format!("{p}.attn.q_scale"),
            BF16,
            &[t.num_attention_heads, t.head_dim],
        )?;
        self.fixed(
            &format!("{p}.attn.r_scale"),
            BF16,
            &[t.num_attention_heads, t.d_rel],
        )?;
        self.fixed(
            &format!("{p}.attn.rel_proj"),
            BF16,
            &[t.d_rel, t.rel_extent],
        )?;
        self.linear(config, &format!("{p}.attn.o_proj"), h, q, 128)?;
        if sliding {
            self.fixed(&format!("{p}.attn_norm.weight"), BF16, &[h])?;
            self.linear(
                config,
                &format!("{p}.attn.in_proj"),
                query_rows + 2 * kv,
                h,
                128,
            )?;
            for part in ["k_conv", "v_conv"] {
                self.fixed(&format!("{p}.attn.{part}"), BF16, &[kv, 4])?;
            }
        } else {
            for (part, n) in [
                ("q", query_rows),
                ("k", dynamic_kv_rows),
                ("v", dynamic_kv_rows),
            ] {
                self.fixed(&format!("{p}.{part}_input_norm.weight"), BF16, &[h])?;
                self.linear(config, &format!("{p}.attn.{part}_proj"), n, h, 128)?;
            }
            for part in ["k_static", "v_static"] {
                self.fixed(&format!("{p}.attn.{part}"), BF16, &[4, kv])?;
            }
        }
        self.projections(config, i, h, f)
    }

    fn projections(&mut self, config: &Config, i: usize, h: usize, f: usize) -> Result<Layer> {
        use MlxDType::{BF16, F32, U32, U8};
        let mut fields = Vec::new();
        let spec = if i < 40 {
            QuantSpec::NVFP4
        } else {
            QuantSpec::AFFINE_Q4_G64
        };
        for (part, n, k) in [("w13", 2 * f, h), ("w2", h, f)] {
            let key = format!("model.layers.{i}.mlp.experts.{part}");
            if config.quant_spec_for(&key)? != Some(spec) {
                return Err(Error::Other(format!(
                    "unsupported Small quantization for {key}"
                )));
            }
            fields.push(self.take(&format!("{key}.weight"), U32, &[EXPERTS, n, k / 8])?);
            let shape = [EXPERTS, n, k / spec.group_size as usize];
            if spec == QuantSpec::NVFP4 {
                fields.push(self.take(&format!("{key}.scales"), U8, &shape)?);
                self.fixed(&format!("{key}.global_scale"), F32, &[EXPERTS])?;
            } else {
                for suffix in ["scales", "biases"] {
                    fields.push(self.take(&format!("{key}.{suffix}"), BF16, &shape)?);
                }
            }
        }
        Ok(Layer { fields, spec })
    }
}

fn bytes(t: &FileRows) -> usize {
    // Products have already been checked against the corresponding file.
    t.dtype.size_in_bytes() * t.shape.iter().product::<usize>()
}

impl Layout {
    pub fn scan(dir: &Path, config: &Config) -> Result<Self> {
        validate_config(config)?;
        let paths = apxinf_loader::safetensors::safetensors_files(dir).map_err(Error::Other)?;
        let mut remaining = HashMap::new();
        for (file, path) in paths.iter().enumerate() {
            read_header(path, file, &mut remaining)?;
        }
        remaining.retain(|k, _| !k.starts_with("model.visual.") && !k.starts_with("vision_tower."));
        let mut index = Index {
            remaining,
            fixed: Vec::new(),
        };
        let t = &config.text_config;
        for part in ["model.embed", "lm_head"] {
            index.linear(config, part, t.vocab_size, t.hidden_size, 64)?;
        }
        for part in ["model.embed_norm.weight", "model.norm.weight"] {
            index.fixed(part, MlxDType::BF16, &[t.hidden_size])?;
        }
        index.fixed(
            "model.final_input.query",
            MlxDType::F32,
            &[1, t.hidden_size],
        )?;
        let layers = (0..t.num_hidden_layers)
            .map(|i| index.layer(config, i))
            .collect::<Result<Vec<_>>>()?;
        if let Some(name) = index.remaining.keys().next() {
            return Err(Error::Other(format!("unexpected Small text tensor {name}")));
        }
        let info = StreamingInfo {
            shards: paths.len(),
            resident_bytes: index.fixed.iter().map(|(_, t)| bytes(t)).sum(),
            expert_bytes: layers.iter().flat_map(|l| &l.fields).map(bytes).sum(),
        };
        index
            .fixed
            .sort_unstable_by_key(|(_, t)| (t.file, t.offset));
        Ok(Self {
            paths,
            resident: index.fixed,
            layers,
            info,
        })
    }
}

#[cfg(test)]
mod tests;
