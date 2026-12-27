// SPDX-License-Identifier: Apache-2.0
//! Checked, read-only GR00T SM89 pack. The model stores packed INT8 tiles,
//! I64 indices and F64 bounds alongside BF16 and FP8 tensors. Preserve their
//! exact storage instead of applying a floating-point checkpoint conversion.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use apxinf_core::{Error, Result};
use apxinf_loader::MappedFile;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::backend::{Array, CudaBuffer, CudaContext, Element};
use super::MODEL_TYPE;

// Sorted "name|safetensors dtype|comma-separated dimensions\n" for format 1.
// This checks the full ABI (including unused-by-this-request layers), not values.
const SCHEMA: &str = "ba0f30cb9e7e612bd357a6735cb019e8cc737cd395974d4111e4cdfa322c53a6";

#[derive(Deserialize)]
struct Config {
    model_type: String,
    format_version: u32,
    embodiment: String,
    num_inference_timesteps: usize,
    weights_sha256: String,
    tokenizer_sha256: String,
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn invalid(detail: impl std::fmt::Display) -> Error {
    Error::Other(format!("invalid UltraFast GR00T pack: {detail}"))
}

fn element(name: &str) -> Result<Element> {
    match name {
        "F8_E4M3" => Ok(Element::E4M3),
        "BF16" => Ok(Element::Bf16),
        "I8" => Ok(Element::I8),
        "I32" => Ok(Element::I32),
        "I64" => Ok(Element::I64),
        "F32" => Ok(Element::F32),
        "F64" => Ok(Element::F64),
        _ => Err(invalid(format!("unsupported dtype {name}"))),
    }
}

type Index = BTreeMap<String, Entry>;

fn index(bytes: &[u8]) -> Result<(Index, &[u8])> {
    let prefix: [u8; 8] = bytes
        .get(..8)
        .ok_or_else(|| invalid("truncated file"))?
        .try_into()
        .map_err(invalid)?;
    let header = usize::try_from(u64::from_le_bytes(prefix)).map_err(invalid)?;
    if header == 0 || header > 1 << 20 || header + 8 > bytes.len() {
        return Err(invalid("bad header length"));
    }
    let entries: Index = serde_json::from_slice(&bytes[8..8 + header]).map_err(invalid)?;
    let data = &bytes[8 + header..];
    let mut schema = Sha256::new();
    let mut ranges = Vec::with_capacity(entries.len());
    for (name, e) in &entries {
        let [start, end] = e.data_offsets;
        let width = element(&e.dtype)?.bytes();
        let size = e.shape.iter().copied().try_fold(width, usize::checked_mul);
        if start >= end
            || end > data.len()
            || size != Some(end - start)
            || name.contains(['|', '\n'])
            || e.shape.is_empty()
        {
            return Err(invalid(format!("bad extent for {name}")));
        }
        ranges.push((start, end));
        let dims = e
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        schema.update(format!("{name}|{}|{dims}\n", e.dtype));
    }
    ranges.sort_unstable();
    let mut cursor = 0;
    for (start, end) in ranges {
        if start != cursor {
            return Err(invalid("gaps or overlapping tensors"));
        }
        cursor = end;
    }
    if cursor != data.len() || format!("{:x}", schema.finalize()) != SCHEMA {
        return Err(invalid("unexpected format-1 tensor names, shapes or types"));
    }
    Ok((entries, data))
}

fn checked_file(path: &Path, digest: &str) -> Result<MappedFile> {
    let file = MappedFile::open(path).map_err(invalid)?;
    if format!("{:x}", Sha256::digest(file.as_ref())) != digest {
        return Err(invalid(format!("checksum mismatch for {}", path.display())));
    }
    Ok(file)
}

pub(super) struct Weights(HashMap<String, Array>);

impl Weights {
    pub fn load(ctx: &CudaContext, path: &Path) -> Result<Self> {
        let config: Config =
            serde_json::from_slice(&std::fs::read(path.join("config.json")).map_err(invalid)?)
                .map_err(invalid)?;
        if config.model_type != MODEL_TYPE
            || config.format_version != 1
            || config.embodiment != "libero_sim"
            || config.num_inference_timesteps != 4
        {
            return Err(invalid("expected format-1 LIBERO-10 pack with four steps"));
        }
        checked_file(&path.join("tokenizer.json"), &config.tokenizer_sha256)?;
        let file = checked_file(&path.join("model.safetensors"), &config.weights_sha256)?;
        let (entries, data) = index(file.as_ref())?;
        let mut arrays = HashMap::with_capacity(entries.len());
        for (name, e) in entries {
            // Format 1 includes a lookup table for the exact GELU. Validate
            // the pack as before, but the shared pointwise op needs no table.
            if name == "exact_gelu" {
                continue;
            }
            let [start, end] = e.data_offsets;
            let raw = &data[start..end];
            if name == "image_index" {
                let expected: Vec<u8> = (4i64..68)
                    .chain(70..134)
                    .flat_map(i64::to_le_bytes)
                    .collect();
                if raw != expected {
                    return Err(invalid("incorrect image positions"));
                }
            }
            let buf = CudaBuffer::alloc(raw.len(), ctx.device_id()).map_err(Error::Cuda)?;
            buf.copy_from_host_on(raw, ctx.stream())
                .map_err(Error::Cuda)?;
            arrays.insert(name, Array::dense(buf, element(&e.dtype)?, &e.shape)?);
        }
        Ok(Self(arrays))
    }

    pub fn get(&self, key: &str) -> Result<&Array> {
        self.0
            .get(key)
            .ok_or_else(|| invalid(format!("missing tensor {key}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_packed_layouts() {
        for f in [
            b"".as_slice(),
            &[255; 8],
            &[0; 8],
            &[1, 0, 0, 0, 0, 0, 0, 0],
        ] {
            assert!(index(f).is_err());
        }
        for header in [
            r#"{"x":{"dtype":"I8","shape":[8],"data_offsets":[0,7]}}"#,
            r#"{"x":{"dtype":"I64","shape":[18446744073709551615],"data_offsets":[0,8]}}"#,
            r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"y":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
            r#"{"x":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#,
        ] {
            let mut buf = (header.len() as u64).to_le_bytes().to_vec();
            buf.extend(header.as_bytes());
            buf.extend([0; 8]);
            assert!(index(&buf).is_err());
        }
    }
}
