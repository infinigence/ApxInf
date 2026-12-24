//! Host checkpoint storage and strict source validation. No device computation.
use apxinf_core::{DType, Error, Result, Tensor};
use std::{collections::HashMap, path::Path};
pub(super) struct Store {
    tensors: HashMap<String, Tensor>,
    /// Set by [`Store::synthetic`]: every tensor is generated on demand from a
    /// name-derived stream instead of being read from a checkpoint.
    synthetic_seed: Option<u64>,
}
impl Store {
    pub(super) fn new(path: &Path) -> Result<Self> {
        let (tensors, _) = apxinf_loader::safetensors::load_native_path(path)
            .map_err(|e| Error::Other(format!("load {}: {e}", path.display())))?;
        Ok(Self {
            tensors,
            synthetic_seed: None,
        })
    }

    /// Deterministic synthetic tensors for checkpoint-free benchmarks.
    pub(super) fn synthetic(seed: u64) -> Self {
        Self {
            tensors: HashMap::new(),
            synthetic_seed: Some(seed),
        }
    }
    pub(super) fn take(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        if let Some(seed) = self.synthetic_seed {
            // Name-derived streams keep initialization independent of load order.
            let stream = name.bytes().fold(0xcbf29ce484222325u64, |hash, byte| {
                (hash ^ byte as u64).wrapping_mul(0x100000001b3)
            });
            let key = apxinf_core::RngKey::new(seed, stream, 0);
            let normalised = name.contains("norm") || name.ends_with("gamma");
            let fan_in = shape[1..].iter().product::<usize>().max(1) as f32;
            let scale = if shape.len() >= 2 { 0.1 / fan_in.sqrt() } else { 0.01 };
            let values: Vec<_> = (0..shape.iter().product::<usize>())
                .map(|index| {
                    let random = (2.0 * apxinf_core::uniform_f32(key, index as u64) - 1.0) * scale;
                    half::bf16::from_f32(if normalised { 1.0 + random } else { random })
                })
                .collect();
            return Tensor::from_bf16(shape.to_vec(), &values);
        }
        let tensor = self
            .tensors
            .remove(name)
            .ok_or_else(|| Error::Other(format!("missing Cosmos3-Edge weight {name}")))?;
        if tensor.dtype() != DType::BF16 || tensor.shape().dims() != shape {
            return Err(Error::Other(format!(
                "Cosmos3-Edge weight {name}: expected BF16 {shape:?}, got {} {:?}",
                tensor.dtype(),
                tensor.shape().dims()
            )));
        }
        if tensor.as_bf16()?.iter().any(|x| !x.to_f32().is_finite()) {
            return Err(Error::Other(format!(
                "nonfinite Cosmos3-Edge weight {name}"
            )));
        }
        Ok(tensor)
    }

    pub(super) fn finish(self) -> Result<()> {
        if !self.tensors.is_empty() {
            let mut names: Vec<_> = self.tensors.into_keys().collect();
            names.sort();
            return Err(Error::Other(format!(
                "unexpected Cosmos3-Edge weights: {names:?}"
            )));
        }
        Ok(())
    }
}
