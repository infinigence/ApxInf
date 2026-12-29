//! Lazy-upload weight store for the converted Whisper checkpoint.

use std::collections::HashMap;
use std::path::Path;

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::{transfers, CudaContext as Context};

/// Dtype of every tensor in the converted checkpoint.
pub const DTYPE: DType = DType::F16;

pub struct Weights {
    host: HashMap<String, Tensor>,
    device: HashMap<String, Tensor>,
}

impl Weights {
    pub fn load(directory: &Path) -> Result<Self> {
        let mut host = HashMap::new();
        for name in ["encoder", "decoder", "frontend"] {
            let path = directory.join(format!("{name}.safetensors"));
            let (tensors, _) = apxinf_loader::safetensors::load_native_path(&path)
                .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))?;
            host.extend(tensors);
        }
        Ok(Self {
            host,
            device: HashMap::new(),
        })
    }

    /// Borrow the host tensor for a lazy upload after validating its dtype.
    /// The host entry stays in place until the device upload succeeds, so a
    /// failed dtype check or H2D transfer can be retried.
    fn host_for_upload(&self, key: &str) -> Result<&Tensor> {
        let host = self
            .host
            .get(key)
            .ok_or_else(|| Error::Other(format!("missing whisper weight {key}")))?;
        validate_weight_dtype(key, host.dtype())?;
        Ok(host)
    }

    /// Upload a tensor once and return a shallow clone of the device tensor.
    pub fn get(&mut self, ctx: &Context, key: &str) -> Result<Tensor> {
        if let Some(tensor) = self.device.get(key) {
            return Ok(tensor.clone());
        }
        let device = {
            let host = self.host_for_upload(key)?;
            // Stream-ordered: every consumer launches on the context's non-blocking
            // stream, so a legacy-default-stream copy is unordered against it (#219 P1).
            transfers::to_cuda_on(ctx, host)?
        };
        self.host.remove(key);
        self.device.insert(key.to_owned(), device.clone());
        Ok(device)
    }

    /// Upload `key` multiplied by `scale`, cached under its own entry. The
    /// unscaled tensor stays available, so both A/B arms read one checkpoint.
    pub fn get_scaled(&mut self, ctx: &Context, key: &str, scale: f32) -> Result<Tensor> {
        let cache_key = format!("{key}#x{scale}");
        if let Some(tensor) = self.device.get(&cache_key) {
            return Ok(tensor.clone());
        }
        let source = self.get(ctx, key)?;
        let dims = source.shape().dims().to_vec();
        let mut scaled = ctx.allocate_output(apxinf_core::Shape::new(dims), DTYPE)?;
        transfers::copy_cuda_to_cuda(ctx, &source, &scaled)?;
        apxinf_cuda_new::whisper_scale(ctx, &mut scaled, scale)?;
        self.device.insert(cache_key, scaled.clone());
        Ok(scaled)
    }

    pub fn get_optional(&mut self, ctx: &Context, key: &str) -> Result<Option<Tensor>> {
        if self.host.contains_key(key) || self.device.contains_key(key) {
            self.get(ctx, key).map(Some)
        } else {
            Ok(None)
        }
    }

    pub fn has(&self, key: &str) -> bool {
        self.host.contains_key(key) || self.device.contains_key(key)
    }

    /// Read a host tensor without uploading it (used for small constants).
    pub fn host_clone(&self, key: &str) -> Result<Tensor> {
        self.host
            .get(key)
            .cloned()
            .ok_or_else(|| Error::Other(format!("missing whisper weight {key}")))
    }
}

fn validate_weight_dtype(key: &str, dtype: DType) -> Result<()> {
    if dtype != DTYPE && !key.starts_with("mel_filter") {
        return Err(Error::Other(format!(
            "weight {key} has dtype {dtype}, expected {DTYPE}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{validate_weight_dtype, Weights, DTYPE};
    use apxinf_core::{DType, Tensor};

    fn weights_with_host(key: &str, tensor: Tensor) -> Weights {
        let mut host = std::collections::HashMap::new();
        host.insert(key.to_owned(), tensor);
        Weights {
            host,
            device: std::collections::HashMap::new(),
        }
    }

    #[test]
    fn host_entry_survives_dtype_validation_failure() {
        let weights = weights_with_host(
            "encoder.layer.0.weight",
            Tensor::from_f32(vec![1], &[1.0]).unwrap(),
        );
        let error = weights
            .host_for_upload("encoder.layer.0.weight")
            .unwrap_err()
            .to_string();
        assert!(error.contains("expected"), "{error}");
        assert!(weights.has("encoder.layer.0.weight"));
        assert!(weights.host_clone("encoder.layer.0.weight").is_ok());
    }

    #[test]
    fn host_lookup_distinguishes_missing_and_valid_keys() {
        let weights = weights_with_host("mel_filter", Tensor::from_f32(vec![1], &[1.0]).unwrap());
        assert!(validate_weight_dtype("mel_filter", DType::F32).is_ok());
        assert!(validate_weight_dtype("encoder.layer.0.weight", DTYPE).is_ok());
        assert!(validate_weight_dtype("encoder.layer.0.weight", DType::F32).is_err());
        let error = weights
            .host_for_upload("missing.weight")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("missing whisper weight missing.weight"),
            "{error}"
        );
        assert!(weights.host_for_upload("mel_filter").is_ok());
    }
}
