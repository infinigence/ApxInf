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

    /// Upload a tensor once and return a shallow clone of the device tensor.
    pub fn get(&mut self, ctx: &Context, key: &str) -> Result<Tensor> {
        if let Some(tensor) = self.device.get(key) {
            return Ok(tensor.clone());
        }
        let host = self
            .host
            .remove(key)
            .ok_or_else(|| Error::Other(format!("missing whisper weight {key}")))?;
        if host.dtype() != DTYPE && !key.starts_with("mel_filter") {
            return Err(Error::Other(format!(
                "weight {key} has dtype {}, expected {DTYPE}",
                host.dtype()
            )));
        }
        let device = transfers::to_cuda(&host, ctx.device_id())?;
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
