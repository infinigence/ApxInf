use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};

use crate::auto::{LoadOptions, LoadedModel};

pub fn load(
    path: &Path,
    _device: Device,
    _backend: Arc<dyn Backend>,
    _options: &LoadOptions,
) -> Result<LoadedModel> {
    Err(Error::Other(format!(
        "cuda_qwen3_tts: not implemented yet (S3 pending), model dir {}",
        path.display()
    )))
}
