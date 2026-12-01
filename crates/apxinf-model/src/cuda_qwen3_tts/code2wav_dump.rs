//! Stage capture for the code2wav decoder: BF16 device tensors written as
//! little-endian float32 `.npy` files named after the reference module that
//! produced the same value, so a per-tensor comparison needs no name mapping.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use apxinf_core::{Error, Result, Tensor};
use apxinf_cuda_new::{CudaBuffer, CudaContext as Context};
use half::bf16;

/// Device-to-host BF16 readback widened to f32 (exact).
pub fn read_f32(ctx: &Context, tensor: &Tensor) -> Result<Vec<f32>> {
    ctx.synchronize()
        .map_err(|error| Error::Other(format!("code2wav synchronize: {error}")))?;
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    let mut bytes = vec![0u8; tensor.size_in_bytes()];
    buffer
        .copy_to_host(&mut bytes)
        .map_err(|error| Error::Other(format!("code2wav readback: {error}")))?;
    let mut values = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        values.push(bf16::from_bits(bits).to_f32());
    }
    Ok(values)
}

pub struct Tap {
    directory: PathBuf,
    stop: Option<String>,
    written: usize,
}

impl Tap {
    pub fn new(directory: &Path, stop: Option<String>) -> Result<Self> {
        if let Some(stage) = &stop {
            if !super::code2wav::STAGES.contains(&stage.as_str()) {
                return Err(Error::Other(format!(
                    "unknown --stop-after stage {stage}; expected one of {:?}",
                    super::code2wav::STAGES
                )));
            }
        }
        fs::create_dir_all(directory)
            .map_err(|error| Error::Other(format!("create {}: {error}", directory.display())))?;
        Ok(Self {
            directory: directory.to_path_buf(),
            stop,
            written: 0,
        })
    }

    pub fn halt(&self, stage: &str) -> bool {
        self.stop.as_deref() == Some(stage)
    }

    pub fn written(&self) -> usize {
        self.written
    }

    pub fn capture(&mut self, ctx: &Context, name: &str, tensor: &Tensor) -> Result<()> {
        let dims = tensor.shape().dims().to_vec();
        let values = read_f32(ctx, tensor)?;
        write_npy(&self.directory.join(format!("{name}.npy")), &dims, &values)?;
        self.written += 1;
        Ok(())
    }
}

/// `.npy` v1.0, `'<f4'`, C order. The header is padded so the total of
/// magic, version, length and dictionary is a multiple of 64 bytes.
fn write_npy(path: &Path, dims: &[usize], values: &[f32]) -> Result<()> {
    let numel: usize = dims.iter().product();
    if numel != values.len() {
        return Err(Error::Other(format!(
            "npy {}: shape {dims:?} holds {numel} values, got {}",
            path.display(),
            values.len()
        )));
    }
    let shape = if dims.len() == 1 {
        format!("({},)", dims[0])
    } else {
        let inner: Vec<String> = dims.iter().map(|dim| dim.to_string()).collect();
        format!("({})", inner.join(", "))
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape}, }}");
    let unpadded = 10 + header.len() + 1;
    let pad = (64 - unpadded % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');

    let mut file = File::create(path)
        .map_err(|error| Error::Other(format!("create {}: {error}", path.display())))?;
    let mut bytes = Vec::with_capacity(10 + header.len() + values.len() * 4);
    bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
    bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    file.write_all(&bytes)
        .map_err(|error| Error::Other(format!("write {}: {error}", path.display())))
}
