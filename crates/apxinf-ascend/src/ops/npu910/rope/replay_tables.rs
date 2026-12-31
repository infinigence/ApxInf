use apxinf_core::{Error, Result};

use crate::runtime::execution::buffer::AscendBuffer;
use crate::runtime::execution::context::AscendNewContext;

/// Stable BF16 tables for a replay whose logical start position changes per request.
#[derive(Clone)]
pub struct ReplayRopeTables {
    cos: AscendBuffer,
    sin: AscendBuffer,
    rows: usize,
    dim: usize,
}

impl ReplayRopeTables {
    pub fn new(ctx: &AscendNewContext, rows: usize, dim: usize) -> Result<Self> {
        let size = rows * dim * size_of::<u16>();
        Ok(Self {
            cos: AscendBuffer::alloc_zeros(size, ctx.device_id())?,
            sin: AscendBuffer::alloc_zeros(size, ctx.device_id())?,
            rows,
            dim,
        })
    }

    /// Upload a contiguous window from precomputed tables before submitting replay.
    pub fn upload(&self, cos: &[u16], sin: &[u16]) -> Result<()> {
        self.cos.copy_host_bytes_blocking(bytemuck::cast_slice(cos))?;
        self.sin.copy_host_bytes_blocking(bytemuck::cast_slice(sin))
    }

    pub(super) fn pointers(
        &self, ctx: &AscendNewContext, rows: usize, dim: usize,
    ) -> Result<(usize, usize)> {
        if self.rows != rows || self.dim != dim || self.cos.device_id() != ctx.device_id() {
            return Err(Error::Other("rotary replay tables do not match the operator".into()));
        }
        Ok((self.cos.raw_ptr(), self.sin.raw_ptr()))
    }
}

/// BF16 RoPE coefficients with the same truncation and repeated half layout as the cached path.
pub fn rope_coefficients(positions: usize, dim: usize, theta: f32) -> (Vec<u16>, Vec<u16>) {
    let mut cos = Vec::with_capacity(positions * dim);
    let mut sin = Vec::with_capacity(positions * dim);
    let frequencies: Vec<_> = (0..dim / 2)
        .map(|i| (theta as f64).powf(-2.0 * i as f64 / dim as f64))
        .collect();
    for position in 0..positions {
        for &frequency in frequencies.iter().chain(&frequencies) {
            let angle = position as f64 * frequency;
            cos.push(((angle.cos() as f32).to_bits() >> 16) as u16);
            sin.push(((angle.sin() as f32).to_bits() >> 16) as u16);
        }
    }
    (cos, sin)
}
