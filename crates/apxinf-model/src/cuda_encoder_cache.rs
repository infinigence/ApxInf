//! Content identities and selective CUDA copies for visual encoder caches.

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::ops::tensor_metadata::{tensor_metadata, SHA256_TREE_CHUNK_BYTES};
use apxinf_cuda_new::{CudaBuffer, CudaContext};
use sha2::{Digest, Sha256};

/// One high-water allocation per encoder. The visible tensor is always
/// limited to the current request, even after a larger batch.
#[derive(Default)]
pub(crate) struct EncoderOutput {
    storage: Option<CudaBuffer>,
    view: Option<Tensor>,
}

impl EncoderOutput {
    pub(crate) fn needs_growth(&self, rows: usize, width: usize) -> bool {
        self.storage
            .as_ref()
            .is_none_or(|b| b.len() / 2 / width < rows)
    }

    pub(crate) fn reserve(
        &mut self,
        ctx: &CudaContext,
        rows: usize,
        width: usize,
    ) -> Result<Tensor> {
        self.reserve_half(ctx, rows, width, DType::BF16)
    }

    pub(crate) fn reserve_half(
        &mut self,
        ctx: &CudaContext,
        rows: usize,
        width: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        if !matches!(dtype, DType::F16 | DType::BF16) {
            return Err(Error::Contract("vision output requires 16-bit floats"));
        }
        let bytes = rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| Error::Other("vision output size overflow".into()))?;
        if self.needs_growth(rows, width) {
            self.view = None;
            self.storage = None;
            self.storage = Some(CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?);
        }
        let view = self
            .storage
            .as_ref()
            .unwrap()
            .view(0, bytes)
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(vec![rows, width]), dtype)
            .map_err(Error::Cuda)?;
        Ok(self.view.insert(view).clone())
    }

    pub(crate) fn get(&self) -> &Tensor {
        self.view
            .as_ref()
            .expect("successful encode reserved output")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ImageKey {
    grid: [u32; 3],
    dtype: DType,
    digest: [u8; 32],
}

// Offsets are in rows of the validated canonical tensor. Grid and dtype
// are part of the key, and together they encode the original byte extent.
pub(crate) fn image_keys(
    ctx: &CudaContext,
    pixels: &Tensor,
    grids: &[[u32; 3]],
    offsets: &[usize],
    require_finite: bool,
) -> Result<Vec<ImageKey>> {
    let row_bytes = pixels.shape().dims()[1] * pixels.dtype().size_in_bytes();
    if pixels.device() == Device::Cpu {
        return Ok(cpu_image_keys(pixels, grids, offsets));
    }
    let sizes: Vec<_> = offsets
        .windows(2)
        .map(|r| (r[1] - r[0]) * row_bytes)
        .collect();
    let (digests, finite) = tensor_metadata(ctx, pixels, &sizes, require_finite)?;
    if !finite {
        return Err(Error::Other("Qwen35 pixels must be finite".into()));
    }
    Ok(keys(pixels.dtype(), grids, digests))
}

pub(crate) fn validate_cuda_pixels_finite(ctx: &CudaContext, pixels: &Tensor) -> Result<()> {
    if pixels.device() != Device::Cpu && !tensor_metadata(ctx, pixels, &[], true)?.1 {
        return Err(Error::Other("Qwen35 pixels must be finite".into()));
    }
    Ok(())
}

pub(crate) fn cpu_image_keys(
    pixels: &Tensor,
    grids: &[[u32; 3]],
    offsets: &[usize],
) -> Vec<ImageKey> {
    let width = pixels.shape().dims()[1] * pixels.dtype().size_in_bytes();
    let bytes = pixels.storage().as_cpu().expect("validated CPU pixels");
    let digests = offsets
        .windows(2)
        .map(|r| sha256_tree(&bytes[r[0] * width..r[1] * width]));
    keys(pixels.dtype(), grids, digests)
}

fn keys(
    dtype: DType,
    grids: &[[u32; 3]],
    digests: impl IntoIterator<Item = [u8; 32]>,
) -> Vec<ImageKey> {
    grids
        .iter()
        .zip(digests)
        .map(|(&grid, digest)| ImageKey {
            grid,
            dtype,
            digest,
        })
        .collect()
}

fn sha256_tree(bytes: &[u8]) -> [u8; 32] {
    if bytes.len() <= SHA256_TREE_CHUNK_BYTES {
        return Sha256::digest(bytes).into();
    }
    let level: Vec<u8> = bytes
        .chunks(SHA256_TREE_CHUNK_BYTES)
        .flat_map(|chunk| <[u8; 32]>::from(Sha256::digest(chunk)))
        .collect();
    sha256_tree(&level)
}

/// Gather missing image rows into CUDA storage. GPU inputs use D2D copies.
/// For CPU inputs, upload only the selected slices into their final positions.
pub(crate) fn pack_misses(
    ctx: &CudaContext,
    pixels: &Tensor,
    offsets: &[usize],
    missing: &[usize],
    miss_offsets: &[usize],
) -> Result<Tensor> {
    let width = pixels.shape().dims()[1];
    let row_bytes = width * pixels.dtype().size_in_bytes();
    let rows = *miss_offsets.last().unwrap();
    let output = CudaBuffer::alloc(rows * row_bytes, ctx.device_id()).map_err(Error::Cuda)?;

    if let Some(bytes) = pixels.storage().as_cpu() {
        for (&i, &dest) in missing.iter().zip(miss_offsets) {
            let range = offsets[i] * row_bytes..offsets[i + 1] * row_bytes;
            output
                .view(dest * row_bytes, range.len())
                .map_err(Error::Cuda)?
                .copy_from_host_on(&bytes[range], ctx.stream())
                .map_err(Error::Cuda)?;
        }
    } else {
        let source = CudaBuffer::from_tensor(pixels).map_err(Error::Cuda)?;
        for (&i, &dest) in missing.iter().zip(miss_offsets) {
            let bytes = (offsets[i + 1] - offsets[i]) * row_bytes;
            let selected = source
                .view(offsets[i] * row_bytes, bytes)
                .map_err(Error::Cuda)?;
            output
                .view(dest * row_bytes, bytes)
                .map_err(Error::Cuda)?
                .copy_from_device_async(&selected, bytes, ctx.stream())
                .map_err(Error::Cuda)?;
        }
    }

    output
        .as_tensor(Shape::new(vec![rows, width]), pixels.dtype())
        .map_err(Error::Cuda)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn device_metadata_matches_host_tree_and_checks_logical_finiteness() -> Result<()> {
        let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
        let lengths = [1, 55, 56, 64, 1023, 1024, 1025, 1024 * 35 + 9];
        let elements = lengths.iter().sum::<usize>() / 2 + 1;
        let mut bytes: Vec<_> = (0..elements * 2).map(|i| (i * 17 % 251) as u8).collect();
        let mut lengths = lengths.to_vec();
        lengths.push(bytes.len() - lengths.iter().sum::<usize>());
        let expected: Vec<_> = lengths
            .iter()
            .scan(0, |offset, &len| {
                let start = *offset;
                *offset += len;
                Some(sha256_tree(&bytes[start..*offset]))
            })
            .collect();
        // An odd starting address exercises byte-packed ranges and ensures the
        // checksum never includes bytes outside the logical view.
        bytes.insert(0, 0xff);
        let storage = CudaBuffer::alloc(bytes.len(), 0).map_err(Error::Cuda)?;
        storage
            .copy_from_host_on(&bytes, ctx.stream())
            .map_err(Error::Cuda)?;
        let subject = storage
            .view(1, bytes.len() - 1)
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(vec![elements]), DType::BF16)
            .map_err(Error::Cuda)?;
        let (actual, _) = tensor_metadata(&ctx, &subject, &lengths, false)?;
        assert_eq!(actual, expected);

        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let width = dtype.size_in_bytes();
            let logical = 17 * width;
            let invalid: &[u8] = match dtype {
                DType::F16 => &half::f16::INFINITY.to_bits().to_le_bytes(),
                DType::BF16 => &half::bf16::NAN.to_bits().to_le_bytes(),
                DType::F32 => &f32::NEG_INFINITY.to_le_bytes(),
                _ => unreachable!(),
            };
            let storage = CudaBuffer::alloc(logical + width, 0).map_err(Error::Cuda)?;
            let values = |offset| {
                let mut bytes = vec![0; logical + width];
                bytes[offset..offset + width].copy_from_slice(invalid);
                bytes
            };
            storage
                .copy_from_host_on(&values(logical), ctx.stream())
                .map_err(Error::Cuda)?;
            let backing = storage
                .as_tensor(Shape::new(vec![18]), dtype)
                .map_err(Error::Cuda)?;
            let tensor = Tensor::from_raw_parts(
                Shape::new(vec![17]),
                dtype,
                backing.device(),
                backing.storage().clone(),
            );
            assert!(tensor_metadata(&ctx, &tensor, &[], true)?.1);
            storage
                .copy_from_host_on(&values(logical - width), ctx.stream())
                .map_err(Error::Cuda)?;
            assert!(!tensor_metadata(&ctx, &tensor, &[], true)?.1);
        }
        Ok(())
    }
}
