//! Compact device-computed metadata for request-level host decisions.

use apxinf_core::{DType, Error, Result, Tensor};

use crate::ffi::abi::{status, tensor_metadata as abi};
use crate::{CudaBuffer, CudaContext};

/// Chunk size at each level of the SHA-256 tree.
pub const SHA256_TREE_CHUNK_BYTES: usize = 1024;
const DIGEST_BYTES: usize = 32;
const FLAG_BYTES: usize = 4;

/// Returns a digest for each contiguous byte range and optionally checks that
/// the logical tensor contains only finite values. A digest recursively hashes
/// 1 KiB chunks with SHA-256 until only one digest remains. The caller must
/// include the original range length in the identity if it can vary.
///
/// Nonempty ranges must partition the logical byte extent. An empty list skips
/// hashing. The finite check supports F16, BF16 and F32. Only digests and an optional
/// status word cross back to the host, in one copy ordered on the context stream.
pub fn tensor_metadata(
    ctx: &CudaContext,
    tensor: &Tensor,
    range_bytes: &[usize],
    check_finite: bool,
) -> Result<(Vec<[u8; DIGEST_BYTES]>, bool)> {
    let byte_width = tensor.dtype().size_in_bytes();
    let bytes = tensor
        .shape()
        .dims()
        .iter()
        .try_fold(byte_width, |size, &n| size.checked_mul(n))
        .ok_or(Error::Contract("tensor metadata extent overflow"))?;
    let source = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    if bytes == 0
        || source.device() != ctx.device_id()
        || source.len() < bytes
        || (check_finite && !matches!(tensor.dtype(), DType::F16 | DType::BF16 | DType::F32))
        || (!range_bytes.is_empty()
            && (range_bytes.contains(&0)
                || range_bytes
                    .iter()
                    .try_fold(0usize, |a, &b| a.checked_add(b))
                    != Some(bytes)))
        || !crate::workspace::may_prepare_native_resources()
    {
        return Err(Error::Contract("invalid CUDA tensor metadata input"));
    }

    let digest_bytes = range_bytes.len() * DIGEST_BYTES;
    let result_bytes = digest_bytes + usize::from(check_finite) * FLAG_BYTES;
    if result_bytes == 0 {
        return Ok((Vec::new(), true));
    }
    let result = CudaBuffer::alloc(result_bytes, ctx.device_id()).map_err(Error::Cuda)?;
    let scratch;
    if let Some(&largest) = range_bytes.iter().max() {
        let scratch_bytes = largest.div_ceil(SHA256_TREE_CHUNK_BYTES) * DIGEST_BYTES * 2;
        scratch = CudaBuffer::alloc(scratch_bytes, ctx.device_id()).map_err(Error::Cuda)?;
        let mut offset = 0;
        for (i, &len) in range_bytes.iter().enumerate() {
            unsafe {
                status::check(abi::apxinf_sha256_tree(
                    ctx.runtime(),
                    ctx.stream().handle(),
                    source.ptr().cast::<u8>().add(offset).cast(),
                    len,
                    scratch.ptr(),
                    scratch.len(),
                    result.ptr().cast::<u8>().add(i * DIGEST_BYTES).cast(),
                ))?;
            }
            offset += len;
        }
    }

    if check_finite {
        unsafe {
            let flag = result.ptr().cast::<u8>().add(digest_bytes).cast();
            let elements = bytes / byte_width;
            let stream = ctx.stream().handle();
            status::check(if tensor.dtype() == DType::F16 {
                abi::apxinf_tensor_nonfinite_f16(
                    ctx.runtime(),
                    stream,
                    source.ptr(),
                    elements,
                    flag,
                )
            } else {
                abi::apxinf_tensor_nonfinite(
                    ctx.runtime(),
                    stream,
                    source.ptr(),
                    elements,
                    byte_width as i32,
                    flag,
                )
            })?;
        }
    }
    let mut host = vec![0; result.len()];
    result
        .copy_to_host_on(&mut host, ctx.stream())
        .map_err(Error::Cuda)?;
    let digests = host[..digest_bytes]
        .chunks_exact(DIGEST_BYTES)
        .map(|bytes| bytes.try_into().unwrap())
        .collect();
    Ok((digests, host[digest_bytes..].iter().all(|&byte| byte == 0)))
}
