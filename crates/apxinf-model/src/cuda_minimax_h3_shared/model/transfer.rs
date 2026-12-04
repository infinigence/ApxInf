//! Host-to-device transfers of FP32 tables and persistent (non-output) device buffers, shared by both families.
use crate::cuda_minimax_h3_shared::backend::{CudaBuffer, CudaContext};
use apxinf_core::{DType, Error, Result, Shape, Tensor};

/// A device tensor of `shape` and `dtype` that is not an operator output: captured graph buffers and tables that must keep
/// their address across replays.
pub(crate) fn persistent(ctx: &CudaContext, shape: &[usize], dtype: DType) -> Result<Tensor> {
    let bytes = shape.iter().product::<usize>() * dtype.size_in_bytes();
    CudaBuffer::alloc(bytes, ctx.device_id())
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(shape.to_vec()), dtype)
        .map_err(Error::Cuda)
}

/// Copy an FP32 device tensor of `numel` elements back to the host.
pub(crate) fn download_f32(ctx: &CudaContext, tensor: &Tensor) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; tensor.numel() * 4];
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .copy_to_host_on(&mut bytes, ctx.stream())
        .map_err(Error::Cuda)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Overwrite `tensor` with `values`, which must have exactly its number of elements.
pub(crate) fn write_f32(ctx: &CudaContext, tensor: &Tensor, values: &[f32]) -> Result<()> {
    if values.len() != tensor.numel() {
        return Err(Error::Other(format!(
            "expected {} values, got {}",
            tensor.numel(),
            values.len()
        )));
    }
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .copy_from_host_on(&bytes, ctx.stream())
        .map_err(Error::Cuda)
}

/// A new device FP32 tensor of `shape` holding `values`.
pub(crate) fn upload_f32(ctx: &CudaContext, values: &[f32], shape: Vec<usize>) -> Result<Tensor> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buffer = CudaBuffer::alloc(bytes.len(), ctx.device_id()).map_err(Error::Cuda)?;
    buffer
        .copy_from_host_on(&bytes, ctx.stream())
        .map_err(Error::Cuda)?;
    buffer
        .as_tensor(Shape::new(shape), DType::F32)
        .map_err(Error::Cuda)
}
