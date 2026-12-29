//! Family CUDA seam: safe cuda-new imports only. Copied in spirit from
//! `pi05/backend.rs`; this is not an execution engine.
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::CudaBuffer;

pub(crate) fn last_row(tensor: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 || dims[0] == 0 {
        return Err(Error::Other(format!(
            "MiniCPM5 last-row view expects a nonempty [seq, width] tensor, got {:?}",
            dims
        )));
    }
    let seq = dims[0];
    let width = dims[1];
    let elem = tensor.dtype().size_in_bytes();
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    buffer
        .view((seq - 1) * width * elem, width * elem)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![1, width]), tensor.dtype())
        .map_err(Error::Cuda)
}

pub(crate) fn require_bf16(tensor: &Tensor, what: &str) -> Result<()> {
    if tensor.dtype() != DType::BF16 {
        return Err(Error::Other(format!(
            "MiniCPM5 CUDA {what} must be BF16, got {}",
            tensor.dtype()
        )));
    }
    Ok(())
}
