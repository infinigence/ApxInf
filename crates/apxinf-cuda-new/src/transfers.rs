//! Safe CUDA tensor transfers and bounds-checked device copy primitives.

use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use crate::CudaBuffer;
use crate::ffi;

fn logical_bytes(tensor: &Tensor) -> Result<usize> {
    tensor
        .shape()
        .dims()
        .iter()
        .try_fold(tensor.dtype().size_in_bytes(), |bytes, &dim| {
            bytes.checked_mul(dim)
        })
        .ok_or(Error::Contract("CUDA tensor logical byte extent overflow"))
}

/// Transfer a CPU tensor to a CUDA device.
pub fn to_cuda(tensor: &Tensor, device_id: usize) -> Result<Tensor> {
    if tensor.device() != Device::Cpu {
        return Err(Error::Other("tensor is already on GPU".into()));
    }
    let bytes = tensor
        .storage()
        .as_cpu()
        .ok_or_else(|| Error::Other("expected CPU storage".into()))?;
    let logical = logical_bytes(tensor)?;
    if bytes.len() < logical {
        return Err(Error::Contract(
            "CPU tensor storage is smaller than its logical extent",
        ));
    }
    let buffer = CudaBuffer::alloc(logical, device_id).map_err(Error::Cuda)?;
    copy_host_to_device(device_id, &bytes[..logical], buffer.ptr() as usize)
        .map_err(Error::Cuda)?;
    Ok(buffer.into_tensor(tensor.shape().clone(), tensor.dtype()))
}

/// Transfer a CPU tensor to the context device on the context stream.
///
/// The copy completes on the context stream before this function returns,
/// so the caller can immediately drop or reuse the host tensor.
pub fn to_cuda_on(ctx: &crate::CudaContext, tensor: &Tensor) -> Result<Tensor> {
    if tensor.device() != Device::Cpu {
        return Err(Error::Other("tensor is already on GPU".into()));
    }
    let bytes = tensor
        .storage()
        .as_cpu()
        .ok_or_else(|| Error::Other("expected CPU storage".into()))?;
    let logical = logical_bytes(tensor)?;
    if bytes.len() < logical {
        return Err(Error::Contract(
            "CPU tensor storage is smaller than its logical extent",
        ));
    }
    let buffer = CudaBuffer::alloc(logical, ctx.device_id()).map_err(Error::Cuda)?;
    buffer
        .copy_from_host_on(&bytes[..logical], ctx.stream())
        .map_err(Error::Cuda)?;
    Ok(buffer.into_tensor(tensor.shape().clone(), tensor.dtype()))
}

/// Device-wide barrier across every stream on the current device.
///
/// A context synchronize only drains the context's own non-blocking stream, so
/// a host readback issued through a synchronous `cudaMemcpy` can still observe
/// a buffer another stream is filling. Callers that submit work from more than
/// one stream use this before the readback.
pub fn synchronize_device() -> std::result::Result<(), String> {
    unsafe { ffi::check_cuda(ffi::cudaDeviceSynchronize()) }
}

/// Copy a CPU tensor into shape-identical, stable-address CUDA storage.
pub fn copy_cpu_to_cuda(source: &Tensor, destination: &Tensor) -> Result<()> {
    let (device_id, bytes, destination_ptr) = fixed_copy_parts(source, destination)?;
    copy_host_to_device(device_id, bytes, destination_ptr).map_err(Error::Cuda)
}

/// Copy a CPU tensor into shape-identical, stable-address CUDA storage,
/// ordered on the context stream.
///
/// Use this instead of [`copy_cpu_to_cuda`] when kernels consuming the
/// destination launch on the context's non-blocking stream: a legacy
/// default-stream `cudaMemcpy` is not ordered against a non-blocking stream,
/// so its DMA can still be in flight when the consumer starts. The copy here
/// is enqueued on `ctx.stream()` and the call returns only after the stream
/// has drained, so every later launch on the same stream observes it.
pub fn copy_cpu_to_cuda_on(
    ctx: &crate::CudaContext,
    source: &Tensor,
    destination: &Tensor,
) -> Result<()> {
    let (device_id, bytes, _) = fixed_copy_parts(source, destination)?;
    if device_id != ctx.device_id() {
        return Err(Error::Other(format!(
            "fixed CUDA copy destination is on device {device_id}, stream targets device {}",
            ctx.device_id()
        )));
    }
    let destination = CudaBuffer::from_tensor(destination).map_err(Error::Cuda)?;
    destination
        .copy_from_host_on(bytes, ctx.stream())
        .map_err(Error::Cuda)
}

/// Validation shared by the fixed-address host-to-device copies.
fn fixed_copy_parts<'a>(
    source: &'a Tensor,
    destination: &Tensor,
) -> Result<(usize, &'a [u8], usize)> {
    if source.device() != Device::Cpu {
        return Err(Error::Other("copy source must be a CPU tensor".into()));
    }
    let device_id = match destination.device() {
        Device::Cuda(device_id) => device_id,
        device => return Err(Error::UnsupportedDevice(device)),
    };
    if source.shape() != destination.shape() || source.dtype() != destination.dtype() {
        return Err(Error::Other(format!(
            "fixed CUDA input mismatch: source {:?} {}, destination {:?} {}",
            source.shape().dims(),
            source.dtype(),
            destination.shape().dims(),
            destination.dtype()
        )));
    }
    let bytes = source
        .storage()
        .as_cpu()
        .ok_or_else(|| Error::Other("expected CPU storage".into()))?;
    let logical = logical_bytes(source)?;
    if bytes.len() < logical {
        return Err(Error::Contract(
            "CPU tensor storage is smaller than its logical extent",
        ));
    }
    let destination_storage = destination
        .storage()
        .as_gpu()
        .ok_or_else(|| Error::Other("expected CUDA storage".into()))?;
    if logical_bytes(destination)? != logical || destination_storage.len() < logical {
        return Err(Error::Contract(
            "CUDA destination storage is smaller than the logical copy extent",
        ));
    }
    let destination_ptr = destination_storage.ptr();
    Ok((device_id, &bytes[..logical], destination_ptr))
}

/// Copy a shape-identical CUDA tensor into stable-address CUDA storage on the
/// context stream. Source and destination must be on the same device.
pub fn copy_cuda_to_cuda(
    ctx: &crate::CudaContext,
    source: &Tensor,
    destination: &Tensor,
) -> Result<()> {
    if source.device() != destination.device()
        || source.device() != Device::Cuda(ctx.device_id())
        || source.shape() != destination.shape()
        || source.dtype() != destination.dtype()
    {
        return Err(Error::Other(
            "fixed CUDA copy requires matching device, shape and dtype".into(),
        ));
    }
    // Storage may include spare capacity beyond the tensor's logical extent.
    let bytes = source
        .shape()
        .dims()
        .iter()
        .try_fold(source.dtype().size_in_bytes(), |bytes, &dim| {
            bytes.checked_mul(dim)
        })
        .ok_or(Error::Contract("CUDA copy logical byte extent overflow"))?;
    let source = CudaBuffer::from_tensor(source).map_err(Error::Cuda)?;
    let destination = CudaBuffer::from_tensor(destination).map_err(Error::Cuda)?;
    if source.len() < bytes || destination.len() < bytes {
        return Err(Error::Contract(
            "CUDA copy storage is smaller than its logical extent",
        ));
    }
    if bytes == 0 || crate::workspace::is_measurement() {
        return Ok(());
    }
    let stream = ctx.stream();
    crate::workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
    crate::workspace::retain_buffer(&source);
    crate::workspace::retain_buffer(&destination);
    stream
        .with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemcpyAsync(
                destination.ptr(),
                source.ptr(),
                bytes,
                ffi::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)
}

/// Transfer a CUDA tensor back to CPU.
pub fn to_cpu(tensor: &Tensor) -> Result<Tensor> {
    let bytes = logical_bytes(tensor)?;
    let handle = match tensor.storage() {
        Storage::Gpu { handle, .. } => handle,
        _ => return Err(Error::Other("tensor is not on GPU".into())),
    };
    if handle.len() < bytes {
        return Err(Error::Contract(
            "CUDA tensor storage is smaller than its logical extent",
        ));
    }
    let device_id = match tensor.device() {
        Device::Cuda(device_id) => device_id,
        device => return Err(Error::UnsupportedDevice(device)),
    };
    let bytes = copy_device_to_host(device_id, handle.ptr(), bytes).map_err(Error::Cuda)?;
    Tensor::from_raw(tensor.shape().clone(), tensor.dtype(), Device::Cpu, bytes)
}

/// Copy a contiguous column range of an on-device row-major BF16 matrix.
pub fn narrow_columns_bf16(
    ctx: &crate::CudaContext,
    source: &Tensor,
    start: usize,
    width: usize,
) -> Result<Tensor> {
    let &[rows, columns] = source.shape().dims() else {
        return Err(Error::Other("column range requires a matrix".into()));
    };
    if source.dtype() != DType::BF16
        || source.device() != Device::Cuda(ctx.device_id())
        || rows == 0
        || width == 0
        || start.checked_add(width).is_none_or(|end| end > columns)
    {
        return Err(Error::Other("invalid BF16 column range".into()));
    }
    let overflow = || Error::Other("BF16 column range size overflow".into());
    let pitch = columns.checked_mul(2).ok_or_else(overflow)?;
    let width_bytes = width.checked_mul(2).ok_or_else(overflow)?;
    let offset = start.checked_mul(2).ok_or_else(overflow)?;
    let source_bytes = rows.checked_mul(pitch).ok_or_else(overflow)?;
    rows.checked_mul(width_bytes).ok_or_else(overflow)?;
    let src = CudaBuffer::from_tensor(source).map_err(Error::Cuda)?;
    if src.len() < source_bytes {
        return Err(Error::Other(
            "column range source storage is too small".into(),
        ));
    }
    let output = ctx.allocate_output(Shape::new(vec![rows, width]), DType::BF16)?;
    let dst = CudaBuffer::from_tensor(&output).map_err(Error::Cuda)?;
    unsafe {
        ffi::check_cuda(ffi::cudaMemcpy2DAsync(
            dst.ptr(),
            width_bytes,
            src.ptr().cast::<u8>().add(offset).cast(),
            pitch,
            width_bytes,
            rows,
            ffi::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
            ctx.stream().handle(),
        ))
        .map_err(Error::Cuda)?;
    }
    Ok(output)
}

/// Copy a vector of I32 indices into one column of an I32 matrix on the same stream.
pub fn copy_i32_column(
    ctx: &crate::CudaContext,
    source: &Tensor,
    destination: &Tensor,
    column: usize,
) -> Result<()> {
    let &[rows, columns] = destination.shape().dims() else {
        return Err(Error::Other(
            "I32 column destination must be a matrix".into(),
        ));
    };
    if source.shape().dims() != [rows]
        || source.dtype() != DType::I32
        || destination.dtype() != DType::I32
        || column >= columns
        || rows == 0
    {
        return Err(Error::Other("invalid I32 column copy".into()));
    }
    let bytes = DType::I32.size_in_bytes();
    let pitch = columns
        .checked_mul(bytes)
        .ok_or_else(|| Error::Other("I32 column pitch overflow".into()))?;
    let dst = CudaBuffer::from_tensor(destination).map_err(Error::Cuda)?;
    copy_tensor_2d_to_buffer(ctx, source, &dst, column * bytes, pitch, bytes, bytes, rows)
}

/// Copy an I32 matrix column into a contiguous vector on the context stream.
pub fn read_i32_column(
    ctx: &crate::CudaContext,
    source: &Tensor,
    column: usize,
    destination: &Tensor,
) -> Result<()> {
    let &[rows, columns] = source.shape().dims() else {
        return Err(Error::Other("I32 column source must be a matrix".into()));
    };
    if destination.shape().dims() != [rows]
        || source.dtype() != DType::I32
        || destination.dtype() != DType::I32
        || column >= columns
        || rows == 0
    {
        return Err(Error::Other("invalid I32 column read".into()));
    }
    let bytes = DType::I32.size_in_bytes();
    let pitch = columns
        .checked_mul(bytes)
        .ok_or_else(|| Error::Other("I32 column pitch overflow".into()))?;
    let offset = column * bytes;
    let src = CudaBuffer::from_tensor(source).map_err(Error::Cuda)?;
    let remaining = src
        .len()
        .checked_sub(offset)
        .ok_or_else(|| Error::Other("I32 column offset exceeds source storage".into()))?;
    let src = src
        .view(offset, remaining)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![remaining / bytes]), DType::I32)
        .map_err(Error::Cuda)?;
    let dst = CudaBuffer::from_tensor(destination).map_err(Error::Cuda)?;
    copy_tensor_2d_to_buffer(ctx, &src, &dst, 0, bytes, pitch, bytes, rows)
}

/// Copy `rows` strided runs of `width` device bytes from a CUDA tensor into a
/// device buffer at `destination_offset`, using `source_pitch` and
/// `destination_pitch` as the run strides.
pub(crate) fn copy_tensor_2d_to_buffer(
    ctx: &crate::CudaContext,
    source: &Tensor,
    destination: &CudaBuffer,
    destination_offset: usize,
    destination_pitch: usize,
    source_pitch: usize,
    width: usize,
    rows: usize,
) -> Result<()> {
    if rows == 0 || width == 0 {
        return Ok(());
    }
    if source.device() != Device::Cuda(ctx.device_id()) {
        return Err(Error::DeviceMismatch {
            expected: Device::Cuda(ctx.device_id()),
            got: source.device(),
        });
    }
    if destination.device() != ctx.device_id() {
        return Err(Error::Other(format!(
            "2D CUDA destination is on device {}, expected {}",
            destination.device(),
            ctx.device_id()
        )));
    }
    if width > source_pitch || width > destination_pitch {
        return Err(Error::Other(format!(
            "2D CUDA copy width {width} exceeds source/destination pitch {source_pitch}/{destination_pitch}"
        )));
    }
    let source = source
        .storage()
        .as_gpu()
        .ok_or_else(|| Error::Other("expected CUDA source tensor".into()))?;
    let source_required = (rows - 1)
        .checked_mul(source_pitch)
        .and_then(|offset| offset.checked_add(width))
        .ok_or_else(|| Error::Other("2D CUDA source size overflow".into()))?;
    if source_required > source.len() {
        return Err(Error::Other(format!(
            "2D CUDA source requires {source_required} bytes, has {}",
            source.len()
        )));
    }
    let destination_required = destination_offset
        .checked_add(
            rows.saturating_sub(1)
                .checked_mul(destination_pitch)
                .and_then(|offset| offset.checked_add(width))
                .ok_or_else(|| Error::Other("2D CUDA destination size overflow".into()))?,
        )
        .ok_or_else(|| Error::Other("2D CUDA destination offset overflow".into()))?;
    if destination_required > destination.len() {
        return Err(Error::Other(format!(
            "2D CUDA destination requires {destination_required} bytes, has {}",
            destination.len()
        )));
    }
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    ctx.stream()
        .with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemcpy2DAsync(
                destination
                    .ptr()
                    .cast::<u8>()
                    .add(destination_offset)
                    .cast(),
                destination_pitch,
                source.ptr() as *const std::ffi::c_void,
                source_pitch,
                width,
                rows,
                ffi::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                ctx.stream().handle(),
            ))
        })
        .map_err(Error::Cuda)
}

pub(crate) fn copy_host_to_device(
    device_id: usize,
    source: &[u8],
    destination: usize,
) -> std::result::Result<(), String> {
    let device = i32::try_from(device_id)
        .map_err(|_| format!("CUDA device id {device_id} does not fit in i32"))?;
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        let mut previous = 0i32;
        ffi::check_cuda(ffi::cudaGetDevice(&mut previous))?;
        let switched = previous != device;
        if switched { ffi::check_cuda(ffi::cudaSetDevice(device))?; }
        let result = ffi::check_cuda(ffi::cudaMemcpy(
            destination as *mut std::ffi::c_void,
            source.as_ptr().cast(),
            source.len(),
            ffi::cudaMemcpyKind::cudaMemcpyHostToDevice,
        ));
        if switched { let _ = ffi::cudaSetDevice(previous); }
        result
    }
}

pub(crate) fn copy_device_to_host(
    device_id: usize,
    source: usize,
    len: usize,
) -> std::result::Result<Vec<u8>, String> {
    let device = i32::try_from(device_id)
        .map_err(|_| format!("CUDA device id {device_id} does not fit in i32"))?;
    let mut destination = vec![0u8; len];
    if crate::workspace::is_measurement() {
        return Err("readback during activation measurement".into());
    }
    unsafe {
        let mut previous = 0i32;
        ffi::check_cuda(ffi::cudaGetDevice(&mut previous))?;
        let switched = previous != device;
        if switched { ffi::check_cuda(ffi::cudaSetDevice(device))?; }
        let result = (|| -> std::result::Result<(), String> {
            ffi::check_cuda(ffi::cudaDeviceSynchronize())?;
            ffi::check_cuda(ffi::cudaMemcpy(
                destination.as_mut_ptr().cast(),
                source as *const std::ffi::c_void,
                len,
                ffi::cudaMemcpyKind::cudaMemcpyDeviceToHost,
            ))
        })();
        if switched { let _ = ffi::cudaSetDevice(previous); }
        result?;
    }
    Ok(destination)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_tensor_with_bytes(shape: Shape, dtype: DType, bytes: Vec<u8>) -> Tensor {
        Tensor::from_raw_parts(shape, dtype, Device::Cpu, Storage::cpu_from_bytes(bytes))
    }

    #[test]
    fn upload_and_copy_reject_undersized_cpu_storage_and_overflow() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = crate::CudaContext::new(0).unwrap();
        let short = cpu_tensor_with_bytes(Shape::new(vec![4]), DType::F32, vec![0u8; 8]);
        let dst = ctx
            .allocate_output(Shape::new(vec![4]), DType::F32)
            .unwrap();

        for (name, res) in [
            ("to_cuda", to_cuda(&short, ctx.device_id()).map(|_| ())),
            ("to_cuda_on", to_cuda_on(&ctx, &short).map(|_| ())),
            ("copy_cpu_to_cuda", copy_cpu_to_cuda(&short, &dst)),
            ("copy_cpu_to_cuda_on", copy_cpu_to_cuda_on(&ctx, &short, &dst)),
        ] {
            let err = res.expect_err(&format!("{name} must reject undersized CPU storage"));
            assert!(
                matches!(err, Error::Contract(msg) if msg.contains("smaller than its logical extent")),
                "{name}: unexpected error {err:?}"
            );
        }

        let overflow = cpu_tensor_with_bytes(Shape::new(vec![usize::MAX, 2]), DType::F32, vec![]);
        for (name, res) in [
            ("to_cuda", to_cuda(&overflow, ctx.device_id())),
            ("to_cuda_on", to_cuda_on(&ctx, &overflow)),
        ] {
            let err = res.expect_err(&format!("{name} must reject byte extent overflow"));
            assert!(
                matches!(err, Error::Contract(msg) if msg.contains("overflow")),
                "{name}: unexpected error {err:?}"
            );
        }
    }

    #[test]
    fn upload_trims_padded_cpu_storage_and_to_cpu_checks_gpu_extent() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = crate::CudaContext::new(0).unwrap();
        let payload: Vec<u8> = (0u8..16).collect();
        let mut padded = payload.clone();
        padded.extend_from_slice(&[0xaa; 12]);
        let src = cpu_tensor_with_bytes(Shape::new(vec![4]), DType::F32, padded);

        let gpu_sync = to_cuda(&src, ctx.device_id()).unwrap();
        assert_eq!(CudaBuffer::from_tensor(&gpu_sync).unwrap().len(), 16);
        assert_eq!(to_cpu(&gpu_sync).unwrap().storage().as_cpu().unwrap(), &payload);

        let gpu_stream = to_cuda_on(&ctx, &src).unwrap();
        assert_eq!(CudaBuffer::from_tensor(&gpu_stream).unwrap().len(), 16);
        assert_eq!(
            to_cpu(&gpu_stream).unwrap().storage().as_cpu().unwrap(),
            &payload
        );

        let dst = ctx
            .allocate_output(Shape::new(vec![4]), DType::F32)
            .unwrap();
        copy_cpu_to_cuda_on(&ctx, &src, &dst).unwrap();
        assert_eq!(to_cpu(&dst).unwrap().storage().as_cpu().unwrap(), &payload);

        // Wrap an 8-byte CUDA allocation as a logical 16-byte tensor.
        let small_buf = CudaBuffer::alloc(8, ctx.device_id()).unwrap();
        let short_gpu = Tensor::from_raw_parts(
            Shape::new(vec![4]),
            DType::F32,
            Device::Cuda(ctx.device_id()),
            small_buf.into_tensor(Shape::new(vec![2]), DType::F32).storage().clone(),
        );
        let err = copy_cpu_to_cuda_on(&ctx, &src, &short_gpu)
            .expect_err("copy_cpu_to_cuda_on must reject undersized CUDA destination");
        assert!(
            matches!(err, Error::Contract(msg) if msg.contains("smaller than the logical copy extent")),
            "unexpected error {err:?}"
        );
        let err = to_cpu(&short_gpu).expect_err("to_cpu must reject undersized CUDA storage");
        assert!(
            matches!(err, Error::Contract(msg) if msg.contains("smaller than its logical extent")),
            "unexpected error {err:?}"
        );
    }
}
