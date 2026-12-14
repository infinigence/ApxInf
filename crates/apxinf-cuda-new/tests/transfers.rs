use apxinf_core::{DType, Device, Shape, Tensor};
use apxinf_cuda_new::{transfers, CudaBuffer, CudaContext};

#[test]
#[ignore = "requires CUDA; run under the board lease"]
fn context_upload_uses_logical_extent_without_mutating_host_storage() {
    let ctx = CudaContext::new(0).unwrap();
    let bytes: Vec<u8> = (0..32).collect();
    let source = unsafe {
        Tensor::from_raw_parts_unchecked(
            Shape::new(vec![4]), DType::BF16, Device::Cpu,
            apxinf_core::Storage::Cpu(bytes.clone()),
        )
    };
    let uploaded = transfers::to_cuda_on(&ctx, &source).unwrap();
    let buffer = CudaBuffer::from_tensor(&uploaded).unwrap();
    assert_eq!(buffer.len(), 8);
    let mut actual = [0; 8];
    buffer.copy_to_host(&mut actual).unwrap();
    assert_eq!(actual, bytes[..8]);
    assert_eq!(source.storage().as_cpu().unwrap(), bytes);
    assert!(transfers::to_cuda_on(&ctx, &uploaded).is_err());
}

#[test]
#[ignore = "requires CUDA; run under the board lease"]
fn device_copy_uses_logical_extent_and_preserves_spare_storage() {
    let ctx = CudaContext::new(0).unwrap();
    let source = CudaBuffer::alloc(32, 0).unwrap();
    let destination = CudaBuffer::alloc(32, 0).unwrap();
    let bytes: Vec<_> = (0..32).collect();
    source.copy_from_host_on(&bytes, ctx.stream()).unwrap();
    destination
        .copy_from_host_on(&[0xA5; 32], ctx.stream())
        .unwrap();
    let logical = |buffer: &CudaBuffer| {
        let capacity = buffer.as_tensor(Shape::new(vec![16]), DType::BF16).unwrap();
        // A valid tensor may own more storage than its logical shape requires.
        unsafe {
            Tensor::from_raw_parts_unchecked(
                Shape::new(vec![4]),
                DType::BF16,
                Device::Cuda(0),
                capacity.storage().clone(),
            )
        }
    };
    transfers::copy_cuda_to_cuda(&ctx, &logical(&source), &logical(&destination)).unwrap();
    ctx.synchronize().unwrap();
    let mut actual = vec![0; 32];
    destination.copy_to_host(&mut actual).unwrap();
    assert_eq!(&actual[..8], &bytes[..8]);
    assert_eq!(&actual[8..], &[0xA5; 24]);
    // The same oversized source is also safe for an exact-size destination.
    let exact = CudaBuffer::alloc(8, 0).unwrap();
    let exact_tensor = exact.as_tensor(Shape::new(vec![4]), DType::BF16).unwrap();
    transfers::copy_cuda_to_cuda(&ctx, &logical(&source), &exact_tensor).unwrap();
    ctx.synchronize().unwrap();
    let mut actual = vec![0; 8];
    exact.copy_to_host(&mut actual).unwrap();
    assert_eq!(actual, bytes[..8]);
}
