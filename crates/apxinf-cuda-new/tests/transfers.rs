use apxinf_core::{DType, Device, Shape, Tensor};
use apxinf_cuda_new::{transfers, CudaBuffer, CudaContext};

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

#[test]
#[ignore = "requires CUDA; run under the board lease"]
fn same_stream_zero_and_upload_preserves_nonzero_u32_payload() {
    let ctx = CudaContext::new(0).unwrap();
    let count = 16 * 1024usize;
    let values: Vec<u32> = (1..=count as u32).map(|v| v.wrapping_mul(2654435761) | 1).collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let prefix_bytes = &bytes[..bytes.len() / 2];

    for _ in 0..16 {
        let full = CudaBuffer::alloc(bytes.len(), ctx.device_id()).unwrap();
        full.copy_from_host_on(&bytes, ctx.stream()).unwrap();
        let mut actual = vec![0u8; bytes.len()];
        full.copy_to_host_on(&mut actual, ctx.stream()).unwrap();
        assert_eq!(actual, bytes);

        let partial =
            CudaBuffer::alloc_zeros_async(bytes.len(), ctx.device_id(), ctx.stream()).unwrap();
        partial
            .copy_from_host_on(prefix_bytes, ctx.stream())
            .unwrap();
        let mut partial_actual = vec![0xFFu8; bytes.len()];
        partial
            .copy_to_host_on(&mut partial_actual, ctx.stream())
            .unwrap();
        assert_eq!(&partial_actual[..prefix_bytes.len()], prefix_bytes);
        assert!(partial_actual[prefix_bytes.len()..].iter().all(|&b| b == 0));

        let reused = CudaBuffer::alloc(bytes.len(), ctx.device_id()).unwrap();
        reused.zero_async(ctx.stream()).unwrap();
        reused.copy_from_host_on(&bytes, ctx.stream()).unwrap();
        let mut reused_actual = vec![0u8; bytes.len()];
        reused
            .copy_to_host_on(&mut reused_actual, ctx.stream())
            .unwrap();
        assert_eq!(reused_actual, bytes);
    }
}
