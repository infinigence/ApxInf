//! Invalid embedding indices must zero-pad, including the BF16 scalar/vector paths.
use apxinf_core::{DType, Tensor};
use apxinf_cuda_new::{capture, ops::embedding_gather, CudaBuffer, CudaContext};
fn upload(t: Tensor) -> Tensor {
    let bytes = t.storage().as_cpu().unwrap();
    let b = CudaBuffer::alloc(bytes.len(), 0).unwrap();
    b.copy_from_host(bytes).unwrap();
    b.as_tensor(t.shape().clone(), t.dtype()).unwrap()
}
fn values(t: &Tensor) -> Vec<f32> {
    let mut b = vec![0; t.size_in_bytes()];
    CudaBuffer::from_tensor(t)
        .unwrap()
        .copy_to_host(&mut b)
        .unwrap();
    match t.dtype() {
        DType::BF16 => b
            .chunks_exact(2)
            .map(|v| half::bf16::from_bits(u16::from_le_bytes(v.try_into().unwrap())).to_f32())
            .collect(),
        DType::F32 => b
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect(),
        _ => unreachable!(),
    }
}
#[test]
fn embedding_invalid_indices_zero_pad_in_eager_and_graph() {
    let ctx = CudaContext::new(0).unwrap();
    for dtype in [DType::BF16, DType::F32] {
        for cols in [1, 8] {
            let input: Vec<_> = (0..3 * cols).map(|i| i as f32 + 7.).collect();
            let make = |rows: usize, v: &[f32]| {
                if dtype == DType::BF16 {
                    Tensor::from_bf16(
                        vec![rows, cols],
                        &v.iter()
                            .map(|v| half::bf16::from_f32(*v))
                            .collect::<Vec<_>>(),
                    )
                    .unwrap()
                } else {
                    Tensor::from_f32(vec![rows, cols], v).unwrap()
                }
            };
            let table = upload(make(3, &input));
            let out = upload(make(4, &vec![99.; 4 * cols]));
            let ids = [0i32, -1, 3, 2];
            let b = CudaBuffer::alloc(16, 0).unwrap();
            b.copy_from_host(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                .unwrap();
            let ids = b.as_tensor(vec![4].into(), DType::I32).unwrap();
            let expected: Vec<_> = input[..cols]
                .iter()
                .copied()
                .chain(vec![0.; 2 * cols])
                .chain(input[2 * cols..].iter().copied())
                .collect();
            embedding_gather(&ctx, &table, &ids, &out).unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(values(&out), expected);
            let graph = capture(&ctx, || embedding_gather(&ctx, &table, &ids, &out)).unwrap();
            for _ in 0..3 {
                graph.replay().unwrap();
                ctx.synchronize().unwrap();
                assert_eq!(values(&out), expected);
            }
        }
    }
}
