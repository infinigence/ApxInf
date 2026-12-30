//! Independent constant-value oracle for the new device-metadata boundaries.
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
use half::f16;

fn tensor(ctx: &CudaContext, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    CudaBuffer::alloc(
        shape.iter().product::<usize>() * dtype.size_in_bytes(),
        ctx.device_id(),
    )
    .map_err(Error::Cuda)?
    .as_tensor(Shape::new(shape), dtype)
    .map_err(Error::Cuda)
}
fn raw(t: &Tensor) -> Result<Vec<u8>> {
    let b = CudaBuffer::from_tensor(t).map_err(Error::Cuda)?;
    let mut bytes = vec![0; b.len()];
    b.copy_to_host(&mut bytes).map_err(Error::Cuda)?;
    Ok(bytes)
}
#[test]
#[ignore = "exclusive SM101/14SM; CPU constant oracle, no gate, min/tile/last-physical boundaries, poisoned inactive partials"]
fn append_metadata_minimum_and_last_physical_rows() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    let cap = 21632;
    let state = ops::Qwen35Fp16AppendState::new(&ctx, cap)?.expect("supported Thor-U");
    assert!(ops::Qwen35Fp16AppendState::new(&ctx, 3).is_err());
    let q = transfers::to_cuda_on_stream(
        &ctx,
        Tensor::from_f16(vec![4, 16, 256], &vec![f16::ZERO; 4 * 4096])?,
    )?;
    let key_host: Vec<_> = (0..4 * 512)
        .map(|i| f16::from_f32((i / 512 + 1) as f32 / 8.0))
        .collect();
    let value_host = vec![f16::from_f32(0.25); 4 * 512];
    let key = transfers::to_cuda_on_stream(&ctx, Tensor::from_f16(vec![4, 2, 256], &key_host)?)?;
    let value =
        transfers::to_cuda_on_stream(&ctx, Tensor::from_f16(vec![4, 2, 256], &value_host)?)?;
    let k = tensor(&ctx, vec![cap, 2, 256], DType::F16)?;
    let v = tensor(&ctx, vec![cap, 2, 256], DType::F16)?;
    let pos = transfers::to_cuda_on_stream(&ctx, Tensor::from_i32(vec![4], &[0, 1, 2, 3])?)?;
    let splits = ops::qwen35_dynamic_decode_max_splits(cap)?;
    let maximum = tensor(&ctx, vec![64, splits], DType::F32)?;
    let sum = tensor(&ctx, vec![64, splits], DType::F32)?;
    let partial = tensor(&ctx, vec![64, splits, 256], DType::F32)?;
    let output = tensor(&ctx, vec![4, 16, 256], DType::F16)?;
    let launch = || {
        ops::qwen35_decode_attention_append(
            &ctx,
            ops::Qwen35Fp16AppendArgs {
                query: &q,
                gate: None,
                key: &key,
                value: &value,
                positions: &pos,
                cache: ops::Qwen35Fp16KvCache { key: &k, value: &v },
                scratch: ops::Qwen35DynamicDecodeScratch {
                    partial_max: &maximum,
                    partial_sum: &sum,
                    partial_output: &partial,
                },
                output: &output,
                state: &state,
            },
        )
    };
    let value_bytes: Vec<_> = vec![f16::from_f32(0.25); cap * 512]
        .into_iter()
        .flat_map(|v| v.to_bits().to_ne_bytes())
        .collect();
    CudaBuffer::from_tensor(&k)
        .map_err(Error::Cuda)?
        .zero_async(ctx.stream())
        .map_err(Error::Cuda)?;
    CudaBuffer::from_tensor(&v)
        .map_err(Error::Cuda)?
        .copy_from_host_on(&value_bytes, ctx.stream())
        .map_err(Error::Cuda)?;
    launch()?;
    ctx.synchronize().map_err(Error::Cuda)?;
    let graph = apxinf_cuda_new::capture(&ctx, launch)?;
    for valid in [
        4usize, 5, 127, 128, 129, 255, 256, 257, 8192, 8193, 21631, 21632,
    ] {
        let start = valid - 4;
        CudaBuffer::from_tensor(&k)
            .map_err(Error::Cuda)?
            .zero_async(ctx.stream())
            .map_err(Error::Cuda)?;
        CudaBuffer::from_tensor(&v)
            .map_err(Error::Cuda)?
            .copy_from_host_on(&value_bytes, ctx.stream())
            .map_err(Error::Cuda)?;
        let poison: Vec<_> = vec![f16::from_f32(-1.0); 4 * 512]
            .into_iter()
            .flat_map(|v| v.to_bits().to_ne_bytes())
            .collect();
        CudaBuffer::from_tensor(&v)
            .map_err(Error::Cuda)?
            .view(start * 1024, 4096)
            .map_err(Error::Cuda)?
            .copy_from_host_on(&poison, ctx.stream())
            .map_err(Error::Cuda)?;
        let positions: Vec<_> = (start as i32..valid as i32)
            .flat_map(i32::to_ne_bytes)
            .collect();
        CudaBuffer::from_tensor(&pos)
            .map_err(Error::Cuda)?
            .copy_from_host_on(&positions, ctx.stream())
            .map_err(Error::Cuda)?;
        for t in [&maximum, &sum, &partial, &output] {
            CudaBuffer::from_tensor(t)
                .map_err(Error::Cuda)?
                .fill_async(0xff, ctx.stream())
                .map_err(Error::Cuda)?;
        }
        graph.replay()?;
        ctx.synchronize().map_err(Error::Cuda)?;
        // Q=0 gives equal scores. Every visible V is exactly 1/4 after append,
        // so the independently known attention result is exactly 1/4 as well.
        assert!(
            transfers::to_cpu(&output)?
                .as_f16()?
                .iter()
                .all(|&x| x == f16::from_f32(0.25)),
            "valid={valid}"
        );
        let actual = transfers::to_cpu(&k)?;
        let actual = actual.as_f16()?;
        assert!(actual[..start * 512].iter().all(|&v| v == f16::ZERO));
        assert_eq!(&actual[start * 512..valid * 512], key_host);
        assert!(actual[valid * 512..].iter().all(|&v| v == f16::ZERO));
        assert_eq!(raw(&v)?, value_bytes);
        assert_eq!(raw(&pos)?, positions);
    }
    assert!(transfers::to_cpu(&q)?
        .as_f16()?
        .iter()
        .all(|&v| v == f16::ZERO));
    assert_eq!(transfers::to_cpu(&key)?.as_f16()?, key_host);
    assert_eq!(transfers::to_cpu(&value)?.as_f16()?, value_host);
    Ok(())
}
