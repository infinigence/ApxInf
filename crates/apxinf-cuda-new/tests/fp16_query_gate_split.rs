//! Query/gate bit copies preserve interleaved head layout and view boundaries.
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
use half::{bf16, f16};

fn hash(mut x: u32) -> u16 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    (x ^ (x >> 16)) as u16
}
fn upload(ctx: &CudaContext, x: &[u16], dtype: DType) -> Result<Tensor> {
    let host = match dtype {
        DType::F16 => Tensor::from_f16(
            vec![x.len()],
            &x.iter().copied().map(f16::from_bits).collect::<Vec<_>>(),
        )?,
        DType::BF16 => Tensor::from_bf16(
            vec![x.len()],
            &x.iter().copied().map(bf16::from_bits).collect::<Vec<_>>(),
        )?,
        _ => unreachable!(),
    };
    transfers::to_cuda_on_stream(ctx, host)
}
fn bits(t: &Tensor) -> Result<Vec<u16>> {
    let host = transfers::to_cpu(t)?;
    Ok(match t.dtype() {
        DType::F16 => host.as_f16()?.iter().map(|x| x.to_bits()).collect(),
        DType::BF16 => host.as_bf16()?.iter().map(|x| x.to_bits()).collect(),
        _ => unreachable!(),
    })
}
fn view(parent: &Tensor, offset: usize, shape: Vec<usize>) -> Result<Tensor> {
    let elements = shape.iter().product::<usize>();
    CudaBuffer::from_tensor(parent)
        .and_then(|b| b.view(offset * 2, elements * 2))
        .and_then(|b| b.as_tensor(Shape::new(shape), parent.dtype()))
        .map_err(Error::Cuda)
}

#[test]
#[ignore = "exclusive board lease; large FP16 query/gate split and Graph fixtures"]
fn fp16_query_gate_vector_copy_and_fallbacks() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    let guard = 0x3555_u16;
    for (tokens, heads, dim, offset, dtype) in [
        (4096, 16, 256, 8, DType::F16),
        (4096, 16, 256, 1, DType::F16),
        (4095, 16, 256, 8, DType::F16),
        (4097, 16, 256, 8, DType::F16),
        (4, 16, 256, 1, DType::F16),
        (3, 2, 128, 1, DType::F16),
        (3, 2, 128, 1, DType::BF16),
    ] {
        let n = tokens * heads * dim;
        let source = upload(&ctx, &vec![guard; 2 * n + offset + 8], dtype)?;
        let query_parent = upload(&ctx, &vec![guard; n + offset + 8], dtype)?;
        let gate_parent = upload(&ctx, &vec![guard; n + offset + 8], dtype)?;
        let fused = view(&source, offset, vec![tokens, heads, 2 * dim])?;
        let query = view(&query_parent, offset, vec![tokens, heads, dim])?;
        let gate = view(&gate_parent, offset, vec![tokens, heads, dim])?;
        let graph = apxinf_cuda_new::capture(&ctx, || {
            ops::split_query_and_gate(&ctx, &fused, &query, &gate)
        })?;
        for seed in [101_u32, 797, 11031] {
            // Copy semantics include every half bit pattern, including signed
            // zero, infinities and NaN payloads; no arithmetic may canonicalize it.
            let mut input = vec![guard; 2 * n + offset + 8];
            for (i, x) in input[offset..offset + 2 * n].iter_mut().enumerate() {
                *x = hash((i as u32).wrapping_add(seed));
            }
            let host_source = upload(&ctx, &input, dtype)?;
            transfers::copy_cuda_to_cuda(&ctx, &host_source, &source)?;
            graph.replay()?;
            ctx.synchronize().map_err(Error::Cuda)?;
            assert_eq!(bits(&source)?, input, "readonly projection");
            let q = bits(&query_parent)?;
            let g = bits(&gate_parent)?;
            for out in [&q, &g] {
                assert!(out[..offset]
                    .iter()
                    .chain(&out[offset + n..])
                    .all(|&x| x == guard));
            }
            for head in 0..tokens * heads {
                assert_eq!(
                    &q[offset + head * dim..offset + (head + 1) * dim],
                    &input[offset + head * 2 * dim..offset + (head * 2 + 1) * dim]
                );
                assert_eq!(
                    &g[offset + head * dim..offset + (head + 1) * dim],
                    &input[offset + (head * 2 + 1) * dim..offset + (head * 2 + 2) * dim]
                );
            }
        }
    }
    Ok(())
}
