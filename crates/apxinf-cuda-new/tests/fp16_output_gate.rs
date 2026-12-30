//! In-place FP16 output gating preserves scalar rounding and view boundaries.
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
use half::{bf16, f16};
fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
fn upload(ctx: &CudaContext, bits: &[u16], dtype: DType) -> Result<Tensor> {
    let host = match dtype {
        DType::F16 => Tensor::from_f16(
            vec![bits.len()],
            &bits.iter().copied().map(f16::from_bits).collect::<Vec<_>>(),
        )?,
        DType::BF16 => Tensor::from_bf16(
            vec![bits.len()],
            &bits
                .iter()
                .copied()
                .map(bf16::from_bits)
                .collect::<Vec<_>>(),
        )?,
        _ => unreachable!(),
    };
    transfers::to_cuda_on_stream(ctx, host)
}
fn bits(t: &Tensor) -> Result<Vec<u16>> {
    let cpu = transfers::to_cpu(t)?;
    Ok(match t.dtype() {
        DType::F16 => cpu.as_f16()?.iter().map(|x| x.to_bits()).collect(),
        DType::BF16 => cpu.as_bf16()?.iter().map(|x| x.to_bits()).collect(),
        _ => unreachable!(),
    })
}
fn view(parent: &Tensor, offset: usize, count: usize) -> Result<Tensor> {
    CudaBuffer::from_tensor(parent)
        .and_then(|b| b.view(offset * 2, count * 2))
        .and_then(|b| b.as_tensor(Shape::new(vec![count]), parent.dtype()))
        .map_err(Error::Cuda)
}
fn ordered(x: f16) -> i32 {
    let b = x.to_bits();
    if b & 0x8000 != 0 {
        0x8000 - i32::from(b & 0x7fff)
    } else {
        0x8000 + i32::from(b)
    }
}
fn fixture(n: usize, seed: u32, dtype: DType, gate: bool) -> Vec<u16> {
    let special = if dtype == DType::F16 {
        [
            0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x3c00, 0xbc00, 0x7c00, 0xfc00,
            0x7e11, 0x7c11,
        ]
    } else {
        [
            0, 0x8000, 1, 0x8001, 0x007f, 0x0080, 0x7f7f, 0xff7f, 0x3f80, 0xbf80, 0x7f80, 0xff80,
            0x7fc1, 0x7f81,
        ]
    };
    (0..n)
        .map(|i| {
            if seed == 5 {
                return special
                    [(i * if gate { 5 } else { 1 } + if gate { 3 } else { 0 }) % special.len()];
            }
            let x = (hash((i as u32).wrapping_add(seed + if gate { 19 } else { 0 })) % 2001) as f32
                / 1000.
                - 1.;
            let x = x * if gate { 12. } else { 3. };
            if dtype == DType::F16 {
                f16::from_f32(x).to_bits()
            } else {
                bf16::from_f32(x).to_bits()
            }
        })
        .collect()
}
#[test]
#[ignore = "exclusive board lease; large output-gate scalar/Graph/view checks"]
fn fp16_output_gate_vector_matches_scalar_and_fallbacks() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    let guard = 0x3555_u16;
    let full = 4096 * 16 * 256;
    for (n, offset, dtype) in [
        (full, 8, DType::F16),
        (full, 1, DType::F16),
        (full - 8, 8, DType::F16),
        (full + 8, 8, DType::F16),
        (16384, 1, DType::F16),
        (4096, 8, DType::F16),
        (257, 1, DType::F16),
        (257, 1, DType::BF16),
    ] {
        let data_parent = upload(&ctx, &vec![guard; n + offset + 8], dtype)?;
        let gate_parent = upload(&ctx, &vec![guard; n + offset + 8], dtype)?;
        // A legal two-byte view forces the unchanged scalar implementation.
        let reference_parent = upload(&ctx, &vec![guard; n + 9], dtype)?;
        let reference_gate_parent = upload(&ctx, &vec![guard; n + 9], dtype)?;
        let data = view(&data_parent, offset, n)?;
        let gate = view(&gate_parent, offset, n)?;
        let reference = view(&reference_parent, 1, n)?;
        let reference_gate = view(&reference_gate_parent, 1, n)?;
        let graph = apxinf_cuda_new::capture(&ctx, || {
            ops::apply_output_gate(&ctx, ops::OutputGateArgs::new(&data, &gate))
        })?;
        let scalar = apxinf_cuda_new::capture(&ctx, || {
            ops::apply_output_gate(&ctx, ops::OutputGateArgs::new(&reference, &reference_gate))
        })?;
        for seed in [101, 797, 5] {
            let x = fixture(n, seed, dtype, false);
            let z = fixture(n, seed, dtype, true);
            let source = upload(&ctx, &x, dtype)?;
            let source_gate = upload(&ctx, &z, dtype)?;
            for output in [&data, &reference] {
                transfers::copy_cuda_to_cuda(&ctx, &source, output)?;
            }
            for output in [&gate, &reference_gate] {
                transfers::copy_cuda_to_cuda(&ctx, &source_gate, output)?;
            }
            graph.replay()?;
            scalar.replay()?;
            ctx.synchronize().map_err(Error::Cuda)?;
            let actual = bits(&data_parent)?;
            let expected = bits(&reference_parent)?;
            assert_eq!(
                &actual[offset..offset + n],
                &expected[1..n + 1],
                "whole F16/BF16 output bits"
            );
            for (parent, off) in [(&actual, offset), (&expected, 1)] {
                assert!(parent[..off]
                    .iter()
                    .chain(&parent[off + n..])
                    .all(|&x| x == guard));
            }
            for (parent, off) in [(&gate_parent, offset), (&reference_gate_parent, 1)] {
                let image = bits(parent)?;
                assert_eq!(&image[off..off + n], z.as_slice());
                assert!(image[..off]
                    .iter()
                    .chain(&image[off + n..])
                    .all(|&x| x == guard));
            }
            assert_eq!(bits(&source)?, x);
            assert_eq!(bits(&source_gate)?, z);
            if dtype == DType::F16 {
                for i in (0..n).step_by((n / 256).max(1)) {
                    let xv = f16::from_bits(x[i]).to_f32();
                    let zv = f16::from_bits(z[i]).to_f32();
                    if !xv.is_finite() || !zv.is_finite() {
                        continue;
                    }
                    let cpu = f16::from_f32((f64::from(xv) / (1. + (-f64::from(zv)).exp())) as f32);
                    assert!(
                        (ordered(f16::from_bits(actual[offset + i])) - ordered(cpu)).abs() <= 2,
                        "CPU bound"
                    );
                }
            }
        }
    }
    Ok(())
}
