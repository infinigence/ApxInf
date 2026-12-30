//! Exact FP16 Prefill routing against the unchanged, adjacent-size GPU path.
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{
    ops, transfers, CudaBuffer, CudaContext, RoutedMoeConfig, RoutedMoeRouteTopkArgs,
};
use half::f16;

fn view(parent: &Tensor, offset: usize, shape: Vec<usize>) -> Result<Tensor> {
    let dtype = parent.dtype();
    let bytes = shape.iter().product::<usize>() * dtype.size_in_bytes();
    CudaBuffer::from_tensor(parent)
        .and_then(|b| b.view(offset, bytes))
        .and_then(|b| b.as_tensor(Shape::new(shape), dtype))
        .map_err(Error::Cuda)
}

fn read_bits(t: &Tensor) -> Result<Vec<u32>> {
    let host = transfers::to_cpu(t)?;
    Ok(if t.dtype() == DType::F32 {
        host.as_f32()?.iter().map(|v| v.to_bits()).collect()
    } else {
        host.as_i32()?.iter().map(|&v| v as u32).collect()
    })
}

fn route(
    ctx: &CudaContext,
    x: &Tensor,
    ids: &mut Tensor,
    w: &mut Tensor,
    renorm: bool,
) -> Result<()> {
    let mut config = RoutedMoeConfig::new(256, 8);
    config.renormalize = renorm;
    ops::routed_moe_route_topk(
        ctx,
        RoutedMoeRouteTopkArgs {
            config,
            logits: x,
            expert_ids: ids,
            expert_weights: w,
        },
    )
}

#[test]
#[ignore = "SM101/14 SM; external board lease; full bit comparison and changed-input Graph"]
fn fp16_prefill_top8_bits_and_graph() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    const ROWS: usize = 4096;
    const COUNT: usize = ROWS * 8;
    const GUARD: u32 = 0x3555_3555;
    let input_guard = f16::from_bits(0x3555);
    let host = vec![input_guard; (ROWS + 1) * 256 + 2];
    let parent = transfers::to_cuda_on_stream(&ctx, Tensor::from_f16(vec![host.len()], &host)?)?;
    let input = view(&parent, 2, vec![ROWS, 256])?;
    let baseline = view(&parent, 2, vec![ROWS + 1, 256])?;
    let id_parent = transfers::to_cuda_on_stream(
        &ctx,
        Tensor::from_i32(vec![COUNT + 2], &vec![GUARD as i32; COUNT + 2])?,
    )?;
    let w_parent = transfers::to_cuda_on_stream(
        &ctx,
        Tensor::from_f32(vec![COUNT + 2], &vec![f32::from_bits(GUARD); COUNT + 2])?,
    )?;
    let mut ids = view(&id_parent, 4, vec![ROWS, 8])?;
    let mut weights = view(&w_parent, 4, vec![ROWS, 8])?;
    let mut old_ids = transfers::to_cuda_on_stream(
        &ctx,
        Tensor::from_i32(vec![ROWS + 1, 8], &vec![0; (ROWS + 1) * 8])?,
    )?;
    let mut old_weights = transfers::to_cuda_on_stream(
        &ctx,
        Tensor::from_f32(vec![ROWS + 1, 8], &vec![0.; (ROWS + 1) * 8])?,
    )?;

    for renorm in [false, true] {
        let graph =
            apxinf_cuda_new::capture(&ctx, || route(&ctx, &input, &mut ids, &mut weights, renorm))?;
        for seed in [101_u32, 797, 11031, 1, 2, 3, 4, 5, 6, 7, 8] {
            let mut fixture = host.clone();
            for row in 0..=ROWS {
                for expert in 0..256 {
                    let i = row * 256 + expert;
                    let mixed = (i as u32)
                        .wrapping_mul(1664525)
                        .wrapping_add(seed.wrapping_mul(1013904223).wrapping_add(1));
                    let x = match seed {
                        1 => f16::from_bits(if expert % 2 == 0 { 0 } else { 0x8000 }),
                        2 => f16::from_f32(((expert * 17 + row) % 13) as f32 * 0.125 - 0.75),
                        3 => f16::from_f32((((expert + row) % 29) as f32 - 14.) * 2_f32.powi(-24)),
                        4 => f16::from_f32(if expert == row * 11 % 256 {
                            65504.
                        } else {
                            -65504.
                        }),
                        5 => f16::from_f32(if expert % 11 == 0 {
                            f32::INFINITY
                        } else if expert % 3 == 0 {
                            f32::NEG_INFINITY
                        } else {
                            (expert % 17) as f32
                        }),
                        6 => f16::from_f32(if expert % 13 == 0 {
                            f32::NAN
                        } else {
                            (expert % 5) as f32
                        }),
                        7 => f16::NEG_INFINITY,
                        8 => f16::from_bits(if expert % 7 == 0 { 0xfe11 } else { 0x7e01 }),
                        _ => f16::from_f32((mixed % 2001) as f32 / 4000. - 0.25),
                    };
                    fixture[i + 1] = x;
                }
            }
            let upload = transfers::to_cuda_on_stream(
                &ctx,
                Tensor::from_f16(vec![fixture.len()], &fixture)?,
            )?;
            transfers::copy_cuda_to_cuda(&ctx, &upload, &parent)?;
            route(&ctx, &baseline, &mut old_ids, &mut old_weights, renorm)?;
            // Reuse the same captured bindings with changed inputs and repeated requests.
            for _ in 0..3 {
                graph.replay()?;
                ctx.synchronize().map_err(Error::Cuda)?;
                assert_eq!(
                    read_bits(&ids)?,
                    read_bits(&old_ids)?[..COUNT],
                    "IDs seed={seed}"
                );
                assert_eq!(
                    read_bits(&weights)?,
                    read_bits(&old_weights)?[..COUNT],
                    "weights seed={seed}"
                );
            }
            for output in [&id_parent, &w_parent] {
                let bits = read_bits(output)?;
                assert_eq!((bits[0], bits[COUNT + 1]), (GUARD, GUARD));
            }
            let after = transfers::to_cpu(&parent)?;
            assert_eq!(
                after
                    .as_f16()?
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                fixture.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            if seed > 100 {
                let values = fixture[1..1 + ROWS * 256]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect::<Vec<_>>();
                let mut config = RoutedMoeConfig::new(256, 8);
                config.renormalize = renorm;
                let oracle = ops::route_topk_reference(config, &values, ROWS)?;
                assert_eq!(
                    read_bits(&ids)?,
                    oracle
                        .expert_ids()
                        .iter()
                        .map(|&v| v as u32)
                        .collect::<Vec<_>>()
                );
                for (actual, expected) in read_bits(&weights)?.iter().zip(oracle.expert_weights()) {
                    assert!((f32::from_bits(*actual) - expected).abs() <= 1e-6);
                }
            }
        }
    }
    Ok(())
}
